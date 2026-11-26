"""Prepare and run the E5 teacher context × E6 decision mask experiment."""
import argparse
import copy
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

from research.run import ROOT, load_config, sha256

UPSTREAM_CONFIG = Path("configs/research/vanilla_4096_3090_paper.json")
CONTEXTS = {
    "answer": "answer_only",
    "full": "solution",
    "other": "solution_shuffled",
    "r1": "COT_Reason",
}
MASKS = {
    "none": "vanilla",
    "matched": "decision_matched",
    "random": "decision_random",
    "paragraph": "decision",
}
DATASETS = ("aime24", "aime25", "hmmt25")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")


def input_record(path):
    return {"path": str(path), "sha256": sha256(path)}


def check_inputs(records):
    for record in records:
        if sha256(record["path"]) != record["sha256"]:
            raise ValueError(f"Input changed since preparation: {record['path']}")


def prepare(args):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,30}", args.tag):
        raise ValueError("--tag must be 1–31 lowercase letters, digits, hyphens or underscores")
    if args.train_seed < 0 or min(args.eval_seeds) < 0 or len(set(args.eval_seeds)) != len(args.eval_seeds):
        raise ValueError("Use nonnegative seeds and list each evaluation seed only once")
    if min(args.eval_max_tokens, args.eval_generations, args.eval_batch_size, args.eval_gpus) < 1:
        raise ValueError("Evaluation sizes must be positive")
    if not re.fullmatch(r"[a-fA-F0-9]{40}", args.model_revision):
        raise ValueError("--model-revision must be the 40-character HF snapshot commit")
    model = Path(args.model)
    config_base = load_config(UPSTREAM_CONFIG)
    data = Path(args.data)
    audit = Path(f"{data}.audit.json")
    inputs = {
        "training_parquet": input_record(data),
        "context_audit": input_record(audit),
        "model_config": input_record(model / "config.json"),
        "tokenizer": input_record(model / "tokenizer.json"),
    }
    eval_inputs = {name: input_record(Path("data/eval") / f"{name}.parquet") for name in DATASETS}
    source_sha = read_json(audit)
    if source_sha.get("rows") != 15_000:
        raise ValueError("The production matrix uses the upstream 15,000 training rows")
    if source_sha.get("output_sha256") != inputs["training_parquet"]["sha256"]:
        raise ValueError("The context audit does not match the training parquet")

    root = Path("runs") / "teacher-context" / args.tag
    root.mkdir(parents=True, exist_ok=False)
    config_dir = root / "configs"
    config_dir.mkdir()
    runs = [{"run_id": f"tc-{args.tag}-base", "context": "base", "mask": "base", "model": str(model)}]
    for context, column in CONTEXTS.items():
        for label, method in MASKS.items():
            run_id = f"tc-{args.tag}-{context}-{label}-s{args.train_seed}"
            config = copy.deepcopy(config_base)
            config.update(gpus=args.train_gpus, status="E5 teacher context × E6 loss mask")
            config["train"].update(
                model_name=str(model),
                train_file_path=str(data),
                gold_answer_key=column,
                research_mask=method,
                seed=args.train_seed,
                gradient_accumulation_steps=64 // args.train_gpus,
                num_loss_tokens_to_skip=args.skip_first_tokens,
                save_strategy="no",
            )
            path = config_dir / f"{run_id}.json"
            write_json(path, config)
            load_config(path)
            runs.append({
                "run_id": run_id,
                "context": context,
                "mask": method,
                "model": str(Path("runs") / run_id / "checkpoint"),
                "config": input_record(path),
            })

    plan = {
        "tag": args.tag,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "model_revision": args.model_revision,
        "upstream_config": input_record(UPSTREAM_CONFIG),
        "inputs": inputs,
        "train_seed": args.train_seed,
        "train_gpus": args.train_gpus,
        "num_loss_tokens_to_skip": args.skip_first_tokens,
        "eval": {
            "datasets": DATASETS,
            "expected_questions": dict.fromkeys(DATASETS, 30),
            "seeds": args.eval_seeds,
            "max_tokens": args.eval_max_tokens,
            "num_generation": args.eval_generations,
            "batch_size": args.eval_batch_size,
            "gpus": args.eval_gpus,
            "temperature": 0.6,
            "top_p": 0.95,
            "output_root": str(root / "eval"),
            "inputs": eval_inputs,
        },
        "runs": runs,
    }
    path = root / "plan.json"
    write_json(path, plan)
    print(f"{path}: 16 training runs and one base evaluation")


def select_runs(plan, run_ids, include_base):
    available = {run["run_id"]: run for run in plan["runs"] if include_base or run["context"] != "base"}
    if run_ids:
        unknown = set(run_ids) - available.keys()
        if unknown:
            raise ValueError(f"Unknown run ID for this command: {sorted(unknown)}")
        return [available[key] for key in dict.fromkeys(run_ids)]
    return list(available.values())


def run_command(command, dry_run):
    print(shlex.join(command), flush=True)
    if not dry_run:
        subprocess.run(command, check=True)


def trained_ok(run):
    root = Path("runs") / run["run_id"]
    state = root / "status.json"
    return (
        state.is_file()
        and read_json(state).get("exit_code") == 0
        and (root / "checkpoint" / "config.json").is_file()
        and (root / "checkpoint" / "trainer_state.json").is_file()
    )


def train(args, plan, runs):
    if not args.dry_run:
        check_inputs(plan["inputs"].values())
    for run in runs:
        check_inputs([run["config"]])
        run_dir = Path("runs") / run["run_id"]
        if run_dir.exists():
            if trained_ok(run):
                print(f"Already trained: {run['run_id']}")
                continue
            raise FileExistsError(f"Previous training attempt is incomplete: {run_dir}")
        command = [
            sys.executable, "-m", "research.run", "--config", run["config"]["path"],
            "--run-id", run["run_id"],
        ]
        if args.dry_run:
            command.append("--dry-run")
        run_command(command, False)


def evaluate(args, plan, runs):
    from research.teacher_context_report import read_rollouts

    settings = plan["eval"]
    if not args.dry_run:
        check_inputs(settings["inputs"].values())
        check_inputs([plan["inputs"][name] for name in ("model_config", "tokenizer")])
    for run in runs:
        if not args.dry_run and run["context"] != "base" and not trained_ok(run):
            raise ValueError(f"Training must finish first: {run['run_id']}")
        for data in settings["datasets"]:
            for seed in settings["seeds"]:
                directory = Path(settings["output_root"]) / run["run_id"] / data / f"seed-{seed}"
                filename = f"{data}-temp_{settings['temperature']}-top_p_{settings['top_p']}.jsonl"
                result = directory / filename
                receipt = directory / "evaluation.json"
                command = [
                    sys.executable, "run_generate.py", "--model_name", run["model"],
                    "--dataset", data, "--output_dir", str(directory),
                    "--batch_size", str(settings["batch_size"]), "--max_tokens", str(settings["max_tokens"]),
                    "--num_gpus", str(settings["gpus"]), "--temperature", str(settings["temperature"]),
                    "--top_p", str(settings["top_p"]), "--num_generation", str(settings["num_generation"]),
                    "--enable_thinking", "true", "--seed", str(seed), "--research_metrics",
                ]
                if args.dry_run:
                    run_command(command, True)
                    continue
                spec = {
                    "command": command[1:],
                    "model_revision": plan["model_revision"],
                    "dataset": settings["inputs"][data],
                }
                if directory.exists():
                    if not receipt.is_file() or read_json(receipt) != spec:
                        raise ValueError(f"Evaluation directory does not match the plan: {directory}")
                else:
                    directory.mkdir(parents=True)
                    write_json(receipt, spec)
                if result.is_file():
                    print(f"Checking existing result: {result}")
                else:
                    run_command(command, False)
                try:
                    read_rollouts(result, data, seed, settings["expected_questions"][data],
                                  settings["num_generation"], run["model"])
                except ValueError as exc:
                    raise ValueError(f"{result}: {exc}. Move this seed directory aside and rerun.") from exc


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("prepare", help="materialize 16 inherited configs and an evaluation plan")
    create.add_argument("--tag", default="e5e6")
    create.add_argument("--data", default="data/raw/openthoughts_teacher_context_15k.parquet")
    create.add_argument("--model", default="models/Qwen3-1.7B")
    create.add_argument("--model-revision", required=True)
    create.add_argument("--train-gpus", type=int, choices=(4, 8), default=4)
    create.add_argument("--train-seed", type=int, default=42)
    create.add_argument("--skip-first-tokens", type=int, choices=(0, 3), default=3)
    create.add_argument("--eval-gpus", type=int, default=1)
    create.add_argument("--eval-batch-size", type=int, default=1)
    create.add_argument("--eval-max-tokens", type=int, default=38_912)
    create.add_argument("--eval-generations", type=int, default=16)
    create.add_argument("--eval-seeds", type=int, nargs="+", default=[42, 43, 44])
    for name in ("train", "eval"):
        sub = commands.add_parser(name)
        sub.add_argument("--plan", type=Path, required=True)
        sub.add_argument("--run-id", action="append", help="repeat to select runs; otherwise select all")
        sub.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
        return
    plan = read_json(args.plan)
    runs = select_runs(plan, args.run_id, include_base=args.command == "eval")
    (train if args.command == "train" else evaluate)(args, plan, runs)


if __name__ == "__main__":
    main()
