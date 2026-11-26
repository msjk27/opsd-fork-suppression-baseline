"""Validate teacher-context evaluation rollouts and report paired accuracy."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from research.compare_evals import bootstrap
from research.evalio import TEMPERATURE, TOP_P
from research.run import ROOT as REPO_ROOT


BOOTSTRAP_SEED = 42
BOOTSTRAP_DRAWS = 10_000
BALANCE_TOLERANCE = 0.10
MASK_METRICS = ("dropped_frac", "decision_frac", "dropped_loss_share", "decision_loss_share")
CSV_FIELDS = (
    "run_id", "context", "mask", "model", "dataset", "questions", "eval_seeds",
    "samples_per_question", "samples", "accuracy_pct",
    "base_run_id", "delta_base_pp", "delta_base_ci95_low_pp", "delta_base_ci95_high_pp",
    "vanilla_run_id", "delta_vanilla_pp", "delta_vanilla_ci95_low_pp", "delta_vanilla_ci95_high_pp",
)


class IncompleteEvaluation(ValueError):
    """A rollout file is missing or has fewer than the planned samples."""


def read_rollouts(path, dataset, seed, n_questions, n_samples, model):
    """Read and validate one graded benchmark file from run_generate.py."""
    correct = {}
    problems = {}
    if not path.is_file():
        raise IncompleteEvaluation("Missing merged output")
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            location = f"{path}:{line_number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{location}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{location}: expected a JSON object")
            qid = row.get("question_id")
            sid = row.get("sample_id", row.get("generation_id"))
            if type(qid) is not int or not 0 <= qid < n_questions:
                raise ValueError(f"{location}: unexpected question_id {qid!r}")
            if type(sid) is not int or not 0 <= sid < n_samples:
                raise ValueError(f"{location}: unexpected sample/generation ID {sid!r}")
            if "generation_id" in row and row["generation_id"] != sid:
                raise ValueError(f"{location}: sample_id and generation_id disagree")
            if row.get("dataset", dataset) != dataset or row.get("seed", seed) != seed:
                raise ValueError(f"{location}: dataset or seed differs from the plan")
            if "model_name" in row and not same_model(row["model_name"], model):
                raise ValueError(f"{location}: model_name differs from the plan ({model})")
            key = (qid, sid)
            if key in correct:
                raise ValueError(f"{location}: duplicate question/sample ID {key}")
            label = row.get("is_correct")
            if type(label) is not bool:
                raise ValueError(f"{location}: is_correct must be a graded boolean")
            correct[key] = label
            problem = row.get("problem") or row.get("question")
            if isinstance(problem, str) and problem:
                if problems.setdefault(qid, problem) != problem:
                    raise ValueError(f"{location}: problem text changed for question_id {qid}")
    expected_count = n_questions * n_samples
    if len(correct) != expected_count:
        raise IncompleteEvaluation(f"Expected {expected_count} graded samples, found {len(correct)}")
    return correct, problems


def same_model(actual, planned):
    if not isinstance(actual, str) or not isinstance(planned, str):
        return False
    return actual == planned or (REPO_ROOT / actual).resolve() == (REPO_ROOT / planned).resolve()


def read_plan(path):
    plan = json.loads(path.read_text(encoding="utf-8"))
    settings = plan["eval"]
    datasets = settings["datasets"]
    seeds = settings["seeds"]
    questions = settings["expected_questions"]
    if not datasets or len(set(datasets)) != len(datasets) or "pooled" in datasets:
        raise ValueError("eval.datasets must contain unique benchmark names other than 'pooled'")
    if not seeds or any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("eval.seeds must contain unique integer seeds")
    if set(datasets) != set(questions) or any(type(n) is not int or n < 1 for n in questions.values()):
        raise ValueError("eval.expected_questions must give a positive count for each dataset")
    for key in ("num_generation", "max_tokens"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"eval.{key} must be a positive integer")
    runs = plan["runs"]
    if len({run["run_id"] for run in runs}) != len(runs):
        raise ValueError("Duplicate run_id in the plan")
    if len({(run["context"], run["mask"]) for run in runs}) != len(runs):
        raise ValueError("Duplicate teacher context and mask in the plan")
    base = [run for run in runs if run["context"] == run["mask"] == "base"]
    if len(base) != 1:
        raise ValueError("Expected one base run with context and mask both set to 'base'")
    vanilla = {run["context"]: run["run_id"] for run in runs if run["mask"] == "vanilla"}
    if any(run != base[0] and run["context"] not in vanilla for run in runs):
        raise ValueError("Every trained teacher context needs a vanilla run")
    return plan, base[0]["run_id"], vanilla


def collect_scores(plan):
    """Average all planned samples/seeds per problem for completed benchmark cells."""
    settings = plan["eval"]
    output_root = REPO_ROOT / settings["output_root"]
    n_samples = settings["num_generation"]
    temperature = float(settings.get("temperature", TEMPERATURE))
    top_p = float(settings.get("top_p", TOP_P))
    scores = {}
    problems = {}
    incomplete = []
    for run in plan["runs"]:
        run_id = run["run_id"]
        for dataset in settings["datasets"]:
            n_questions = settings["expected_questions"][dataset]
            filename = f"{dataset}-temp_{temperature}-top_p_{top_p}.jsonl"
            per_seed = []
            for seed in settings["seeds"]:
                path = output_root / run_id / dataset / f"seed-{seed}" / filename
                try:
                    correct, identities = read_rollouts(path, dataset, seed, n_questions, n_samples, run["model"])
                except IncompleteEvaluation as exc:
                    incomplete.append({
                        "run_id": run_id, "dataset": dataset, "seed": seed,
                        "path": str(path), "reason": str(exc),
                    })
                    continue
                for qid, problem in identities.items():
                    if problems.setdefault((dataset, qid), problem) != problem:
                        raise ValueError(f"{path}: problem text changed for {dataset} question_id {qid}")
                per_seed.append(correct)
            if len(per_seed) == len(settings["seeds"]):
                scores[run_id, dataset] = {
                    (dataset, qid): mean(
                        correct[qid, sid] for correct in per_seed for sid in range(n_samples)
                    )
                    for qid in range(n_questions)
                }
        if all((run_id, dataset) in scores for dataset in settings["datasets"]):
            scores[run_id, "pooled"] = {
                key: value for dataset in settings["datasets"]
                for key, value in scores[run_id, dataset].items()
            }
    return scores, incomplete


def mask_logs(run):
    state_path = REPO_ROOT / run["model"] / "trainer_state.json"
    if not state_path.is_file():
        return None
    state = json.loads(state_path.read_text(encoding="utf-8"))
    rows = [row for row in state["log_history"] if all(f"mask/{key}" in row for key in MASK_METRICS)]
    if not rows:
        return None
    return {"log_entries": len(rows), **{key: mean(row[f"mask/{key}"] for row in rows) for key in MASK_METRICS}}


def mask_balance(actual, token_target, loss_target):
    count_error = actual["dropped_frac"] / token_target - 1 if token_target > 0 else None
    loss_error = actual["dropped_loss_share"] / loss_target - 1 if loss_target > 0 else None
    within_tolerance = None
    if count_error is not None and loss_error is not None:
        within_tolerance = max(abs(count_error), abs(loss_error)) <= BALANCE_TOLERANCE + 1e-12
    return {
        "relative_count_residual": count_error,
        "relative_loss_residual": loss_error,
        "within_10_percent": within_tolerance,
    }


def mask_diagnostics(runs):
    """Report the upstream logged aggregates and its 10% cross-run balance check."""
    masked = [run for run in runs if run["mask"].startswith("decision")]
    stats = {run["run_id"]: mask_logs(run) for run in masked}
    paragraph = {run["context"]: run["run_id"] for run in masked if run["mask"] == "decision"}
    for run in masked:
        actual = stats[run["run_id"]]
        if actual is None or run["mask"] != "decision_matched":
            continue
        actual["vs_own_paragraph_targets"] = mask_balance(actual, actual["decision_frac"], actual["decision_loss_share"])
        reference_id = paragraph.get(run["context"])
        reference = stats.get(reference_id)
        if reference is not None:
            actual["vs_paragraph_run"] = {
                "run_id": reference_id,
                **mask_balance(actual, reference["dropped_frac"], reference["dropped_loss_share"]),
            }
    return {
        "balance_relative_tolerance": BALANCE_TOLERANCE,
        "aggregation": "Arithmetic mean of upstream training log entries",
        "runs": stats,
    }


def paired_columns(scores, run_id, reference_id, scope, label, draws):
    reference = scores.get((reference_id, scope))
    if reference is None or run_id == reference_id:
        return {}
    target = scores[run_id, scope]
    if target.keys() != reference.keys():
        raise ValueError(f"Mismatched problem IDs for {run_id} vs {reference_id} on {scope}")
    delta, low, high, *_ = bootstrap(reference, target, BOOTSTRAP_SEED, n=draws)
    return {
        f"{label}_run_id": reference_id,
        f"delta_{label}_pp": 100 * delta,
        f"delta_{label}_ci95_low_pp": 100 * low,
        f"delta_{label}_ci95_high_pp": 100 * high,
    }


def make_report(plan_path, allow_partial=False, bootstrap_draws=BOOTSTRAP_DRAWS):
    plan, base_id, vanilla = read_plan(plan_path)
    settings = plan["eval"]
    scores, incomplete = collect_scores(plan)
    if incomplete and not allow_partial:
        first = incomplete[0]
        raise IncompleteEvaluation(
            f"{len(incomplete)} planned eval files incomplete. "
            f"{first['path']}: {first['reason']}. Use --allow-partial for completed cells."
        )
    rows = []
    n_seeds = len(settings["seeds"])
    samples_per_question = n_seeds * settings["num_generation"]
    for run in plan["runs"]:
        run_id = run["run_id"]
        for scope in [*settings["datasets"], "pooled"]:
            accuracy = scores.get((run_id, scope))
            if accuracy is None:
                continue
            rows.append({
                **{key: run[key] for key in ("run_id", "context", "mask", "model")},
                "dataset": scope,
                "questions": len(accuracy),
                "eval_seeds": n_seeds,
                "samples_per_question": samples_per_question,
                "samples": len(accuracy) * samples_per_question,
                "accuracy_pct": 100 * mean(accuracy.values()),
                **paired_columns(scores, run_id, base_id, scope, "base", bootstrap_draws),
                **paired_columns(scores, run_id, vanilla.get(run["context"]), scope, "vanilla", bootstrap_draws),
            })
    return {
        "complete": not incomplete,
        "eval": settings,
        "temperature": float(settings.get("temperature", TEMPERATURE)),
        "top_p": float(settings.get("top_p", TOP_P)),
        "bootstrap": {
            "seed": BOOTSTRAP_SEED, "draws": bootstrap_draws, "confidence_level": 0.95,
            "unit": "paired benchmark problem after pooling every planned generation and evaluation seed",
        },
        "incomplete_files": incomplete,
        "mask_diagnostics": mask_diagnostics(plan["runs"]),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true", help="Report fully evaluated cells while other files are pending")
    args = parser.parse_args()
    try:
        report = make_report(args.plan, args.allow_partial)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(report["rows"])
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(report['rows'])} summary rows to {args.output_dir}")
    if report["incomplete_files"]:
        print(f"{len(report['incomplete_files'])} eval files incomplete. See summary.json for paths.")


if __name__ == "__main__":
    main()
