"""Build and audit a common parquet for the four teacher-context arms."""

import argparse
from collections import Counter, deque
import json
import os
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
import unicodedata

from research.build_context_variants import final_answer, normalize_answer
from research.evalio import BENCHES
from research.run import sha256


SOURCE_COLUMNS = ("problem", "solution", "COT_Reason")
NEW_COLUMNS = ("answer_only", "answer_only_source", "solution_shuffled", "shuffled_from_row")
BOXED_INSTRUCTION = r"Return your final response within \boxed{}."
PROOF_VERDICT = re.compile(
    r"\b(?:inequality|identity|claim|statement|result)\s+(?:has been|is|was)\s+pro(?:ved|ven)\b", re.IGNORECASE
)
DISPLAY_MATH = re.compile(r"\\\[(.*?)\\\]|\$\$(.*?)\$\$", re.DOTALL)
PROOF_PREAMBLE = re.compile(
    r"^Hence, we(?:'ve| have) (?:shown|proved)[^.]*\.\s+(?:Therefore|Thus),\s+", re.IGNORECASE
)


def normalize_problem(text):
    text = unicodedata.normalize("NFKC", text).strip()
    text = text.removesuffix(BOXED_INSTRUCTION)
    return " ".join(text.split()).casefold()


def _complete_matching(permutation, allowed):
    """Repair any remaining conflicts using augmenting paths on the allowed donor graph."""
    size = len(permutation)
    assigned_donor = [-1] * size
    assigned_row = [-1] * size
    for row, donor in enumerate(permutation):
        if allowed(row, donor):
            assigned_donor[row] = donor
            assigned_row[donor] = row

    for origin, donor in enumerate(assigned_donor):
        if donor != -1:
            continue
        parent = {}
        waiting = deque([origin])
        free = -1
        while waiting and free == -1:
            row = waiting.popleft()
            for target in permutation:
                if target in parent or not allowed(row, target):
                    continue
                parent[target] = row
                other_row = assigned_row[target]
                if other_row == -1:
                    free = target
                    break
                waiting.append(other_row)
        if free == -1:
            raise ValueError(
                f"no one-to-one shuffle is possible with the problem and answer constraints (row {origin})"
            )
        while free != -1:
            row = parent[free]
            assigned_row[free] = row
            assigned_donor[row], free = free, assigned_donor[row]
    return assigned_donor


def distinct_context_donors(problems, answers, seed):
    """Use each solution once, with a donor of a different problem and answer per row."""
    size = len(problems)
    if size != len(answers) or size < 2:
        raise ValueError("a one-to-one shuffle needs at least two aligned problems and answers")
    for name, keys in (("problem", problems), ("answer", answers)):
        if 2 * max(Counter(keys).values()) > size:
            raise ValueError(f"no one-to-one shuffle is possible: a normalized {name} occurs in over half the rows")

    def allowed(row, donor):
        return problems[row] != problems[donor] and answers[row] != answers[donor]

    # Same first shuffle and tie-breaking streams as upstream build_context_variants.
    rng = random.Random(seed)
    for _ in range(64):
        permutation = list(range(size))
        rng.shuffle(permutation)
        if all(row != donor for row, donor in enumerate(permutation)):
            break
    else:
        permutation = list(range(1, size)) + [0]

    rng = random.Random(seed + 1)
    for row, donor in enumerate(permutation):
        if allowed(row, donor):
            continue
        for _ in range(min(size * 2, 256)):
            other = rng.randrange(size)
            if allowed(row, permutation[other]) and allowed(other, donor):
                permutation[row], permutation[other] = permutation[other], donor
                break
        else:
            return _complete_matching(permutation, allowed)
    return permutation


def _valid_text_column(frame, column):
    if column not in frame:
        raise ValueError(f"required column is missing: {column}")
    values = frame[column].tolist()
    for row, value in enumerate(values):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{column} at row {row} must be a nonempty string")
    return values


def _extract_answer(solution, trace):
    answer, source = final_answer(solution, trace)
    if source != "solution_last_line":
        return answer, source

    if PROOF_VERDICT.search(answer):
        # A generic claim of proof can name the method while omitting the actual conclusion.
        # Use the last substantive displayed formula before it, skipping any empty box.
        before_verdict = solution[:solution.rfind(answer)]
        displays = list(DISPLAY_MATH.finditer(before_verdict))
        for display in reversed(displays):
            formula = " ".join((display[1] or display[2] or "").split())
            if formula and re.search(r"[A-Za-z0-9]", formula) and "\\boxed" not in formula:
                return formula, "solution_last_display"
        raise ValueError("proof verdict does not contain a final claim and has no preceding displayed formula")

    trimmed = PROOF_PREAMBLE.sub("", answer)
    if trimmed != answer:
        return trimmed, "solution_last_line_trimmed"
    return answer, source


def add_contexts(frame, seed):
    """Return the frame with context columns appended, and extraction audit metadata."""
    if set(NEW_COLUMNS).intersection(frame.columns):
        raise ValueError("source parquet already contains derived teacher-context columns")
    problems, solutions, traces = (_valid_text_column(frame, column) for column in SOURCE_COLUMNS)
    problem_keys = [normalize_problem(problem) for problem in problems]
    if "" in problem_keys:
        raise ValueError(f"problem at row {problem_keys.index('')} contains only the answer-format instruction")

    answers, sources = [], []
    for row, (solution, trace) in enumerate(zip(solutions, traces)):
        try:
            answer, source = _extract_answer(solution, trace)
        except ValueError as exc:
            raise ValueError(f"cannot extract final answer at row {row}: {exc}") from exc
        if source.startswith("solution_last_") and len(answer.splitlines()) != 1:
            raise ValueError(f"unboxed final statement is not a single line at row {row}")
        answers.append(answer)
        sources.append(source)

    answer_keys = [normalize_answer(answer) for answer in answers]
    if "" in answer_keys:
        raise ValueError(f"final answer at row {answer_keys.index('')} is empty after normalization")

    donors = distinct_context_donors(problem_keys, answer_keys, seed)
    new_frame = frame.assign(
        answer_only=answers,
        answer_only_source=sources,
        solution_shuffled=[solutions[row] for row in donors],
        shuffled_from_row=donors,
    )
    fallback_rows = [row for row, source in enumerate(sources) if source.startswith("solution_last_")]
    return new_frame, {
        "rows": len(frame),
        "shuffle_seed": seed,
        "normalized_duplicate_problem_rows": len(problems) - len(set(problem_keys)),
        "answer_sources": dict(Counter(sources)),
        "unboxed_final_statement_rows": fallback_rows,
        "unboxed_final_statement_max_characters": max((len(answers[row]) for row in fallback_rows), default=0),
    }


def eval_overlap(frame, eval_dir):
    """Audit exact normalized problem overlap for the eval files that are available."""
    import pandas as pd

    training = Counter(normalize_problem(problem) for problem in frame["problem"])
    results = {}
    for bench in BENCHES:
        path = eval_dir / f"{bench}.parquet"
        if not path.is_file():
            results[bench] = {"status": "missing", "path": str(path)}
            continue
        rows = pd.read_parquet(path, columns=["problem"])
        overlaps = []
        for index, problem in enumerate(_valid_text_column(rows, "problem")):
            matches = training[normalize_problem(problem)]
            if matches:
                overlaps.append({"question_id": index, "train_rows": matches})
        results[bench] = {
            "status": "checked",
            "path": str(path),
            "sha256": sha256(path),
            "rows": len(rows),
            "normalized_exact_overlaps": overlaps,
        }
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--expected-rows", type=int, default=15_000)
    parser.add_argument("--expected-sha256", help="optional SHA256 of the baseline training parquet")
    parser.add_argument("--eval-dir", type=Path, default=Path("data/eval"), help="audit existing eval parquets here")
    args = parser.parse_args(argv)
    if args.expected_rows < 2:
        parser.error("--expected-rows must be at least two")
    if args.expected_sha256 and not re.fullmatch(r"[0-9a-fA-F]{64}", args.expected_sha256):
        parser.error("--expected-sha256 must be a 64-digit hexadecimal SHA256")

    audit_path = args.dst.with_name(args.dst.name + ".audit.json")
    if os.path.lexists(args.dst) or os.path.lexists(audit_path):
        raise FileExistsError(f"use fresh output paths: {args.dst} and {audit_path}")
    source_hash = sha256(args.src)
    if args.expected_sha256 and source_hash != args.expected_sha256.lower():
        raise ValueError(f"baseline parquet SHA256 mismatch: expected {args.expected_sha256}, got {source_hash}")

    import pandas as pd

    frame = pd.read_parquet(args.src)
    if len(frame) != args.expected_rows:
        raise ValueError(f"expected {args.expected_rows:,} baseline rows, got {len(frame):,}")
    frame, audit = add_contexts(frame, args.seed)
    audit.update(
        source=str(args.src),
        source_sha256=source_hash,
        output=str(args.dst),
        eval_overlap=eval_overlap(frame, args.eval_dir),
    )

    args.dst.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.dst.parent, prefix=".teacher-context-") as staging:
        parquet = Path(staging) / "contexts.parquet"
        metadata = Path(staging) / "audit.json"
        frame.to_parquet(parquet, index=False)
        audit["output_sha256"] = sha256(parquet)
        metadata.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        os.link(parquet, args.dst)
        try:
            os.link(metadata, audit_path)
        except OSError:
            args.dst.unlink()
            raise

    print(f"{len(frame):,} rows -> {args.dst}")
    print(f"Answer sources: {audit['answer_sources']}")
    print(f"Dataset audit -> {audit_path}")


if __name__ == "__main__":
    main()
