"""Purified OPSD (PMI target) and C1 size control: avg@16, pre-registered verdicts, paired bootstrap.

Reproduces every number in docs/purified_opsd_results.md from the released evaluation outputs
(GitHub Release `results-purified-opsd-s42`, file `purified-opsd-eval-outputs.tar.gz`):

  python -m research.purified_report --eval_dir PATH/TO/fork-eval --out purified_report.md
  python -m research.purified_report --eval_dir PATH/TO/fork-eval --summary pmi8   # eval_results.txt text

Layout: <eval_dir>/<model>/<bench>/<bench>-temp_0.6-top_p_0.95.jsonl as written by run_generate.py + run_eval.py
+ research.analyze (T 0.6, top-p 0.95, 16 samples, 38,912 tokens, thinking on, seed 42).
Models: base, vanilla (model-opsd-vanilla-s42), pmi (PMI, 4 GPUs x GA 16), pmi8 (PMI, 8 x GA 8), c1 (interp, lambda 0.64).

Bootstrap: problems are resampled once per draw and shared by every model (paired), then samples are resampled
within each problem; B 10,000, seed 0. The RNG is consumed per model in ORDER, so keep ORDER to get the
published intervals.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

BENCHES = ["aime24", "aime25", "hmmt25"]
ORDER = ["base", "vanilla", "pmi", "pmi8", "c1"]
LABEL = {"base": "Base", "vanilla": "Vanilla", "pmi": "PMI (4 GPUs)", "pmi8": "PMI8", "c1": "C1"}
RESP = ["response_tokens", "reasoning_tokens", "eos", "cap_hit", "self_correction_proxy_per_1k_tokens"]
RULE = ">= +2.0 and CI above 0"
# (tag, x, y, rule): pre-registered in the author's notes before training; H0 is a training-log check, see the doc.
# H*: C1/PMI8 study, bootstrap over all five models in ORDER.
CHECKS = [("H1", "pmi8", "vanilla", RULE), ("H2 (primary, exploratory)", "pmi8", "c1", RULE),
          ("H3", "c1", "vanilla", RULE), ("H4", "pmi8", "base", "report only"),
          ("H4", "c1", "base", "report only"), ("run-to-run", "pmi8", "pmi", "report only")]
# F*: earlier 4-GPU PMI study, whose bootstrap held only these three models (in this order).
F_MODELS = ["base", "vanilla", "pmi"]
F_CHECKS = [("F1", "vanilla", "base", "< 0, CI below 0"), ("F2", "pmi", "vanilla", RULE),
            ("F3", "pmi", "base", ">= -1.0")]


def load(eval_dir, model, bench):
    """Correctness [problems, samples] ordered by question_id / sample_id, plus the raw rows."""
    path = Path(eval_dir) / model / bench / f"{bench}-temp_0.6-top_p_0.95.jsonl"
    rows = [json.loads(line) for line in open(path) if line.strip()]
    by_q = defaultdict(dict)
    for r in rows:
        by_q[r["question_id"]][r.get("sample_id", r.get("generation_id"))] = bool(r["is_correct"])
    qs = sorted(by_q)
    if len({len(v) for v in by_q.values()}) != 1:
        raise ValueError(f"{path}: unequal samples per problem")
    return np.array([[by_q[q][s] for s in sorted(by_q[q])] for q in qs], dtype=float), qs, rows


def bootstrap(mats, B=10000, seed=0):
    """{model: [B x n_bench]} accuracies (x100) per bench, paired over problems."""
    rng = np.random.default_rng(seed)
    P = [m.shape[0] for m in next(iter(mats.values()))]
    draws = {k: np.empty((B, len(P))) for k in mats}
    for b in range(B):
        pidx = [rng.integers(0, p, p) for p in P]
        for k, per_bench in mats.items():
            for j, (c, pi) in enumerate(zip(per_bench, pidx)):
                si = rng.integers(0, c.shape[1], (len(pi), c.shape[1]))
                draws[k][b, j] = np.take_along_axis(c[pi], si, axis=1).mean() * 100
    return draws


def verdict(rule, x, y, p, lo, hi):
    if rule == RULE:
        return "met" if p >= 2.0 and lo > 0 else ("not met (point >= 2.0, CI includes 0)" if p >= 2.0 else "not met")
    if rule.startswith("<"):
        return "met" if hi < 0 else "not met"
    if rule.startswith(">= -1"):
        return ("met" if p >= -1.0 else "not met") + ("; CI includes 0" if lo <= 0 <= hi else "")
    return "CI includes 0" if lo <= 0 <= hi else (f"{LABEL[x]} higher" if lo > 0 else f"{LABEL[x]} lower")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--out", default=None, help="markdown report path (default: print only)")
    ap.add_argument("--summary", choices=ORDER[1:], default=None, help="print eval_results.txt text for one model")
    a = ap.parse_args()

    mats, rows, qids = {}, {}, {}
    for m in ORDER:
        mats[m], rows[m] = [], []
        for bench in BENCHES:
            c, qs, rs = load(a.eval_dir, m, bench)
            if qids.setdefault(bench, qs) != qs:
                raise ValueError(f"{m}/{bench}: problem ids differ from other models")
            if c.shape != (30, 16):
                raise ValueError(f"{m}/{bench}: expected 30 problems x 16 samples, got {c.shape}")
            mats[m].append(c)
            rows[m].extend(rs)
    acc = {m: [c.mean() * 100 for c in mats[m]] for m in ORDER}
    mean = {m: float(np.mean(v)) for m, v in acc.items()}
    per_bench = bootstrap(mats, a.B)
    draws = {m: per_bench[m].mean(axis=1) for m in ORDER}
    draws_f = {m: v.mean(axis=1) for m, v in bootstrap({m: mats[m] for m in F_MODELS}, a.B).items()}

    def diff(x, y, j=None, f=False):
        if j is None:
            d, p = (draws_f if f else draws)[x] - (draws_f if f else draws)[y], mean[x] - mean[y]
        else:
            d, p = per_bench[x][:, j] - per_bench[y][:, j], acc[x][j] - acc[y][j]
        return p, np.percentile(d, 2.5), np.percentile(d, 97.5)

    def problems(x, y):
        dx = np.concatenate([c.mean(1) for c in mats[x]]) - np.concatenate([c.mean(1) for c in mats[y]])
        return int((dx > 0).sum()), int((dx < 0).sum()), int((dx == 0).sum())

    def resp(m):
        return {k: float(np.mean([r[k] for r in rows[m]])) for k in RESP}

    if a.summary:
        m = a.summary
        L = [f"bench     base  vanilla  {m:>7}  vs base  vs vanilla"]
        for j, bench in enumerate(BENCHES + ["average"]):
            v = [acc[k][j] if j < 3 else mean[k] for k in ("base", "vanilla", m)]
            L.append(f"{bench:<8} {v[0]:5.1f}  {v[1]:7.1f}  {v[2]:7.1f}  {v[2] - v[0]:+7.1f}  {v[2] - v[1]:+10.1f}")
        L.append("avg@16 (%), 30 problems x 16 samples per bench, 38,912-token cap, T=0.6, top-p 0.95, seed 42")
        L.append(f"paired bootstrap over problems and samples (B {a.B}, seed 0), 95% CI of the 3-bench mean:")
        for y in ("base", "vanilla") + (("c1",) if m == "pmi8" else ("pmi8",) if m == "c1" else ()):
            p, lo, hi = diff(m, y)
            better, worse, same = problems(m, y)
            L.append(f"  {m} - {y:<8} {p:+.1f} [{lo:+.1f}, {hi:+.1f}]   problems better/worse/same: {better}/{worse}/{same}")
        L += ["", "model     response_tokens  reasoning_tokens    eos  cap_hit  selfcorr/1k"]
        for k in ("base", "vanilla", m):
            v = resp(k)
            L.append(f"{k:<8} {v['response_tokens']:16.0f}  {v['reasoning_tokens']:16.0f}  {v['eos']:.3f}  "
                     f"{v['cap_hit']:7.3f}  {v['self_correction_proxy_per_1k_tokens']:11.2f}")
        print("\n".join(L))
        return

    L = ["## avg@16 (%)", "", "| Model | AIME24 | AIME25 | HMMT25 | Mean |", "|---|---|---|---|---|"]
    for m in ORDER:
        L.append(f"| {LABEL[m]} | " + " | ".join(f"{x:.1f}" for x in acc[m]) + f" | {mean[m]:.1f} |")
    L += ["", "## Pre-registered comparisons (paired bootstrap 95%)", "",
          "| # | Contrast | Point | 95% CI | Rule | Result |", "|---|---|---|---|---|---|"]
    for tag, x, y, r in CHECKS + F_CHECKS:
        p, lo, hi = diff(x, y, f=tag.startswith("F"))
        L.append(f"| {tag} | {LABEL[x]} − {LABEL[y]} | {p:+.1f} | [{lo:+.1f}, {hi:+.1f}] | {r} | "
                 f"{verdict(r, x, y, p, lo, hi)} |")
    L += ["", "## Per-bench differences (95% CI)", "", "| | AIME24 | AIME25 | HMMT25 |", "|---|---|---|---|"]
    for _, x, y, _ in CHECKS:
        cells = [f"{p:+.1f} [{lo:+.1f}, {hi:+.1f}]" for p, lo, hi in (diff(x, y, j) for j in range(len(BENCHES)))]
        L.append(f"| {LABEL[x]} − {LABEL[y]} | " + " | ".join(cells) + " |")
    L += ["", "## Problems that got better / worse (per-problem accuracy over 16 samples, 90 problems)", "",
          "| Contrast | Better | Worse | Same |", "|---|---|---|---|"]
    for _, x, y, _ in CHECKS:
        L.append(f"| {LABEL[x]} − {LABEL[y]} | " + " | ".join(str(n) for n in problems(x, y)) + " |")
    L += ["", "## Responses (mean over all evaluation outputs, research.analyze definitions)", "",
          "| Model | Response tokens | Reasoning tokens | EOS | Cap hit | Self-correction proxy / 1k |",
          "|---|---|---|---|---|---|"]
    for m in ORDER:
        v = resp(m)
        L.append(f"| {LABEL[m]} | {v['response_tokens']:.0f} | {v['reasoning_tokens']:.0f} | {v['eos']:.3f} | "
                 f"{v['cap_hit']:.3f} | {v['self_correction_proxy_per_1k_tokens']:.2f} |")
    L += ["", f"Bootstrap: B {a.B}, seed 0. H rows: models {', '.join(ORDER)}; "
          f"F rows: models {', '.join(F_MODELS)} (the earlier study's own bootstrap)."]
    text = "\n".join(L) + "\n"
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
