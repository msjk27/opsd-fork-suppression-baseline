# Purified OPSD (PMI target) on the team 1.7B setting

han0js, runs 2026-11-20 – 11-26, write-up 2026-11-30. Branch `jisoo/purified-opsd`.

**Question.** The team baseline reproduced the OPSD degradation on Qwen3-1.7B (Base 36.2 → Vanilla 31.9, `PLAN.md`).
Does the PMI target of *Purified OPSD* (arXiv 2607.02234, §3.2 eq. 13–18) prevent it, and if so, is it because of the
target's *direction* (removing what the teacher gets from the reference solution alone) or only because it moves the
student *less*?

**Answer so far.**

1. PMI prevents the degradation. PMI8 − Vanilla = **+6.4 [+2.9, +10.0]**, reproduced from an earlier 4-GPU run
   (+6.7 [+3.5, +10.1]). The two PMI trainings differ by −0.3 [−3.7, +3.1].
2. PMI keeps Base accuracy but there is no evidence that it beats Base: PMI8 − Base = +2.0 [−1.2, +5.4].
3. Direction vs. magnitude is **not settled**. The C1 size control (geometric interpolation toward the teacher, λ 0.64)
   was meant to move the student as much as PMI, but on its own rollouts it moved 1.53× more (pre-registered check H0
   failed). PMI8 − C1 = +4.0 [+0.9, +7.2] is therefore exploratory. Step size orders the three runs the same way as
   accuracy (Vanilla > C1 > PMI8 in KL to Base; 31.0 < 33.3 < 37.4), so magnitude alone can explain the ordering.

One seed (42) throughout.

## 1. What was added

All new options default to the original behaviour; vanilla runs are unchanged (CPU tests compare the loss and gradient).

| Option | File | Target written into the teacher slot of the chunked JSD |
|---|---|---|
| `research_target=pmi` (`pmi_beta` 1, `pmi_clip` 10, `pmi_center` true) | `research/pmi.py` | Δ = center(log πT(·\|q, r) − log πref(·\|r)); log P = log_softmax(log π0(·\|q) + c·tanh(Δ / c) / β), c 10 |
| `research_target=interp` (`interp_lambda`) | `research/interp.py` | log P = log_softmax(log π0 + λ (log πT − log π0)), "C1" |
| `research_target=floor` (`floor_mode`, `floor_kappa`, …) | `research/floor.py` | hesitation floor; code, configs and tests only, **never trained** |

- π0 = frozen initial model on the student prompt, πT = the same frozen model on the team teacher prompt
  (problem + reference solution), πref = the frozen model on the teacher prompt with the leading `{problem}\n\n` removed
  (reference probe, built by `train.py` into a `ref_prompt` column only when `research_target=pmi`).
- The frozen forwards (3 for PMI, 2 for C1) run first, in float32 per 512-position chunk, and only the bf16 log P stays
  alive through the student forward/backward. Then the team loss (generalized JSD, α 0.5) runs unchanged with
  teacher temperature 1.
- Training logs `pmi/*` or `interp/*`: `kl_target_base`, `kl_teacher_base`, `kl_target_teacher`, top-1 agreement, clip fraction.
- `opsd/config.py` rejects the new targets unless `chunked_loss=true`, `research_mask=vanilla` and every other teacher
  variant is off. **Decision masks (E6) cannot be combined with these targets yet**; that would be a new experiment.
- Comments and config `status` strings mention `purified-opsd/SPEC_fork.md §n` or `README.md Bn`: these are the
  author's lab notes; everything needed is in this file.

Commits: `fc2b2a1` is the exact tree that trained PMI8 and C1 (tag `purified-opsd-train-code`; the training manifests
record it as lab commit `c4b26a2`). `64ea06b` adds the floor target and 4-GPU configs. The merge commit brings in
`mssuk/fork-suppression`; CPU tests pass on the merge in the training env (71 passed, 2 skipped for data not
in the repo). The GitHub CI job used to install only torch before `unittest`, so six team tests in `test_e1e4`
and `test_e5e6` failed there (numpy/datasets missing), as on `mssuk/fork-suppression` since `6ea7eb6`. On this
branch the job installs `requirements-research-test.txt` (pinned to `envs/train/uv.lock`) first, so those tests and
the chunked-loss tests of every target run in CI.

> **GPU status:** only `fc2b2a1` has run on GPUs. `64ea06b`, the merge and later commits are tested on CPU only;
> no GPU run, not even a smoke run, has used them yet. To reproduce the released models, check out
> `purified-opsd-train-code`. Before a full run from the branch tip, run a smoke config first
> (`pmi_4096_3090_smoke.json`, `vanilla_4096_3090_smoke.json`: 2 steps on the first 128 training rows, made with
> `python -c "import pandas as p; p.read_parquet('data/raw/openthoughts_math_filtered_15k.parquet').head(128).to_parquet('data/raw/openthoughts_math_filtered_smoke128.parquet')"`).

## 2. Setup

Identical to team Run A (`configs/research/vanilla_4096_3090.json`) except the target keys and `save_strategy=no`
(final model only; FSDP optimizer checkpoints did not fit on the server disk):

| | Vanilla (team release) | C1 | PMI8 | PMI (4 GPUs) |
|---|---|---|---|---|
| config | `vanilla_4096_3090` | `interp064_4096_3090` | `pmi_4096_3090` | `pmi_4096_3090_4gpu` |
| target | teacher | interp, λ 0.64 | PMI, β 1, clip 10, centered | same as PMI8 |
| GPUs × per-device batch × GA | 8 × 1 × 8 | 8 × 1 × 8 | 8 × 1 × 8 | 4 × 1 × 16 |
| training time (RTX 3090) | 6.5 h | 7.25 h | 7.94 h | 12.9 h |

Shared: Qwen3-1.7B, 15k OpenThoughts math prompts (`train_file_path` sha256 `21ffb50e3a20467e9cb8073d24768001cf9e9de0ab31aa5325747afa4cf5780f`),
1 epoch = 234 steps, batch 64, LR 5e-6 cosine, warmup 0.03, grad clip 1.0, JSD α 0.5, rollout 4,096 tokens at T 1.0,
top-k 50, seed 42, env `envs/train/uv.lock` (torch 2.9.0, transformers 4.57.1, trl 0.24.0, vllm 0.12.0).

λ 0.64 was chosen before training so that KL(C1 target ‖ Base) matched PMI on 256 Base rollouts (0.0264 vs 0.0262).

## 3. Evaluation

Team long-budget pipeline, one GPU per (model, bench), run from the repo root:

```bash
python run_generate.py --model_name MODEL --dataset aime24 --output_dir OUT/aime24 --batch_size 30 \
    --max_tokens 38912 --num_gpus 1 --temperature 0.6 --top_p 0.95 --num_generation 16 \
    --enable_thinking true --seed 42 --research_metrics
python run_eval.py --file_path OUT/aime24/aime24-temp_0.6-top_p_0.95.jsonl
python -m research.analyze --graded OUT/aime24/aime24-temp_0.6-top_p_0.95.jsonl \
    --responses OUT/aime24/aime24-temp_0.6-top_p_0.95.jsonl --output OUT/aime24/research_metrics.json
```

Base and Vanilla were re-evaluated with this exact pipeline and seed, and all verdicts use these values
(Base 35.3 and Vanilla 31.0, vs. 36.2 and 31.9 in `PLAN.md`, which did not fix the seed). Base, Vanilla and PMI (4 GPUs)
were evaluated on one server, PMI8 and C1 on another (both RTX 3090, same pipeline).

## 4. Results

avg@16 (%), 30 problems × 16 samples per bench:

| Model | AIME24 | AIME25 | HMMT25 | Mean | vs Base |
|---|---|---|---|---|---|
| Base | 49.4 | 35.4 | 21.2 | 35.3 | – |
| Vanilla | 38.3 | 33.1 | 21.5 | 31.0 | −4.4 |
| C1 (λ 0.64) | 44.2 | 34.8 | 21.0 | 33.3 | −2.0 |
| PMI (4 GPUs) | 53.1 | 37.3 | 22.7 | 37.7 | +2.4 |
| PMI8 | 48.5 | 39.2 | 24.4 | 37.4 | +2.0 |

Pre-registered verdicts (rules fixed before training). Paired bootstrap 95%: problems resampled once per draw and
shared by all models, samples resampled within each problem, B 10,000, seed 0.

| # | Contrast | Point | 95% CI | Rule | Result |
|---|---|---|---|---|---|
| H0 | mean `kl_target_base`, C1 / PMI8 | 1.53 | – | within ±25% | **not met** → H2 exploratory |
| H1 | PMI8 − Vanilla | +6.4 | [+2.9, +10.0] | ≥ +2.0, CI above 0 | **met** |
| H2 (primary) | PMI8 − C1 | +4.0 | [+0.9, +7.2] | ≥ +2.0, CI above 0 | met, exploratory (H0) |
| H3 | C1 − Vanilla | +2.4 | [−0.3, +5.2] | ≥ +2.0, CI above 0 | not met (CI includes 0) |
| H4 | PMI8 − Base | +2.0 | [−1.2, +5.4] | report only | CI includes 0 |
| H4 | C1 − Base | −2.0 | [−5.1, +1.0] | report only | CI includes 0 |
| – | PMI8 − PMI (4 GPUs) | −0.3 | [−3.7, +3.1] | report only | CI includes 0 |
| F1 | Vanilla − Base | −4.4 | [−7.6, −1.2] | < 0, CI below 0 | met |
| F2 | PMI (4 GPUs) − Vanilla | +6.7 | [+3.5, +10.1] | ≥ +2.0, CI above 0 | met |
| F3 | PMI (4 GPUs) − Base | +2.4 | [−0.8, +5.5] | ≥ −1.0 | met, CI includes 0 |

F rows come from the earlier 4-GPU study, whose bootstrap held only Base, Vanilla and PMI (4 GPUs).
Per-bench intervals and per-problem counts: `python -m research.purified_report` (section 5).
Problems better / worse: PMI8 vs Vanilla 40 / 14, PMI8 vs C1 36 / 12, C1 vs Vanilla 27 / 17 (of 90).

Training diagnostics (mean over 234 steps):

| | C1 | PMI8 | PMI (4 GPUs) |
|---|---|---|---|
| `kl_target_base` | 0.0328 | 0.0214 | 0.0215 |
| `kl_teacher_base` (on own rollouts) | 0.0909 | 0.0675 | 0.067 |
| `kl_target_teacher` | 0.0119 | 0.0939 | – |
| top-1 target = Base / = teacher | 96.6% / 97.8% | 97.2% / 93.8% | – |
| grad norm median / max | 0.085 / 0.573 | 0.077 / 0.378 | – |
| training rollout length / at 4,096 cap | 3,352 / 51% | 3,726 / 72% | – |

Why H0 failed: at step 1 the two runs see the same rollouts and the ratio is 1.17. As training goes on,
`kl_teacher_base` on the student's own rollouts rises for C1 (0.09) and falls for PMI8 (0.067), so the ratio settles
at 1.4–1.5. A λ matched on Base rollouts does not stay matched on the on-policy trajectory. Grad clip 1.0 never fired.

Responses (all evaluation outputs, `research.analyze` definitions):

| Model | Response tokens | EOS | Cap hit | Self-correction proxy / 1k |
|---|---|---|---|---|
| Base | 18,628 | 0.978 | 0.022 | 8.74 |
| Vanilla | 14,192 | 0.992 | 0.008 | 8.16 |
| C1 | 16,019 | 0.992 | 0.008 | 8.29 |
| PMI (4 GPUs) | 20,668 | 0.949 | 0.051 | 8.97 |
| PMI8 | 20,868 | 0.939 | 0.061 | 8.86 |

PMI keeps (slightly lengthens) Base's long responses and self-correction rate; Vanilla shortens them, C1 sits close to Vanilla.

## 5. Released files and how to reproduce

| Release tag | Contents |
|---|---|
| `model-opsd-pmi8-s42` | PMI8 weights (bf16), tokenizer, model card, `training_manifest.json`, `eval_results.txt`, `SHA256SUMS` |
| `model-opsd-c1-interp064-s42` | C1 weights, same layout |
| `results-purified-opsd-s42` | `purified-opsd-eval-outputs.tar.gz` (all 15 evaluation jsonl files with responses, metrics, research_metrics), `purified-opsd-train-logs.tar.gz` (training logs with per-step `pmi/*` and `interp/*`, manifests), `SHA256SUMS` |

Weights are the bf16 cast of the fp32 training weights, which is what vLLM ran during evaluation (`run_generate.py`
loads with `dtype="bfloat16"`); every tensor was checked bit for bit against the fp32 cast. No optimizer states were
saved, so a run can start from these weights but cannot be resumed. The PMI (4 GPUs) weights are not released.

```bash
bash download_model.sh models/qwen3-1.7b-opsd-pmi8-s42 model-opsd-pmi8-s42
bash download_model.sh models/qwen3-1.7b-opsd-c1-interp064-s42 model-opsd-c1-interp064-s42

# every table above from the released evaluation outputs (CPU, ~10 s)
tar -xzf purified-opsd-eval-outputs.tar.gz            # -> fork-eval/{base,vanilla,pmi,pmi8,c1}/{aime24,aime25,hmmt25}/
python -m research.purified_report --eval_dir fork-eval

# retrain (8 × RTX 3090; refuses an existing run id)
python -m research.run --config configs/research/pmi_4096_3090.json --run-id pmi-3090-s42
python -m research.run --config configs/research/interp064_4096_3090.json --run-id interp064-3090-s42
```

In `fork-eval/`, `pmi` is the 4-GPU PMI run and `pmi8` the 8-GPU one.

## 6. Limitations and next steps

- One seed. The standard error of one contrast is about 1.2–1.5 points, so differences below ~3.5 points can be missed.
- Two evaluation servers (see section 3). The two PMI trainings differ by only 0.3, but that is one pair.
- The branch tip (after merging `mssuk/fork-suppression`) has not run on GPUs yet (section 1).
- Next (on hold): **C1′**, the size control matched on the on-policy trajectory (λ ≈ 0.52 from the training logs
  above, chosen after seeing these results). If PMI8 still beats a size-matched C1′, the direction claim holds.
- Not tried: combining the PMI target with the E6 decision masks; the hesitation floor target (`research_target=floor`,
  config `floor_t05_4096_3090_4gpu`).
