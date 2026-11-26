# Teacher 맥락 × 문단 시작 loss 마스크

네 가지 teacher 맥락과 네 가지 loss 마스크를 교차해 Qwen3-1.7B를 16번 학습합니다. 학습 전 Qwen3-1.7B도 같은 설정으로 한 번 평가합니다. 학습용 teacher는 각 run이 시작한 초기 모델의 고정 복사본입니다. Student는 학습과 평가에서 문제만 받고, 학습 중 자신이 생성한 토큰을 teacher가 채점합니다.

원본 저장소의 `main`을 복제해 그 커밋에서 실험 브랜치를 만듭니다. 그 브랜치에서 학습과 평가를 끝내고 결과를 커밋한 뒤, 내 GitHub 저장소에 `main`과 실험 브랜치를 올립니다.

## 실험 조건

| 맥락 | teacher에게 주는 텍스트 | run ID의 맥락 부분 |
|---|---|---|
| 정답만 | 전체 풀이의 마지막 비어 있지 않은 `\boxed{}`. 없으면 같은 문제의 R1 trace에서 찾고, 그래도 없으면 저장된 풀이의 최종 결론을 사용 | `answer` |
| 전체 풀이 | 학습 parquet의 `solution` 전체 | `full` |
| 다른 문제 풀이 | seed 0으로 대응시킨 다른 학습 행의 `solution`. 문제가 다르고 정규화한 최종 답도 다름 | `other` |
| R1 사고 과정 | 같은 학습 행의 기존 R1 trace인 `COT_Reason` | `r1` |

| loss 방법 | run ID의 마스크 부분 | trainer 값 | 적용 방식 |
|---|---|---|---|
| 추가 없음 | `none` | `vanilla` | 공통 loss eligibility를 그대로 사용 |
| 같은 손실량의 다른 토큰 | `matched` | `decision_matched` | 한 rollout 안에서 문단 시작 각각의 현재 per-token JSD에 가까운 다른 thinking 토큰을 1:1로 매칭 |
| 같은 수의 random 토큰 | `random` | `decision_random` | 같은 rollout 안에서 문단 시작을 제외한 다른 thinking 토큰 중 같은 개수를 균등 추출 |
| 문단 시작 토큰 | `paragraph` | `decision` | 이전 토큰을 디코딩했을 때 빈 줄(`\n\n`)로 끝나는, 첫 `</think>` 이전의 loss 대상 completion 위치를 제외 |

이는 원래 E6의 토큰 단위 정의입니다. Matched와 random의 후보는 loss 대상인 같은 thinking 구간의 비문단 시작 토큰입니다. 후보가 부족하면 가용 후보까지만 뽑습니다. 이산적인 토큰들의 합이라 matched의 loss가 완전히 같아지지는 않을 수 있습니다. `summary.json`에서 실제 제외 비율과 loss 비율, matched의 타깃 대비 상대 편차 및 10% 기준을 확인합니다. 독립적으로 학습하면 각 조건의 on-policy rollout도 달라집니다. 마스크는 loss만 바꾸고 attention과 rollout 생성은 그대로 유지합니다. 평균 loss의 분모는 E6 구현대로 남은 토큰 수입니다.

기본 실행은 E5/E6와 같이 모든 학습 조건에서 completion의 첫 3개 토큰을 공통으로 제외합니다. `none`은 추가 마스크를 끕니다. upstream 설정은 시작 토큰이 덜 예측 가능할 수 있다는 이유를 들고, `DistilConfig`의 기본값은 0입니다. 실험에서 첫 3개도 포함하려면 새 태그에 `--skip-first-tokens 0`을 적용합니다. 같은 계획 안의 16개 조건에 공통 적용되며, `none`은 유효한 completion 토큰 전체를 사용합니다. [E5/E6 설계](https://github.com/msjk27/opsd-fork-suppression-baseline/blob/6ea7eb65026a4d5f6e5273951d5ea82d843709f5/docs/e5e6_preregistration.md) · [upstream 설정](https://github.com/princeton-pli/rethinking-opsd-for-thinking-models/blob/46ccfbddeb92c3bb8b9602a1e6644eb9fa8f7c04/opsd/config.py#L652)

## 1. 원본 main에서 실험 브랜치 만들기

VS Code의 **Remote SSH**로 GPU 서버에 접속한 뒤 터미널에서 실행합니다. `upstream`은 `msjk27` 원본 저장소입니다. 아래 `git rev-parse`가 출력하는 두 해시가 같으면 방금 복제한 `main`은 원본과 같은 커밋입니다.

```bash
git clone --branch main --single-branch --origin upstream \
  https://github.com/msjk27/opsd-fork-suppression-baseline.git opsd-local
cd opsd-local
git rev-parse main upstream/main
git switch -c experiment/teacher-context-loss-mask main
```

`teacher-context-from-main.patch`를 내려받아 GPU 서버의 `opsd-local` 상위 폴더에 둡니다. 파일명에 접미사가 붙으면 `teacher-context-from-main.patch`로 저장합니다. 이 패치에는 실험 코드와 필요한 E5/E6 변경이 함께 들어 있습니다. 원본 `main` 커밋 `1b37b09`에서 적용을 검증했습니다.

```bash
git apply --check --index ../teacher-context-from-main.patch &&
git apply --index ../teacher-context-from-main.patch &&
git diff --cached --check &&
git commit -m "Add teacher-context and decision-mask experiment" &&
git rev-parse main upstream/main HEAD^
```

커밋 직후 마지막 명령이 출력하는 세 해시가 같으면 원본 `main` 바로 위에 실험 코드 커밋이 생긴 상태입니다.

```text
research/
  teacher_context_data.py      공통 학습 parquet 및 입력 감사 로그 생성
  teacher_context_matrix.py    16개 config 생성, 학습 및 평가 실행
  teacher_context_report.py    점수·차이·95% CI·matched balance 집계
tests/
  test_teacher_context_report.py
docs/
  teacher_context_matrix_ko.md
runs/teacher-context/<tag>/   계획·생성 config·평가 원본, Git 제외
runs/tc-<tag>-*/checkpoint/   각 arm의 최종 모델, Git 제외
results/teacher-context/<tag>/ Git에 올릴 요약
```

## 2. 원본과 같은 Python 환경과 데이터

기존 E5/E6의 `vanilla_4096_3090_paper.json`을 직접 상속합니다. 기본값은 RTX 3090 4개 × microbatch 1 × gradient accumulation 16이며, effective batch 64, 1 epoch, 학습 seed 42, bf16/FSDP, LR 5e-6, cosine, warmup 0.1, prompt 25,000 및 completion 4,096 cap입니다. Student/teacher 모두 thinking ON, frozen teacher, generalized JSD α=.5, β=0, chunk 512, 학습 샘플링 T=1.0/top-p=1.0/top-k 제한 없음, colocated vLLM .40을 그대로 사용합니다. 8 GPU가 필요하면 계획 생성에서 `--train-gpus 8`을 선택합니다.

```bash
bash envs/setup.sh
source envs/train/.venv/bin/activate
python --version
uv pip check
nvidia-smi -L
python -m unittest discover -s tests -v
```

팀의 기존 base snapshot을 쓰는 경우 아래 SHA와 경로를 그 snapshot으로 맞춥니다. 새로 받을 경우 다음은 확인한 Qwen3-1.7B revision입니다.

```bash
QWEN_REVISION=70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
hf download Qwen/Qwen3-1.7B --revision "$QWEN_REVISION" --local-dir models/Qwen3-1.7B
```

팀의 원본 학습·평가 parquet가 있으면 `data/raw/openthoughts_math_filtered_15k.parquet`와 `data/eval/{aime24,aime25,hmmt25}.parquet`에 두고 그대로 사용합니다. 새로 만들 때는 upstream 명령을 사용합니다. 원본 스크립트는 원격 데이터 revision을 자동 고정하지 않으므로 팀 파일이 있다면 그 SHA256과 함께 비교합니다.

```bash
python data_tools/build_openthoughts_30k.py
python data_tools/make_openthoughts_15k_subset.py
python data_tools/build_eval_sets.py
sha256sum data/raw/openthoughts_math_filtered_15k.parquet data/eval/*.parquet
```

```bash
python -m research.teacher_context_data \
  data/raw/openthoughts_math_filtered_15k.parquet \
  data/raw/openthoughts_teacher_context_15k.parquet \
  --seed 0
```

원본 parquet의 팀 SHA가 있으면 위 명령에 `--expected-sha256 <팀의 SHA256>`을 추가합니다. 생성한 `data/raw/openthoughts_teacher_context_15k.parquet.audit.json`에는 source/output SHA, 15,000행 확인, 정답 추출 출처, train/eval 문항의 정규화 문자열 일치 결과가 있습니다. 형태가 바뀐 유사 문항까지 검출하는 검사는 아닙니다. 기존 파일은 새 파일 이름을 사용하거나 옮긴 뒤 재시도합니다.

## 3. 계획 생성과 학습

```bash
TAG=e5e6
PLAN="runs/teacher-context/$TAG/plan.json"
python -m research.teacher_context_matrix prepare \
  --tag "$TAG" --model-revision "$QWEN_REVISION" --train-gpus 4 --skip-first-tokens 3
python -m research.teacher_context_matrix train --plan "$PLAN" --dry-run
```

`--dry-run`에서 16개의 launcher 명령과 각 torchrun 인자를 확인할 수 있습니다. `matched`, `random`, `paragraph`는 원래 E6 chunked loss 경로를 탑니다. 아래는 먼저 전체 풀이/no 추가 마스크 한 조건을 실행하는 예입니다. 모두 돌릴 때는 `--run-id`를 뺍니다. 완료된 run은 건너뛰므로 이어서 나머지를 실행할 수 있습니다.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m research.teacher_context_matrix train --plan "$PLAN" \
  --run-id "tc-$TAG-full-none-s42"
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m research.teacher_context_matrix train --plan "$PLAN"
```

`runs/tc-<tag>-<context>-<mask>-s42/`에는 launcher가 만든 `manifest.json`, `hardware.txt`, `status.json`과 최종 checkpoint가 있습니다. 실패한 run은 예를 들어 `mv runs/tc-e5e6-full-none-s42 runs/tc-e5e6-full-none-s42-failed1`로 보관 후 같은 `--run-id`를 다시 실행합니다. 기본 설정은 마지막 모델만 저장합니다.

## 4. Base와 학습 모델 공통 평가

기본 계획은 AIME24/AIME25/HMMT25 각각 30문항, completion cap 38,912, T=.6, top-p=.95, thinking ON, seed 42/43/44 각각 16회입니다. 계획은 문항당 총 48개의 응답을 평가합니다. 기본 vLLM 설정은 GPU 1개, batch size 1입니다. GPU 메모리 여건에 따라 계획 생성 시 `--eval-gpus 2`를 적용할 수 있습니다. `CUDA_VISIBLE_DEVICES`에도 같은 개수의 장치를 지정합니다. 설정을 바꿔 짧은 점검 평가를 하려면 새 태그에 `--eval-max-tokens 1024 --eval-generations 1 --eval-seeds 42`를 지정합니다.

```bash
python -m research.teacher_context_matrix eval --plan "$PLAN" \
  --run-id "tc-$TAG-base" --dry-run
CUDA_VISIBLE_DEVICES=0 python -m research.teacher_context_matrix eval --plan "$PLAN" \
  --run-id "tc-$TAG-base"
CUDA_VISIBLE_DEVICES=0 python -m research.teacher_context_matrix eval --plan "$PLAN"
```

평가는 upstream `run_generate.py`의 vLLM과 inline 채점을 사용합니다. JSONL과 명령 기록은 `runs/teacher-context/<tag>/eval/<run-id>/<benchmark>/seed-<seed>/`에 있습니다. 재실행 시 기존 JSONL의 문항과 샘플 개수를 확인하고 완료된 평가를 건너뜁니다. 특정 seed 파일의 샘플이 누락되면 해당 디렉터리를 옮기고 같은 run의 평가를 다시 실행합니다. Upstream은 중간 파일에서 이미 나타난 문제 ID를 완료된 것으로 간주합니다.

## 5. 결과 요약 만들고 실험 브랜치에 커밋하기

```bash
RESULT="results/teacher-context/$TAG"
python -m research.teacher_context_report --plan "$PLAN" --output-dir "$RESULT"
cp "$PLAN" "$RESULT/plan.json"
cp data/raw/openthoughts_teacher_context_15k.parquet.audit.json "$RESULT/data-audit.json"
```

`summary.csv`는 각 benchmark 및 `pooled` 정확도, base 대비 차이와 동일 맥락 `none` 대비 차이를 %p로 기록합니다. `summary.json`에는 위 수치와 matched 마스크의 실제 balance가 있습니다. paired bootstrap의 단위는 평가 문제이며, 여기서 얻은 95% CI는 학습 시드 간 변동을 포함하지 않습니다. 전체 평가가 완료되기 전에 확인할 때는 `--allow-partial`을 붙입니다.

```bash
git branch --show-current
git add -- "$RESULT"
git diff --cached --stat
git commit -m "Add teacher-context experiment results"
```

현재 브랜치가 `experiment/teacher-context-loss-mask`인지 확인합니다. Git에는 코드와 결과 요약을 커밋하고, 가중치와 입력 parquet, 전체 응답 JSONL은 GPU 서버에 보관합니다.

## 6. 학습 후 내 GitHub에 두 브랜치 올리기

실험 결과까지 커밋한 뒤 내 GitHub 계정에 빈 저장소를 만듭니다. 아래는 GitHub CLI로 비공개 저장소를 생성하는 예입니다. GitHub 웹에서 빈 저장소를 이미 만들었다면 `gh repo create` 줄을 건너뛰고 `MY_REPO`에 그 저장소의 `계정/이름`을 지정합니다.

```bash
gh auth login
gh auth setup-git
MY_REPO="$(gh api user --jq .login)/opsd-fork-suppression-baseline"
gh repo create "$MY_REPO" --private
git remote add origin "https://github.com/$MY_REPO.git"
git push -u origin main
git push -u origin experiment/teacher-context-loss-mask
git ls-remote --heads origin main experiment/teacher-context-loss-mask
```

`origin`은 내 GitHub 저장소입니다. 내 저장소의 `main`에는 복제한 원본 커밋이 올라가고, 실험 브랜치에는 그 커밋 위에 실험 코드와 결과가 올라갑니다.
