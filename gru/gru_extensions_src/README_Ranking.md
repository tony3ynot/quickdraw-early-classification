# GRU + Ranking Loss 실행 안내

기존 2-layer GRU 구조를 유지하고 `Dense CE + λ × Ranking Loss`로 처음부터 재학습한 뒤, 기존 GRU baseline과 비교합니다. 기존 baseline 가중치에서 fine-tune하지 않습니다. 기존 `~/runs/gru2_20cls`를 보존하고, 별도 폴더 `~/gru_ranking`에서 실행합니다.

기본 λ=6은 원논문에서 validation으로 선택한 값을 참고한 사전 설정입니다. QuickDraw에서 최적이라고 확인된 값은 아닙니다. 실제 새 학습·평가 결과는 이 패키지를 VM에서 실행한 뒤 생성됩니다. 현재 제작 환경에는 PyTorch/GPU가 없어 실제 GPU 검증은 아래 smoke 명령으로 진행해야 합니다.

## 1. ZIP 업로드·압축 해제

`QuickDraw_GRU_RankingLoss.zip`을 컴퓨터에 다운로드하고 VM의 일반 SSH 창에서 홈 디렉터리로 업로드합니다. 명령은 하나씩 실행합니다.

```bash
ls -lh ~/QuickDraw_GRU_RankingLoss.zip
```

```bash
python3 -m zipfile -e ~/QuickDraw_GRU_RankingLoss.zip ~
```

## 2. tmux와 기존 환경

```bash
tmux new -s gru_rank
```

세션이 이미 있으면 `tmux attach -t gru_rank`로 기존 작업을 먼저 확인합니다. tmux 안에서 실행합니다.

```bash
cd ~/gru_ranking
```

```bash
source ~/venvs/qd/bin/activate
```

```bash
nvidia-smi
```

```bash
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print('BF16:', torch.cuda.is_bf16_supported())"
```

`CUDA: True`, `BF16: True`와 L4를 확인합니다. 기존에 잘 동작한 PyTorch·드라이버를 재설치하지 않습니다. ECEC와 Ranking 실험은 같은 GPU에서 순서대로 실행합니다. 스크립트도 다른 GRU 실험이 실행 중이면 중복 실행을 막습니다.

## 3. 체크포인트·데이터·계획 확인

```bash
ls -lh ~/runs/gru2_20cls/best.pt
```

```bash
python -m qd_gru.data --config configs/ranking.yaml
```

공식 train 1,400,000 / valid 50,000 / test 50,000개가 확인되어야 합니다. 기존 데이터 경로가 다르면 `configs/ranking.yaml`의 `data.raw_dir`, `data.cache_dir`, `experiment.baseline_checkpoint`를 맞춥니다.

```bash
bash scripts/run_ranking.sh --plan
```

이 명령은 실행할 경로와 epoch·λ 등을 보여주며 학습을 시작하지 않습니다.

## 4. 작은 GPU 시험 실행

```bash
bash scripts/smoke_ranking.sh
```

단위 검사, 별도 이름으로 20 step Ranking 학습, validation 1,000개·test 64개를 이용한 비교 전체 흐름을 확인합니다. 시험에서는 ECEC 결합도 점검합니다. 결과는 `_smoke_…` 디렉터리에 분리되며, 정식 결과나 정식 학습 재개 지점으로 사용하지 않습니다. 오류가 있으면 정식 학습 전에 해결합니다. `--limit`나 `--valid-limit`만 줄이면 학습은 여전히 30 epoch이므로 짧은 점검에는 반드시 이 smoke 명령을 사용합니다.

## 5. 기본 실험: λ=6으로 한 번 학습

```bash
bash scripts/run_ranking.sh
```

다음 두 조건을 자동으로 비교합니다.

| 조건 | 모델 | 정지 정책 |
|---|---|---|
| Baseline + Fixed 0.90 | 완료한 기존 GRU의 best checkpoint | 최대 softmax ≥ 0.90 |
| Ranking + Fixed 0.90 | Ranking Loss로 재학습한 GRU의 best checkpoint | 최대 softmax ≥ 0.90 |

두 조건 모두 동일한 test 50,000개를 batch 1·FP32로 평가하고, prefix 전체 재추론과 hidden state 재사용을 각각 실제 실행합니다. 학습이 완료되어도 비교 평가가 이어지므로 마지막 `COMPLETE: …/comparison.md` 메시지까지 확인합니다.

| 학습 항목 | 설정 |
|---|---|
| 모델 | Linear(3→256) → 단방향 GRU 2층(hidden 256) → LayerNorm → Linear(256→20) |
| 파라미터 | 796,180개; baseline과 동일 |
| 초기화 | seed 0에서 새로 초기화; baseline checkpoint는 비교에만 사용 |
| Epoch / batch | 30 / 512, shuffle·drop_last=True |
| Loss | 유효 점 Dense CE + 6 × 과거 최대 margin ranking |
| Optimizer | AdamW, lr 0.001, weight decay 0.05 |
| Schedule / clipping | 1,000 step warmup 후 cosine; gradient norm 1.0 |
| 정밀도 | 학습 BF16 autocast; validation·test FP32 |
| 체크포인트 선택 | 전체 validation의 10~100% 관찰률 정확도 평균이 가장 높은 epoch |

과거 최대 margin을 학습 목표로 사용할 때만 gradient를 차단합니다. GRU hidden state를 detach하거나 일반적인 BPTT를 끊지 않습니다. 첫 점의 ranking penalty는 0이며 padding을 제외하고, 전체 유효 점 개수로 나눕니다.

이전 baseline의 순수 학습 시간이 약 3.26시간이었지만 Ranking Loss 학습 시간은 아직 측정하지 않았습니다. 실제 시간과 추가 평가 시간은 이번 로그로 확인해야 합니다.

## 6. 선택 실험 A: λ를 validation으로 비교

기본 단일 λ 실험과 구분되는 추가 실험입니다.

```bash
bash scripts/run_ranking_sweep.sh
```

기본 후보 1, 3, 6 각각을 같은 seed에서 30 epoch씩 학습합니다. 각 후보의 best validation 평균 정확도를 비교해 하나를 선택하고, 선택이 끝난 후에만 최종 test를 평가합니다. 같은 점수라면 더 작은 λ를 선택합니다. test 수치로 λ를 다시 선택하지 않습니다.

완료한 동일 λ 실행이 있으면 체크포인트를 재사용합니다. 세 실행을 모두 새로 한다면 총 90 epoch이며, 이전 baseline 시간의 단순 환산은 약 9.8시간입니다. 이것은 새 Ranking 학습의 실제 소요 시간 보장이 아니며 평가 시간도 별도입니다. 기본 한 번 실행보다 계산 예산이 큽니다.

후보를 명시할 수도 있습니다. 예를 들어 λ=0은 baseline Dense CE와 같은 목적 함수를 검증하는 대조군입니다.

```bash
bash scripts/run_ranking_sweep.sh --lambdas 0 1 6
```

결과는 `~/runs/gru2_20cls_ranking_compare_sweep`에 저장됩니다.

## 7. 선택 실험 B: ECEC까지 결합해 네 조건 비교

```bash
bash scripts/run_ranking_with_ecec.sh
```

기본 λ=6 학습이 끝났다면 해당 모델을 재사용합니다. 다음 네 주요 조건과 각 모델의 validation-matched fixed 대조군을 비교합니다.

1. Baseline + Fixed 0.90
2. Baseline + ECEC
3. Ranking + Fixed 0.90
4. Ranking + ECEC

모델을 바꾼 효과와 정지 규칙을 바꾼 효과를 나누어 볼 수 있습니다. 두 ECEC 정책은 각 모델의 validation 출력에 별도로 적합합니다. 결과는 `~/runs/gru2_20cls_ranking_compare_with_ecec`에 저장됩니다. 정책 수가 늘어나므로 온라인 평가 시간도 추가됩니다. λ 탐색과 결합을 함께 실행하려면 `bash scripts/run_ranking_sweep.sh --with-ecec`를 사용하며 출력 디렉터리에 두 접미사가 붙습니다.

## 8. 연결 끊기·재개

화면에서 나오려면 **Ctrl+B를 누르고 손을 뗀 뒤 D**를 누릅니다. VM은 계속 켜 두어야 합니다.

```bash
tmux attach -t gru_rank
```

SSH 연결만 끊겼다면 먼저 기존 세션에 돌아옵니다. VM 재부팅 등으로 프로세스 자체가 종료되었다면 같은 정식 명령을 다시 실행합니다. 학습은 마지막 완료 epoch의 `last.pt`에서 재개하며, 중단된 epoch는 다시 실행합니다. 학습 완료 후 평가 중 중단되었다면 완료한 모델을 재사용하고 평가를 다시 수행합니다.

같은 실행 이름의 λ·구조·학습 스케줄을 바꾸어 재개하지 않습니다. λ 후보 비교는 sweep 명령을 사용합니다. 다른 데이터·seed·학습 조건으로 실험하려면 `train.out_dir`와 `experiment.output_dir`를 기존 실행과 다른 위치로 바꿔야 합니다. 워크플로가 λ별 모델 이름을 만들므로 설정의 `run_name`만 바꾸어 새 실험이 되는 것은 아닙니다. 예측 캐시가 변경된 checkpoint·데이터·환경을 감지하면 재사용을 거부하므로, 별도 비교에는 새로운 `experiment.output_dir`를 지정합니다. 원본 데이터나 baseline 결과를 지울 필요는 없습니다.

학습 중 본 화면의 Ctrl+C는 작업을 중단합니다. 로그는 다른 SSH 창에서 확인합니다.

```bash
tail -n 20 ~/runs/gru2_20cls_rank_lam6/train.log
```

## 9. 결과 보기·다운로드

```bash
cat ~/runs/gru2_20cls_ranking_compare/comparison.md
```

```bash
cat ~/runs/gru2_20cls_ranking_compare/kakao_summary.txt
```

| 경로 | 내용 |
|---|---|
| `~/runs/gru2_20cls_rank_lam6/` | 새 모델의 best.pt·last.pt·학습 요약·epoch history·로그 |
| `~/runs/gru2_20cls_ranking_compare/comparison.md` | 공통 지표·비교 변화량·관찰률별 정확도·보정 진단 |
| `comparison.json` | 상세 수치와 선택·환경 기록 |
| `ranking_selection.json` | λ 후보·선정 기준·선택 결과 |
| `kakao_summary.txt` | 카톡 공유용 요약 |
| `*_records.npz` | 실제 test 정지·연산·시간 기록 |
| `figures/` | matplotlib이 있으면 생성하는 비교 그림 |

matplotlib이 없으면 수치 보고서는 그대로 생성합니다. PNG가 필요하고 `uv`가 설치되어 있다면 활성 가상환경에서 다음 명령으로 선택 설치할 수 있습니다.

```bash
uv pip install 'matplotlib>=3.8,<4'
```

평가를 이미 완료했다면 GPU 추론을 반복하지 않고 그림·보고서만 다시 만듭니다.

```bash
python -m qd_exp.report --result ~/runs/gru2_20cls_ranking_compare/comparison.json
```

기본 실험 결과와 새 모델을 함께 다운로드하려면:

```bash
python -m qd_exp.pack_results --results ~/runs/gru2_20cls_ranking_compare --output ~/gru_ranking_results.tar.gz
```

SSH 파일 다운로드 기능에 `/home/yehwon0106/gru_ranking_results.tar.gz`를 입력합니다. 이 압축에는 보고서·측정 기록·선택된 baseline/Ranking 가중치와 학습 로그를 포함하고 큰 prediction cache는 제외합니다. sweep·ECEC 결합을 실행했다면 `--results`를 실제 비교 폴더로 바꾸면 선택 모델을 자동으로 찾습니다.

## 비교할 때 확인할 점

정지 정확도와 평균 관찰 비율뿐 아니라 관찰률별 정확도·confidence·ECE15를 함께 확인합니다. Ranking Loss가 margin의 흔들림을 줄이더라도 고정 0.90 정지 성능이 자동으로 좋아지는 것은 아닙니다. ECEC 결합 실험에서만 정지 규칙도 바뀝니다.

기존 baseline의 92.27%·51.48%는 참고 기록이며 새 결과를 대신하지 않습니다. 비용 비교를 위해 baseline도 같은 온라인 코드에서 다시 측정합니다. 모델 행렬 MAC과 controller 산술 연산을 분리하고, 캐시 생성 시간을 latency로 보고하지 않습니다. Harmful Gap은 관측 진단값이며 위험 통제 보장이 아닙니다. 자세한 정의·원논문과의 차이는 `METHODS.md`를 확인하세요.
