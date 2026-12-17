# Transformer (CE / KD)

논문 3.2절(Transformer distillation and confidence), Table 2의 Transformer 행, Table 5의 Transformer 비용을 만든 코드다. 레포 루트의 `qd/`와 학습·평가 코드가 달라서 이 폴더 안에 별도의 `qd` 패키지로 둔다. **모든 명령은 이 폴더(`transformer/`)에서 실행한다.**

## 구성

| 경로 | 내용 |
|---|---|
| `qd/models/transformer.py` | 4-layer causal Transformer (d = 128, head 4, FFN 512, pre-LN, GELU, dropout 0.1, 796,436개). KV cache 추론 포함 |
| `qd/study.py` | 2×2 통제 실험 전체: CE 학습 → teacher logits 캐시 → KD 학습 → AGC 보정 → test 평가 → 보고서 |
| `qd/study_train.py` | CE와 KD 학습. KD loss는 식 (1): `CE + 0.5·T²·KL(teacher_full ‖ student_prefix)`, T = 2 |
| `qd/study_evaluate.py` | 관찰 시점별 예측 수집, Fixed 0.9와 AGC 정책 평가, 재추론·KV cache 비용 측정 |
| `qd/agc.py` | Conditional AGC (Ringel et al., Algorithm 1–2). 레포 루트 `qd/agc.py`가 이 구현을 그대로 가져다 쓴다 |
| `configs/agc_kd_20cls.yaml` | 실험 설정 |
| `models/baseline_best.pt`, `models/kd_best.pt` | 학습된 가중치 (CE epoch 30, KD epoch 27). GitHub에는 없고 제출 zip에만 있다 |
| `load_transformer.py` | 가중치를 불러와 스케치 하나를 10개 관찰 시점에서 분류 |
| `demo_stop.py`, `samples/` | 실제 test 스케치 2개로 시점별 예측과 Fixed 0.9 / AGC 정지 시점 보기 |
| `export_train_logits.py` | 정지 점수 head 학습용 train 1,400,000개의 시점별 logits 저장 |
| `scripts/verify_agc_reference.py` | 우리 AGC 구현을 원 논문 공개 구현과 대조 |
| `tests/` | causal 여부, KV cache 일치, KD loss, AGC 단위 테스트 |
| `AGC_KD_PROTOCOL.md` | 실험 조건(T0~T3), 데이터 분할, 학습 설정의 상세 기록 |

## 실행

```bash
# 1. 환경 (L4 GPU, Python 3.10, PyTorch 2.8.0+cu128)
bash scripts/bootstrap_agc_kd.sh

# 2. 테스트
python -m pytest tests -q

# 3. 실험 전체 (학습 2회 + 평가, L4 1장에서 수 시간). tmux 없이 백그라운드로 돈다
bash scripts/launch_agc_kd.sh
python scripts/study_status.py                     # 진행 상황
```

결과는 `~/runs/transformer4_agc_kd_v1/`에 저장된다. 논문에 쓴 결과는 레포 루트의 `results/transformer/`에 있다 (`stopping_results.csv`가 Table 2·5의 T0~T3).

학습 없이 저장된 가중치만 확인하려면 (CPU 가능):

```bash
python load_transformer.py --smoke-test
python load_transformer.py --checkpoint models/kd_best.pt --smoke-test
python load_transformer.py --input sketch.npy      # stroke-3 [N,3] 스케치 하나의 시점별 예측
python demo_stop.py samples/bicycle.npy samples/umbrella.npy   # 시점별 예측 + Fixed 0.9 / AGC 정지 시점
python demo_stop.py samples/bicycle.npy --checkpoint models/kd_best.pt
```

## 전처리 (레포 전체 공통)

- 입력은 Sketch-RNN npz의 stroke-3 `(Δx, Δy, pen_lift)`. Δx, Δy만 train 표준편차 50.841847462497554로 나눈다.
- 클래스 순서는 `configs/agc_kd_20cls.yaml`의 `classes` 그대로 쓴다 (알파벳 순으로 바꾸지 않는다). 체크포인트에도 같은 순서가 저장돼 있다.
- 관찰 시점 f에서 보는 점 개수는 `max(1, ceil(N·f − 1e-9))`.
