# GRU (CE / Ranking), ECEC

논문 3.4절, Table 2의 GRU 행, Table 3의 GRU 두 행, 5.6절, Table 5의 GRU 비용을 만든 코드다. 세 폴더는 서로 독립된 프로젝트이고 같은 이름의 모듈(`qd_gru`, `qd_exp`, `qd`, `tests`)을 가지므로 **각 폴더 안에서 실행한다.**

| 논문 | 폴더 | 핵심 파일 |
|---|---|---|
| 2-layer GRU (796,180개), CE 학습, Fixed 0.9 | `gru_baseline/` | `qd_gru/model.py`, `qd_gru/train.py`, `qd_gru/evaluate.py` |
| margin ranking loss (식 3, λ = 6) | `gru_extensions_src/` | `qd_exp/ranking_loss.py`, `qd_exp/train_ranking.py` |
| ECEC (식 4), validation에서 맞춘 tuned fixed | `gru_extensions_src/` | `qd_exp/ecec.py`, `qd_exp/workflow.py` |
| Table 5(b) GRU 행 (재추론 / 상태 유지 latency) | `gru_extensions_src/` | `qd_exp/online.py` |
| B0~B4 + AGC (Table 3 GRU 행) | `gru_stop_score_study/` | `gru_stop/export.py`(시점별 logits 저장), `gru_stop/study.py`, `qd/stop_scores.py` |

`gru_stop_score_study/qd/`의 `stop_scores.py`, `agc.py`, `policies.py`는 레포 루트 `qd/`에서 가져온 당시 버전이다 (`source_provenance.json`에 SHA-256 기록). 루트의 `qd/stop_scores.py`는 그 뒤 `--save-raw` 옵션만 추가됐고 head 학습과 AGC는 같다.

테스트는 각 폴더에서 `python -m pytest tests -q`로 돌린다. GPU 없이 돌아간다. Windows에서는 `PYTHONUTF8=1`이 필요하고, `gru_stop_score_study`의 `test_trace_order_and_observation_contract` 하나는 memory-map으로 연 파일을 덮어쓰는 동작이 Windows에서 막혀 실패한다 (Linux에서는 통과).

---

## 작성자 안내 (GRU 코드 인계)

QuickDraw 20-class Early Sketch Classification에서 사용한 GRU 코드 패키지를 모은 소스 배포본입니다. 2-layer GRU Baseline, Ranking Loss, ECEC, Ranking+ECEC, B0~B4 정지 점수 학습과 AGC 비교를 포함합니다.

### 폴더 구성과 실행 위치

레포의 `gru/` 아래에 다음 세 프로젝트가 있습니다.

| 폴더 | 내용 | 해당 폴더에서 실행할 주요 명령 |
| --- | --- | --- |
| `gru_baseline/` | GRU Baseline 학습 및 평가 | `bash scripts/run_baseline.sh configs/gru_20cls.yaml` |
| `gru_extensions_src/` | 기존 Baseline에 ECEC 적용 | `bash scripts/run_ecec.sh` |
| `gru_extensions_src/` | Ranking Loss 학습 및 Baseline 비교 | `bash scripts/run_ranking.sh` |
| `gru_extensions_src/` | Ranking+ECEC 결합 비교 | `bash scripts/run_ranking_with_ecec.sh` |
| `gru_stop_score_study/` | Baseline·Ranking에서 B0~B4 학습 및 AGC 비교 | `bash scripts/run_study.sh --model both` |

각 프로젝트의 Python 모듈, YAML 설정, 실행 스크립트, 의존성 목록, 테스트와 실험 방법 문서를 포함했습니다. `SOURCE_SHA256.json`에는 전달 파일의 SHA-256을 기록했습니다.

### 하나의 팀 레포로 합칠 때

세 폴더를 독립 서브프로젝트로 유지하고 각 폴더 안에서 실행합니다. 프로젝트마다 `qd_gru`, `qd_exp`, `tests`처럼 같은 이름의 모듈이 있으므로 이 파일들을 한 디렉터리에 겹쳐 복사하거나 세 프로젝트를 동시에 `PYTHONPATH`에 올리면 import가 충돌할 수 있습니다. Bash 스크립트는 자신의 프로젝트 폴더로 이동한 뒤 실행합니다.

확장 프로젝트의 `README_ECEC.md`와 `README_Ranking.md`는 처음 개별 ZIP으로 전달할 때의 폴더명(`~/gru_ecec`, `~/gru_ranking`)을 사용합니다. 이 통합본에서는 두 경우 모두 `gru/gru_extensions_src/`로 이동해 해당 명령을 실행하면 됩니다. 상위 안내서가 현재 ZIP의 폴더 배치를 설명하고, 하위 안내서는 당시 실행 절차와 방법을 보존합니다.

### 환경과 기본 경로

Linux/Bash와 GPU 학습 환경을 기준으로 구성했습니다. Baseline·확장 스크립트는 `~/venvs/qd` 가상환경을 활성화합니다. B0~B4 스크립트는 기본값 `~/venvs/qd/bin/python`을 사용하며 `QD_PYTHON`으로 변경할 수 있습니다. 팀 환경이 다르면 실행 스크립트의 환경 경로와 각 YAML의 데이터·출력 경로를 맞춥니다.

| 항목 | 기본값 |
| --- | --- |
| Python 패키지 | 프로젝트별 `requirements.txt` 참조 |
| 공통 의존성 | PyTorch, NumPy, PyYAML |
| B0~B4 추가 의존성 | SciPy |
| 선택적 그림 생성 | Matplotlib |
| 공식 QuickDraw 원본 | `~/data/quickdraw/sketchrnn` |
| 데이터 캐시 | `~/data/quickdraw/cache` |
| Baseline 체크포인트 | `~/runs/gru2_20cls/best.pt` |
| Ranking 체크포인트 | `~/runs/gru2_20cls_rank_lam6/best.pt` |
| Baseline 실행 결과 | `~/runs/gru2_20cls` |
| B0~B4 실행 결과 | `~/runs/gru_stop_score_study` |

`~`는 실행 계정의 홈 디렉터리로 확장됩니다. Baseline과 확장 실험은 `configs/`의 설정을 사용합니다. B0~B4는 `configs/gru_backbone.yaml`, `configs/stop_score_gru_baseline.yaml`, `configs/stop_score_gru_ranking.yaml`을 사용합니다.

B0~B4 설정에는 원실험의 Baseline·Ranking 체크포인트 SHA-256이 들어 있습니다. 동일 결과의 재현에는 해당 가중치가 필요합니다. 새로 학습한 가중치를 사용하는 경우 별도 실행 설정·출력 경로와 그 체크포인트의 올바른 SHA-256을 기록해야 합니다. `gru_stop_score_study/source_provenance.json`과 `data_splits/validation_partitions.npz`는 공유 코드·분할 검증에 사용하므로 함께 보존합니다.

### 공통 실험 규약

- 클래스 순서: cat, dog, rabbit, elephant, fish, car, bus, bicycle, airplane, train, chair, table, clock, cup, umbrella, tree, flower, mushroom, cloud, mountain.
- 공식 npz 분할: 클래스당 train 70,000 / valid 2,500 / test 2,500개. 전체 1,400,000 / 50,000 / 50,000개.
- 입력: `(Δx, Δy, pen_lift)` 시퀀스. 모델은 입력 projection, 단방향 2-layer GRU(hidden 256), LayerNorm, 20-class 분류 head로 구성하며 파라미터는 796,180개.
- Baseline·Ranking 학습은 30 epoch. Ranking의 기본 λ는 6이며, B0~B4의 작은 정지 head 학습은 3 epoch 상당이다.
- 관찰 시점: 전체 점 수 기준 10%, 20%, …, 100%.
- Baseline의 고정 정지 정책: 최대 softmax 확률 0.90 이상인 첫 시점, 미도달 시 100%에서 확정.
- ECEC의 fit/tune/audit 분할과 B0~B4의 head 선택/screening/calibration 분할은 서로 다른 실험 규약이다. 각 프로젝트의 `METHODS.md`를 따른다.

### B0부터 B4까지의 정의

| 조건 | 학습 목표 | 입력 | 저장하는 정지 점수 |
| --- | --- | --- | --- |
| B0 | 추가 head 없음 | 현재 분류 출력 | Max Softmax |
| B1 | Correctness | 현재 특징 52차원 | q_C |
| B2 | Correctness | 현재·과거 이력 63차원 | q_C |
| B3 | Harmful Risk | 현재 특징 52차원 | 1−q_H |
| B4 | Harmful Risk | 현재·과거 이력 63차원 | 1−q_H |

Correctness는 현재 예측의 정답 여부, Harmful Risk는 완성 예측은 정답이지만 현재 예측은 오답인 사건입니다. B3·B4의 저장 score는 q_H 자체가 아닌 1−q_H이며 calibration 분석 시 이 방향을 유지해야 합니다.

각 고정 GRU에서 B1~B4를 head seed 0·1·2로 학습합니다. B0는 단일 기준 정책입니다. AGC는 α=0.03, δ=0.01, grid=0.001이며 같은 공유 validation 분할을 사용합니다. 기존 backbone의 validation 사용과 test 재분석에 따른 해석 범위는 `gru_stop_score_study/METHODS.md`에 설명되어 있습니다.

### 계획 확인과 실행 예시

먼저 기존 환경과 데이터·체크포인트 경로를 준비합니다. 아래 명령은 `gru/` 폴더를 기준으로 각각 실행합니다.

```bash
# ECEC 실행 계획만 확인
bash gru_extensions_src/scripts/run_ecec.sh --plan

# Ranking 실행 계획만 확인
bash gru_extensions_src/scripts/run_ranking.sh --plan

# B0~B4 두 모델의 실행 계획만 확인
bash gru_stop_score_study/scripts/run_study.sh --model both --plan
```

정식 실행 예시입니다. 사용할 실험을 선택해 순서대로 실행합니다.

```bash
# Baseline 30 epoch 학습 후 평가
bash gru_baseline/scripts/run_baseline.sh configs/gru_20cls.yaml

# 고정 Baseline에 ECEC 적용
bash gru_extensions_src/scripts/run_ecec.sh

# Ranking Loss 학습 후 Baseline 비교
bash gru_extensions_src/scripts/run_ranking.sh

# 완료한 Ranking 가중치를 재사용해 ECEC 결합 비교
bash gru_extensions_src/scripts/run_ranking_with_ecec.sh

# 고정 Baseline·Ranking 위에 B0~B4 head 학습 및 평가
bash gru_stop_score_study/scripts/run_study.sh --model both
```

GPU 진단, 중단·재개, λ sweep, 별도 온라인 비용 측정, 결과 압축 등은 각 프로젝트 안내서에 있습니다. 각 폴더의 `tests/`는 해당 프로젝트 폴더에서 실행합니다.

### 코드와 결과 파일의 구분

이 ZIP에는 코드, 설정, 문서, 테스트와 재현용 공유 분할을 넣었습니다. 원본 QuickDraw 데이터, 학습된 가중치, 대용량 예측 캐시와 실행 결과는 별도 전달 자료입니다.

Calibration 원시 출력 요청에는 코드 ZIP과 함께 다음 VM 산출물이 필요합니다.

- `~/runs/gru_stop_score_study/predictions/{baseline,ranking}/{valid,test}/`: classifier logits와 정답·관찰 시점 메타데이터.
- `~/runs/gru_stop_score_study/{gru_baseline,gru_ranking}/policies/`: stopping score의 validation 출력과 AGC 보정 기록.
- 같은 결과 폴더의 `records/`: test stopping score와 정지 기록.

코드만 전달할 때는 이 ZIP을 사용하고, calibration 자료는 앞서 안내한 `gru_calibration_raw.tar.gz`로 별도 전달할 수 있습니다.

### 출처

데이터·공통 규약과 B0~B4 공유 비교 구현의 기준 저장소:
https://github.com/tony3ynot/quickdraw-early-classification

GRU Baseline과 확장 알고리즘의 세부 설명 및 원논문과의 차이는 각 프로젝트의 README와 `METHODS.md`를 확인합니다. 공유 AGC·정지 점수 소스의 출처 정보는 `gru_stop_score_study/source_provenance.json`에 보존했습니다.
