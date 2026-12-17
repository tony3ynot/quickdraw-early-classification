# 패키지 검증 기록

## 원본과 일치하는 부분

사용자 제공 최신 `quickdraw-early-classification-main(1).zip`을 읽고 `qd/stop_scores.py`, `qd/agc.py`, `qd/policies.py`와 공유 validation 분할을 그대로 포함했습니다. `source_provenance.json`에는 원본 ZIP과 파일별 SHA-256이 기록되어 있습니다. 실행 시 공유 코드와 분할이 변경되지 않았는지 확인합니다.

GRU 연결 코드는 기존에 학습·평가한 `qd_gru` 모델·데이터 구현을 사용합니다. 새로 추가한 부분은 고정 GRU 예측의 NPY 저장·재개, 입력 식별 검사, head·정책의 중간 저장, 상세 보고서, 선택 온라인 측정과 결과 압축입니다.

## 제작 환경에서 확인한 내용

```bash
python -m unittest discover -s tests -v
python -m gru_stop.workflow --model both --plan
python -m gru_stop.workflow --model both --smoke --plan
python -m compileall -q gru_stop qd qd_gru qd_exp tests
bash -n scripts/*.sh
```

단위 검사 **20개 중 17개 통과, PyTorch가 필요한 3개 건너뜀**입니다. Python 문법·셸 문법과 정식·진단 실행 계획도 확인했습니다.

통과한 검사는 공유 코드와 분할의 식별 정보, 공식 클래스·표본 수, 원래 행 번호와 역할 매핑, 캐시 변경 감지, AGC 경계와 역순 검정, Harmful Gap 정의, 중복 prefix의 비용 계산, 결과 압축의 보존·제외 범위를 다룹니다.

건너뛴 검사는 특징 52/63차원과 인과성, 온라인의 미래 0 버퍼와 전체 이력 특징 일치, 실제 PyTorch CPU head 학습·정책 동결·재사용 통합 검사입니다. 제작 환경에 PyTorch 및 GPU가 없어 이 검사를 실제로 수행하지 못했습니다. 체크포인트를 사용한 GRU 추론·새 head 학습·L4 온라인 latency는 아직 실행한 결과가 없습니다.

## GPU VM에서 먼저 확인할 내용

```bash
bash scripts/check_env.sh
bash scripts/smoke.sh --model baseline
```

Smoke는 원본 특징의 미래 정보 차단 검사 후, 기존 Baseline으로 train 256 / valid 600 / test 64개를 추출합니다. 작은 head 네 개의 학습, 같은 AGC와 보고서 생성을 연결합니다. 예측 추출 시 전체 행에서 고르게 고른 스케치 8개의 10개 시점에 대해 batch gather·prefix 재추론·hidden state 재사용 확률이 1e-6 이내이고 예측 클래스가 일치하는지도 검사합니다.

Smoke는 축소된 head·표본을 사용하므로 정식 위험 인증이나 성능을 대신하지 않습니다. 작은 calibration 표본 때문에 일부 또는 모든 시점이 정지 금지가 되어도 곧바로 구현 오류를 뜻하지 않습니다. 공식 B0~B4 성능은 정식 실행으로 확인해야 합니다.

온라인 비용은 학습을 마친 뒤 별도로 측정합니다. `offline_decision_agreement`가 1보다 작으면 실제 온라인 정책과 저장 예측의 정지 결정이 달랐다는 뜻이므로 차이 개수를 함께 보고합니다. 이 상태에서 두 실행 모드와 offline 결과가 완전히 같다고 주장하지 않습니다.
