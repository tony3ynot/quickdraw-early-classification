# GRU (CE / Ranking), ECEC

논문 3.4절, Table 2·3·5의 GRU 행, 5.6절을 만든 코드다. 하위 폴더 셋은 서로 독립된 프로젝트이고 같은 이름의 모듈(`qd_gru`, `qd_exp`, `qd`, `tests`)을 갖고 있어서 **각 폴더 안에서 실행한다** (스크립트는 알아서 자기 폴더로 이동한다).

| 폴더 | 내용 | 핵심 파일 |
|---|---|---|
| `gru_baseline/` | 2-layer GRU (796,180개), CE 학습, Fixed 0.9 평가 | `qd_gru/model.py`, `qd_gru/train.py`, `qd_gru/evaluate.py` |
| `gru_extensions_src/` | margin ranking loss (식 3, λ = 6), ECEC (식 4), Table 5(b) latency | `qd_exp/ranking_loss.py`, `qd_exp/ecec.py`, `qd_exp/online.py` |
| `gru_stop_score_study/` | 고정한 GRU 두 개 위에서 B0~B4 + AGC | `gru_stop/export.py`, `gru_stop/study.py`, `qd/stop_scores.py` |

## 실행

환경은 레포 루트의 `scripts/setup_env.sh`로 만든 `~/venvs/qd`를 쓴다. 데이터는 `~/data/quickdraw/`, 결과는 `~/runs/` 아래에 저장된다.

```bash
bash gru_baseline/scripts/run_baseline.sh                       # CE 30 epoch → ~/runs/gru2_20cls
bash gru_extensions_src/scripts/run_ranking.sh                  # Ranking 30 epoch → ~/runs/gru2_20cls_rank_lam6
bash gru_extensions_src/scripts/run_ecec.sh                     # 고정한 CE 모델에 ECEC
bash gru_extensions_src/scripts/run_ranking_with_ecec.sh        # Ranking 모델에도 ECEC
bash gru_stop_score_study/scripts/run_study.sh --model both     # B0~B4 + AGC
```

학습을 건너뛰려면 제출 zip의 체크포인트를 복사한다: `mkdir -p ~/runs && cp -r ../checkpoints/gru/* ~/runs/`. B0~B4 설정은 이 두 체크포인트의 SHA-256을 확인한다.

## 테스트

각 폴더에서 `python -m pytest tests -q`. GPU 없이 돈다. Windows에서는 `PYTHONUTF8=1`이 필요하고, `gru_stop_score_study`의 `test_trace_order_and_observation_contract`는 memory-map으로 연 파일을 덮어쓰는 동작이 Windows에서 막혀 실패한다 (Linux에서는 통과).

## 참고

- `gru_stop_score_study/qd/`의 `stop_scores.py`, `agc.py`, `policies.py`는 레포 루트 `qd/`에서 가져온 당시 버전이다 (`source_provenance.json`에 SHA-256). 루트 쪽은 그 뒤 `--save-raw` 옵션만 추가됐다.
- 원 논문과 달라진 점, 데이터 분할 같은 세부 사항은 `gru_extensions_src/METHODS.md`, `gru_stop_score_study/METHODS.md`에 있다.
