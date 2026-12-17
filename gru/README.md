# GRU (CE / Ranking), ECEC

Code behind Section 3.4, the GRU rows of Tables 2, 3 and 5, and Section 5.6. The three subfolders are independent projects with modules of the same names (`qd_gru`, `qd_exp`, `qd`, `tests`), so **run each one from inside its own folder** (the scripts `cd` there themselves).

| Folder | What it is | Main files |
|---|---|---|
| `gru_baseline/` | 2-layer GRU (796,180 parameters), CE training, Fixed 0.9 evaluation | `qd_gru/model.py`, `qd_gru/train.py`, `qd_gru/evaluate.py` |
| `gru_extensions_src/` | Margin ranking loss (Eq. 3, λ = 6), ECEC (Eq. 4), Table 5(b) latency | `qd_exp/ranking_loss.py`, `qd_exp/ecec.py`, `qd_exp/online.py` |
| `gru_stop_score_study/` | B0-B4 + AGC on top of the two frozen GRUs | `gru_stop/export.py`, `gru_stop/study.py`, `qd/stop_scores.py` |

## Running

Uses the `~/venvs/qd` environment created by `scripts/setup_env.sh` at the repo root. Data is read from `~/data/quickdraw/` and results go under `~/runs/`.

```bash
bash gru_baseline/scripts/run_baseline.sh                       # CE, 30 epochs → ~/runs/gru2_20cls
bash gru_extensions_src/scripts/run_ranking.sh                  # Ranking, 30 epochs → ~/runs/gru2_20cls_rank_lam6
bash gru_extensions_src/scripts/run_ecec.sh                     # ECEC on the frozen CE model
bash gru_extensions_src/scripts/run_ranking_with_ecec.sh        # ECEC on the Ranking model too
bash gru_stop_score_study/scripts/run_study.sh --model both     # B0-B4 + AGC
```

To skip training, copy the checkpoints from the submission zip: `mkdir -p ~/runs && cp -r ../checkpoints/gru/* ~/runs/`. The B0-B4 configs check the SHA-256 of these two checkpoints.

## Tests

`python -m pytest tests -q` in each folder; no GPU needed. On Windows set `PYTHONUTF8=1`. In `gru_stop_score_study`, `test_trace_order_and_observation_contract` fails on Windows only, because Windows does not allow overwriting a file that is open as a memory map (it passes on Linux).

## Notes

- `stop_scores.py`, `agc.py` and `policies.py` in `gru_stop_score_study/qd/` are the versions of the root `qd/` files at the time of the GRU runs. The root versions have since gained only the `--save-raw` option.
- `gru_stop_score_study/source_provenance.json` lists their SHA-256. Comments in these files were translated to English after the runs, so the hashes were updated; the hashes recorded in `results/stop_score_study/gru_*/results.json` belong to the earlier Korean-comment versions in git history. The code is otherwise identical.
- Details such as data partitions and differences from the original papers are in `gru_extensions_src/METHODS.md` and `gru_stop_score_study/METHODS.md` (in Korean).
