# 데모용 스케치

`demo_stop.py`에 넣어 볼 test 스케치 2개. Google [Quick, Draw! 데이터셋](https://github.com/googlecreativelab/quickdraw-dataset) (CC BY 4.0)의 Sketch-RNN 파일에서 가져왔다.

| 파일 | 원본 | 점 개수 |
|---|---|---|
| `bicycle.npy` | `sketchrnn/bicycle.npz`의 `test[1]` | 87 |
| `umbrella.npy` | `sketchrnn/umbrella.npz`의 `test[2]` | 67 |

형식은 전처리 전 stroke-3 `(Δx, Δy, pen_lift)` 정수 배열 `[N, 3]`이다.
