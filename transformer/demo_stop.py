"""스케치 하나를 10개 관찰 시점에서 분류하고, Fixed 0.9와 AGC가 각각 어디서 멈추는지 보여준다.

  python demo_stop.py samples/bicycle.npy
  python demo_stop.py samples/*.npy --checkpoint models/kd_best.pt

AGC threshold는 논문 Table 2에 쓴 B0 정책(Max Softmax, alpha 0.03)을 ../results/transformer/policies/에서 읽는다.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from load_transformer import ROOT, load_transformer, predict_prefixes

POLICIES = ROOT.parent / "results" / "transformer" / "policies"


def first_stop(confidence, thresholds):
    """confidence가 threshold 이상인 첫 시점. threshold가 None인 시점은 건너뛰고, 끝까지 없으면 마지막 시점."""
    for k, (c, t) in enumerate(zip(confidence, thresholds)):
        if (t is not None and c >= t) or k == len(confidence) - 1:
            return k


def main():
    """스케치마다 10개 시점의 예측, confidence, AGC threshold와 두 정책의 정지 시점을 표로 출력한다."""
    parser = argparse.ArgumentParser()
    parser.add_argument("sketches", nargs="+", type=Path, help="raw stroke-3 .npy [N,3]")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models/baseline_best.pt")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    model, meta = load_transformer(args.checkpoint, args.device)
    policy = json.loads((POLICIES / f"{meta['arm']}_agc.json").read_text(encoding="utf-8"))
    agc = policy["thresholds"]
    fixed = [0.9] * len(agc)
    print(f"model: {meta['arm']} (epoch {meta['epoch']}), AGC alpha={policy['alpha']}, delta={policy['delta']}")

    for path in args.sketches:
        r = predict_prefixes(model, meta, np.load(path, allow_pickle=False))
        conf = [float(c) for c in r["confidence"]]
        stops = {"Fixed 0.9": first_stop(conf, fixed), "AGC": first_stop(conf, agc)}
        print(f"\n{path.name}: {int(r['observations'][-1])} points")
        print(f"{'observed':>8} {'points':>6}  {'prediction':<10} {'conf':>5}  {'AGC thr':>7}  stop")
        for k, (f, n, name, c) in enumerate(zip(r["fractions"], r["observations"], r["class_names"], conf)):
            thr = "-" if agc[k] is None else f"{agc[k]:.3f}"
            mark = ", ".join(rule for rule, s in stops.items() if s == k)
            print(f"{float(f):>8.0%} {int(n):>6}  {name:<10} {c:>5.2f}  {thr:>7}  {mark}")


if __name__ == "__main__":
    main()
