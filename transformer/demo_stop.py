"""Classify one sketch at 10 observation points and show where Fixed 0.9 and AGC each stop.

  python demo_stop.py samples/bicycle.npy
  python demo_stop.py samples/*.npy --checkpoint models/kd_best.pt

The AGC thresholds are those of the B0 policy used in Table 2 of the paper (Max Softmax, alpha 0.03), read from ../results/transformer/policies/.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from load_transformer import ROOT, load_transformer, predict_prefixes

POLICIES = ROOT.parent / "results" / "transformer" / "policies"


def first_stop(confidence, thresholds):
    """First step whose confidence is at or above threshold. Steps whose threshold is None are skipped; if there is none, the last step."""
    for k, (c, t) in enumerate(zip(confidence, thresholds)):
        if (t is not None and c >= t) or k == len(confidence) - 1:
            return k


def main():
    """For each sketch, print a table of the predictions, confidence and AGC threshold at the 10 steps, and where the two policies stop."""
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
