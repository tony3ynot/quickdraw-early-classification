"""Reproduce the added analyses in Sections 5–6 from saved predictions and policies."""
import argparse
import json
import tarfile
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import binom


GRU = {"GRU CE": "baseline", "GRU Ranking": "ranking"}
OTHERS = {"Transformer CE": "transformer_baseline", "Transformer KD": "transformer_kd",
          "Mamba CE": "mamba_baseline", "Mamba ELECTS": "mamba_elects",
          "Mamba fixed-weight": "mamba_fixedweight"}
HEAD_MACS = {"B0": 0, "B1": 23168, "B2": 24576, "B3": 23168, "B4": 24576}
PAIRS = [("B2", "B1"), ("B4", "B3"), ("B3", "B1"), ("B4", "B2"), ("B2", "B0")]
CHECKS = {"B0": [40], "B1_seed0": [30, 40], "B3_seed0": [30, 40]}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def inputs(path):
    """Read an unpacked directory or extract only the required regular files."""
    if path.is_dir():
        yield path
        return
    wanted = {f"gru_ranking/policies/{key}.json" for key in CHECKS}
    for name in GRU.values():
        wanted.add(f"gru_{name}/results.json")
        for field in ("logits", "indices", "labels", "n_obs"):
            wanted.add(f"predictions/{name}/test/{field}.npy")
        for b in HEAD_MACS:
            for key in ([b] if b == "B0" else [f"{b}_seed{i}" for i in range(3)]):
                wanted.add(f"gru_{name}/records/{key}.npz")
    with TemporaryDirectory() as tmp:
        with tarfile.open(path, "r|gz") as tar:
            for item in tar:
                if item.isfile() and item.name in wanted:
                    dest = Path(tmp) / item.name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(tar.extractfile(item).read())
                    wanted.remove(item.name)
        if wanted:
            raise FileNotFoundError(f"Missing in {path}: {sorted(wanted)}")
        yield Path(tmp)


def policies(folder, model):
    """Return the policies in results.json one row each, in the order B0, B1~B4 × seed.

    Each row holds the first step at which stopping is allowed (onset, %) and the test metrics SA, MO, HG, Rmax (maximum accumulated Harmful Gap), in %.
    """
    data = read(folder / "results.json")
    if data["n"]["test"] != 50000:
        raise ValueError(f"Unexpected test size for {model}")
    for b in HEAD_MACS:
        entry = data["conditions"][b]
        runs = [entry] if b == "B0" else sorted(entry["runs"], key=lambda r: r["seed"])
        if [v.get("seed", -1) for v in runs] != ([-1] if b == "B0" else [0, 1, 2]):
            raise ValueError(f"Unexpected seeds for {model} {b}")
        for v in runs:
            t = v["test"]
            th = np.array([np.inf if x is None else x for x in v["thresholds"]])
            onset = 10 * (1 + np.flatnonzero(np.isfinite(th))[0])
            row = dict(model=model, condition=b, seed=v.get("seed", -1), onset=onset,
                       SA=100*t["stopping_accuracy"], MO=100*t["mean_earliness"],
                       HG=100*t["harmful_gap"], Rmax=100*t["max_accumulated_harmful_gap"])
            yield row, th, v


def score_groups(scores, harmful):
    """Tie groups, lowest stop score first (most likely harmful)."""
    s = scores.ravel()
    order = s.argsort()
    start = np.r_[0, 1 + np.flatnonzero(np.diff(s[order]))]
    return np.diff(np.r_[start, len(s)]), np.add.reduceat(harmful.ravel()[order].astype(int), start)


def discrimination(scores, harmful):
    """How low the stop score rates harmful cases at the 9 steps other than 100%: (AUROC, AP), in %."""
    n, h = score_groups(scores[:, :9], harmful[:, :9])
    positives = h.cumsum()
    auc = ((positives - h/2) * (n-h)).sum() / (positives[-1] * (n.sum()-positives[-1]))
    ap = (positives / n.cumsum() * h).sum() / positives[-1]
    return 100*auc, 100*ap


def high_scores(scores, harmful):
    """Keep ties intact at the top fifth and find the largest prefix at risk <= 3%."""
    n, h = score_groups(scores, harmful)
    count = n[::-1].cumsum()
    risk = h[::-1].cumsum() / count
    i = count.searchsorted(len(scores)//5, side="right") - 1
    top = risk[i] if i >= 0 else np.nan
    return 100*np.array([top, count[risk <= .03].max(initial=0) / len(scores)])


def compare(a, b, right, harmful):
    """Compare the stopping points of policies a and b on the same test sketches (Table 4).

    a, b = (scores [N, K], stopping index [N], per-step thresholds [K]). d is, per sketch, how much later a stops than b in observed fraction (%p).
    one_pct / one_pp: fraction of sketches where only one policy had a threshold at the earlier stopping point, and their share (due to the onset difference),
    both_pp: share from sketches where both policies could stop, net_pp = one_pp + both_pp,
    common_start_pp: the difference when both are re-stopped from the first step at which both policies can stop.
    """
    sa, ta, ha = a
    sb, tb, hb = b
    i = np.arange(len(ta))
    d = 10*(ta-tb)
    early, late = d < 0, d > 0
    # At the earlier decision, a missing threshold makes that policy ineligible.
    first = np.minimum(ta, tb)
    one = ~np.isfinite(ha[first]) | ~np.isfinite(hb[first])
    acc = right[i, ta].astype(int) - right[i, tb]
    start = max(np.isfinite(ha).argmax(), np.isfinite(hb).argmax())
    ra = (sa[:, start:] >= ha[start:]).argmax(1)
    rb = (sb[:, start:] >= hb[start:]).argmax(1)
    return dict(one_pct=100*one.mean(), one_pp=d[one].sum()/len(i),
                both_pp=d[~one].sum()/len(i), net_pp=d.mean(), common_start_pp=10*(ra-rb).mean(),
                earlier_pct=100*early.mean(), later_pct=100*late.mean(),
                one_step_pct=100*(d[early] == -10).mean(),
                earlier_harm_a_pct=100*harmful[i[early], ta[early]].mean(),
                earlier_harm_b_pct=100*harmful[i[early], tb[early]].mean(),
                earlier_SA_pp=100*acc[early].sum()/len(i), later_SA_pp=100*acc[late].sum()/len(i))


def analyze_gru(root, model, name, runs, pairs, tails):
    """Recompute the metrics from one GRU's saved test records and check that they match the saved values.

    Appends per-policy AUROC/AP and FLOPs (classifier + head) to runs, B0~B4 pairwise comparisons to pairs,
    and the risk in the top score ranges to tails, and returns the model's own per-step statistics.
    """
    folder = root / f"gru_{name}"
    pred = root / "predictions" / name / "test"
    logits, ids, labels, points = [np.load(pred / f"{k}.npy") for k in ("logits", "indices", "labels", "n_obs")]
    guess = logits.argmax(2)
    right = guess == labels[:, None]
    harmful = ~right & right[:, [-1]]
    added = np.diff(points, axis=1) > 0
    i = np.arange(len(ids))
    saved = {}
    for row, th, run in policies(folder, model):
        b, seed = row["condition"], row["seed"]
        key = b if seed == -1 else f"{b}_seed{seed}"
        with np.load(folder / "records" / f"{key}.npz") as rec:
            for field, expected in (("indices", ids), ("labels", labels), ("n_obs", points)):
                np.testing.assert_array_equal(rec[field], expected)
            s, t = rec["scores"], rec["stop_index"]
        hits = s >= th
        np.testing.assert_equal(hits[:, -1].all(), True)
        np.testing.assert_array_equal(hits.argmax(1), t)
        harm = harmful[i, t]
        counts = np.bincount(t).cumsum()
        errors = np.bincount(t, weights=harm, minlength=len(counts)).cumsum()
        risk = (errors[counts > 0]/counts[counts > 0]).max()
        np.testing.assert_allclose([row[k] for k in ("SA", "MO", "HG", "Rmax")],
                                   [100*right[i, t].mean(), 10*(1+t.mean()), 100*harm.mean(), 100*risk])
        saved[b, seed] = s, t, th
        row["AUROC"], row["AP"] = discrimination(s, harmful)
        # Repeated prefixes reuse the readout. The head still sees a new time code.
        readouts = 1 + (added & (np.arange(9) < t[:, None])).sum(1)
        classifier = points[i, t]*(3*256 + 12*256**2) + readouts*256*20
        head = (t+1)*HEAD_MACS[b]
        np.testing.assert_allclose((classifier+head).mean(), run["cost_estimate"]["stream_chunk"]["cumulative_flops_mean"])
        row.update(classifier_M=classifier.mean()/1e6, head_M=head.mean()/1e6, total_M=(classifier+head).mean()/1e6)
        runs.append(row)

    for x, y in PAIRS:
        for seed in range(3):
            a, b = saved[x, seed], saved[y, -1 if y == "B0" else seed]
            key = dict(model=model, comparison=f"{x}-{y}", seed=seed)
            pairs.append({**key, **compare(a, b, right, harmful)})
            if (x, y) in (("B2", "B1"), ("B4", "B3")):
                for k in range(1, 5):
                    active = (a[1] >= k) & (b[1] >= k)
                    va, vb = [high_scores(p[0][active, k], harmful[active, k]) for p in (a, b)]
                    tails.append(dict(**key, checkpoint=10*(k+1), n=active.sum(), risk_a=va[0], risk_b=vb[0],
                                      coverage_a=va[1], coverage_b=vb[1], risk_top20=va[0]-vb[0],
                                      coverage_risk3=va[1]-vb[1]))
    return dict(model=model, A_full=100*right[:, -1].mean(), switch_pct=100*(np.diff(guess, axis=1)[added] != 0).mean(),
                accuracy20=100*right[:, 1].mean(), confidence20=100*softmax(logits[:, 1].astype(float), axis=1).max(1).mean())


def calibration(root):
    """Recompute binomial error limits from the stored validation audit."""
    for key, candidates in CHECKS.items():
        policy = read(root / "gru_ranking" / "policies" / f"{key}.json")
        alpha, delta = policy["alpha"], policy["delta"]
        for trial in policy["testing_audit"]:
            candidate = 10*(1+trial["reveal_index"])
            if candidate not in candidates:
                continue
            for c in trial["checks"]:
                n, h = c["n"], c["failures"]
                q = int(binom.ppf(delta, n, alpha))
                limit = q - int(binom.cdf(q, n, alpha) > delta)
                yield dict(condition=key[:2], seed=-1 if key == "B0" else 0, candidate=candidate,
                           through=10*(1+c["through_index"]), n=n, harmful=h, limit=limit,
                           slack=limit-h, p_value=c["p_value"])


def main(args):
    """Collect the results of all models, write them as CSV files to the --out folder, and print a summary.

    summary.csv = Table 3 (seed mean ± std), paired_means.csv = Table 4.
    """
    runs, pairs, tails, full = [], [], [], {}
    if args.results:
        for model, folder in OTHERS.items():
            runs.extend(r for r, _, _ in policies(args.results / "stop_score_study" / folder, model))
        for model, suffix in (("Mamba CE", ""), ("Mamba ELECTS", "_elects"), ("Mamba fixed-weight", "_fixedstop")):
            file = args.results / f"mamba2_20cls{suffix}" / "stop_report.json"
            if file.exists():
                full[model] = 100*read(file)["accuracy_by_fraction"][-1]
        if args.transformer:
            curves = pd.read_csv(args.transformer)
            final = curves[curves.observation == 1].set_index("model")
            for model, key in (("Transformer CE", "baseline"), ("Transformer KD", "kd")):
                full[model] = 100*final.loc[key, "accuracy"]
    with inputs(args.raw) as root:
        trajectory = pd.DataFrame([analyze_gru(root, m, v, runs, pairs, tails) for m, v in GRU.items()])
        audit = pd.DataFrame(calibration(root))
    full.update(trajectory.set_index("model").A_full)
    runs, pairs, tails = map(pd.DataFrame, (runs, pairs, tails))
    groups = runs.groupby(["model", "condition"], sort=False)
    metrics = ["SA", "MO", "HG"]
    summary = groups[metrics + ["AUROC", "AP", "classifier_M", "head_M", "total_M"]].mean()
    summary = summary.join(groups[metrics].std().add_suffix("_sd"))
    summary["first_pct_by_seed"] = groups.onset.agg(lambda v: "/".join(map(str, v)))
    summary = summary.reset_index()
    summary["A_full"] = summary.model.map(full)
    summary["Recovery"] = summary.SA + summary.HG - summary.A_full
    for metric in metrics:
        summary[metric+"_minus_B0_pp"] = summary[metric] - summary.groupby("model")[metric].transform("first")
    summary["Recovery_minus_B0_pp"] = summary.SA_minus_B0_pp + summary.HG_minus_B0_pp
    paired = pairs.drop(columns="seed").groupby(["model", "comparison"], sort=False, as_index=False).mean()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, frame in (("runs", runs), ("summary", summary), ("trajectory", trajectory), ("pairs", pairs),
                        ("paired_means", paired), ("high_scores", tails), ("calibration", audit)):
        frame.to_csv(args.out / f"{name}.csv", index=False, float_format="%.10g")
    learned = summary[summary.condition != "B0"]
    earlier = learned[learned.MO_minus_B0_pp < 0]
    print(f"{len(runs)} policies, max risk {runs.Rmax.max():.2f}%")
    print(f"Earlier than B0: {len(earlier)}/{len(learned)}, also more accurate: {(earlier.SA_minus_B0_pp > 0).sum()}")
    cols = ["model", "comparison", "one_pct", "one_pp", "both_pp", "net_pp", "common_start_pp"]
    print(paired[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path, help="gru_calibration_raw.tar.gz or its extracted root")
    cli.add_argument("--results", type=Path, help="Team results directory containing stop_score_study")
    cli.add_argument("--transformer", type=Path, help="Optional confidence_by_observation.csv for full accuracy")
    cli.add_argument("--out", type=Path, help="Output directory (default: out_gru or out_all)")
    args = cli.parse_args()
    if args.transformer and not args.results:
        cli.error("--transformer requires --results")
    if args.out is None:
        args.out = Path("out_all" if args.results else "out_gru")
    main(args)
