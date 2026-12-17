"""Frozen GRU -> the shared stop-score runner's exact npy_dir input interface."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from qd_exp.cache import file_sha256, save_json_atomic
from gru_stop.contracts import (CLASSES, COUNTS, FRACTIONS, digest_json, load_backbone_config,
                                load_config, partitions, path, prefix_counts, selected_indices,
                                smoke_config, verify_upstream)


def _source(cfg):
    b = load_backbone_config(cfg)
    import hashlib
    data = b["data"]
    tag = hashlib.sha1(",".join(data["classes"]).encode()).hexdigest()[:8]
    cache = path(data["cache_dir"]) / f"20cls_len{data['max_len']}_{tag}"
    return b, cache


def plan(cfg):
    b, cache = _source(cfg)
    parts = partitions(cfg["partitions"])
    smoke = bool(cfg.get("smoke_only", False))
    return {"name": cfg["name"], "checkpoint": cfg["adapter"]["checkpoint"],
            "checkpoint_exists": path(cfg["adapter"]["checkpoint"]).is_file(),
            "data_cache": str(cache), "data_cache_exists": (cache / "meta.json").is_file(),
            "backbone_retraining": False, "smoke_only": smoke,
            "extraction": {s: {"count": len(selected_indices(s, smoke, parts)),
                               "batch_size": int(cfg["adapter"]["extraction_batch_sizes"][s]),
                               "output": cfg["traces"][s]["path"]} for s in COUNTS},
            "head_seeds": cfg["heads"]["seeds"], "head_epochs_equivalent": cfg["heads"]["epochs"],
            "shared_validation_roles": {k: len(v) for k, v in parts.items()},
            "agc": cfg["agc"], "features": {"current": 52, "history": 63}}


def _atomic_npy(filename, array):
    filename = Path(filename)
    tmp = filename.with_name(filename.name + ".tmp")
    with tmp.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    tmp.replace(filename)


def equivalence(model, raw, lengths, indices, scale, gathered, device):
    """Eight spaced samples: batch gather, exact prefixes, and cached hidden state."""
    import torch
    sample_rows = np.unique(np.linspace(0, len(indices)-1, min(8, len(indices)), dtype=np.int64))
    source_rows = indices[sample_rows]
    lens = np.asarray(lengths[source_rows], dtype=np.int64)
    x = torch.from_numpy(np.array(raw[source_rows, :int(lens.max())], copy=True)).to(device).float()
    x[..., :2] /= scale
    wanted = prefix_counts(lens)
    result = {"n_sketches": len(sample_rows), "rows": sample_rows.tolist(), "probability_atol": 1e-6}
    with torch.inference_mode():
        z = model(x)
        rows = torch.arange(len(lens), device=device)[:, None]
        batched = z[rows, torch.as_tensor(wanted-1, device=device)].softmax(-1).cpu().numpy()
        cached = torch.from_numpy(np.array(gathered[sample_rows], copy=True)).softmax(-1).numpy()
        serial, streamed = np.empty_like(cached), np.empty_like(cached)
        for row in range(len(lens)):
            hidden = model.initial_hidden(device=device)
            old, last = 0, None
            for t, n in enumerate(wanted[row]):
                serial[row,t] = model(x[row:row+1,:int(n)], last_only=True).softmax(-1)[0].cpu().numpy()
                if n > old:
                    q, hidden = model(x[row:row+1,old:int(n)], last_only=True, hidden=hidden, return_hidden=True)
                    last = q.softmax(-1)[0].cpu().numpy()
                    old = int(n)
                streamed[row,t] = last
        for name, values in (("batch",batched),("recompute",serial),("stream",streamed)):
            result[f"{name}_max_probability_error"] = float(np.abs(values-cached).max())
            if not np.allclose(values,cached,atol=1e-6,rtol=0) or not np.array_equal(values.argmax(-1),cached.argmax(-1)):
                raise RuntimeError(f"{name} prefix equivalence failed; inspect before proceeding")
    return result


def export_all(cfg, device="cuda", splits=None):
    verify_upstream()
    details = plan(cfg)
    cp = path(cfg["adapter"]["checkpoint"])
    if not cp.is_file() or not details["data_cache_exists"]:
        raise FileNotFoundError("Existing GRU checkpoint/cache missing; check --plan paths. No backbone training or data download was started.")
    expected = cfg["adapter"].get("expected_sha256")
    checkpoint_sha = file_sha256(cp)
    if expected and checkpoint_sha != expected:
        raise ValueError("Existing checkpoint differs from the previously verified GRU weights")
    import torch
    from qd_exp.cache import load_checkpoint_model

    if device == "cpu" and not cfg.get("smoke_only"):
        raise ValueError("Formal exports require the GPU VM; CPU is reserved for smoke")
    b, _ = _source(cfg)
    model, checkpoint, cache, meta = load_checkpoint_model(cp, b, device)
    for p in model.parameters():
        p.requires_grad_(False)
    parts = partitions(cfg["partitions"])
    smoke = bool(cfg.get("smoke_only", False))
    summaries = {}
    for split in (splits or list(COUNTS)):
        out = path(cfg["traces"][split]["path"])
        out.mkdir(parents=True, exist_ok=True)
        raw = np.load(cache/f"{split}_points.npy",mmap_mode="r")
        lens = np.load(cache/f"{split}_lengths.npy",mmap_mode="r")
        labels = np.load(cache/f"{split}_labels.npy",mmap_mode="r")
        ids = selected_indices(split, smoke, parts)
        batch = int(cfg["adapter"]["extraction_batch_sizes"][split])
        if split in ("valid","test") and batch != 1:
            raise ValueError("Shared GRU validation/test extraction uses batch size 1")
        source = {"checkpoint_sha256":checkpoint_sha,"split":split,"indices_sha256":digest_json(ids.tolist()),
                  "data_meta_sha256":file_sha256(cache/"meta.json"),
                  "raw_file":str(cache/f"{split}_points.npy"),
                  "raw_file_size":(cache/f"{split}_points.npy").stat().st_size,
                  "raw_file_mtime_ns":(cache/f"{split}_points.npy").stat().st_mtime_ns,
                  "lengths_sha256":file_sha256(cache/f"{split}_lengths.npy"),
                  "labels_sha256":file_sha256(cache/f"{split}_labels.npy"),
                  "torch":str(torch.__version__),"cuda":torch.version.cuda,"device":device,
                  "batch_size":batch,"smoke_only":smoke,"fractions":FRACTIONS.tolist()}
        fp = digest_json(source)
        manifest_file, progress_file = out/"manifest.json", out/"progress.json"
        if manifest_file.exists():
            old = json.loads(manifest_file.read_text())
            if old.get("fingerprint") != fp:
                raise ValueError(f"Stale export identity: {out}; use another output root")
            for name in ("logits","labels","indices","lengths","n_obs","fractions"):
                arr = np.load(out/f"{name}.npy",mmap_mode="r",allow_pickle=False)
                if name == "logits" and arr.shape != (len(ids),10,20):
                    raise ValueError("Completed prediction array is corrupt")
            print(f"Reusing complete predictions: {out}",flush=True)
            summaries[split]=old
            continue
        if progress_file.exists():
            progress=json.loads(progress_file.read_text())
            if progress["fingerprint"] != fp:
                raise ValueError(f"Interrupted export has a different identity: {out}")
            at=int(progress["completed_rows"])
            zmap=np.lib.format.open_memmap(out/"logits.npy",mode="r+")
            if zmap.shape != (len(ids),10,20):
                raise ValueError("Interrupted prediction array has the wrong shape")
        else:
            at=0
            zmap=np.lib.format.open_memmap(out/"logits.npy",mode="w+",dtype=np.float32,shape=(len(ids),10,20))
            for name, arr in {"labels":np.asarray(labels[ids],dtype=np.int64),"indices":ids,
                              "lengths":np.asarray(lens[ids],dtype=np.int64),
                              "n_obs":prefix_counts(lens[ids]),"fractions":FRACTIONS}.items():
                _atomic_npy(out/f"{name}.npy",arr)
            save_json_atomic(progress_file,{"fingerprint":fp,"completed_rows":0})
        started=time.perf_counter()
        try:
            with torch.inference_mode(),torch.autocast(device_type=torch.device(device).type,enabled=False):
                for start in range(at,len(ids),batch):
                    chosen=ids[start:start+batch]
                    lengths=np.asarray(lens[chosen],dtype=np.int64)
                    x=torch.from_numpy(np.array(raw[chosen,:int(lengths.max())],copy=True)).to(device).float()
                    x[...,:2] /= float(meta["scale"])
                    logits=model(x)
                    positions=torch.as_tensor(prefix_counts(lengths)-1,device=device)
                    rows=torch.arange(len(chosen),device=device)[:,None]
                    zmap[start:start+len(chosen)]=logits[rows,positions].cpu().numpy()
                    at=start+len(chosen)
                    if at==len(ids) or (start//batch)%50==0:
                        zmap.flush()
                        save_json_atomic(progress_file,{"fingerprint":fp,"completed_rows":at})
                        print(f"{cfg['adapter']['model_label']} {split}: {at:,}/{len(ids):,} rows",flush=True)
            diagnostic=equivalence(model,raw,lens,ids,float(meta["scale"]),zmap,device)
        finally:
            zmap.flush()
            save_json_atomic(progress_file,{"fingerprint":fp,"completed_rows":at})
        manifest={"status":"complete","fingerprint":fp,"source_identity":source,
                  "checkpoint_sha256":checkpoint_sha,"checkpoint":str(cp),"checkpoint_epoch":int(checkpoint["epoch"]),
                  "classes":CLASSES,"normalization_scale":float(meta["scale"]),"split":split,
                  "n_sketches":len(ids),"fractions":FRACTIONS.tolist(),"smoke_only":smoke,
                  "batch_size":batch,"precision":"FP32","tf32":False,"equivalence_check":diagnostic,
                  "export_seconds_this_invocation":time.perf_counter()-started,
                  "export_time_is_online_latency":False,"backbone_weights_changed":False,
                  "raw_points_identity_scope":"path, file size and modification time plus official metadata; not a full points-file hash"}
        save_json_atomic(manifest_file,manifest)
        summaries[split]=manifest
        print(f"EXPORT COMPLETE: {out}",flush=True)
        del zmap,raw,lens,labels
    return summaries


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="configs/stop_score_gru_baseline.yaml")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--splits",nargs="+",choices=tuple(COUNTS),default=list(COUNTS))
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--plan",action="store_true")
    args=p.parse_args();cfg=load_config(args.config)
    if args.smoke:cfg=smoke_config(cfg)
    if args.plan:print(json.dumps(plan(cfg),ensure_ascii=False,indent=2))
    else:export_all(cfg,args.device,args.splits)


if __name__ == "__main__":
    main()
