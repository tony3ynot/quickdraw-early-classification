"""Matched CE/KD training with independent selection data and resumable snapshots."""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from qd.common import Logger, count_parameters, set_seed
from qd.model import build_model
from qd.study_common import (atomic_json, atomic_torch, digest_json, load_frozen_model,
                             progress, read_json, sha256, utc_now)
from qd.train import dense_cross_entropy, validate


def dense_kd_loss(logits, lengths, labels, teacher_logits, weight, temperature):
    """CE + weight*T^2*KL(teacher_full/T || student_prefix/T).

    All real points share the original dense-CE normalization. Padding has
    zero CE/KD gradient. Teacher targets are detached even if misconfigured.
    """
    ce = dense_cross_entropy(logits, lengths, labels)
    mask = torch.arange(logits.shape[1], device=logits.device)[None] < lengths[:, None]
    student = F.log_softmax(logits.float() / temperature, dim=-1)
    target = F.softmax(teacher_logits.detach().float() / temperature, dim=-1)
    divergence = F.kl_div(student, target[:, None, :].expand_as(student), reduction="none").sum(-1)
    kd = divergence[mask].mean() * temperature ** 2
    return ce + weight * kd, ce, kd


def teacher_cache(model_path, split, output, cfg, root):
    """Training targets only, in original train order; restart from flushed row."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"teacher_sha256": sha256(model_path), "n": len(split), "dtype": "float32",
                "classes": cfg["data"]["classes"], "scale": split.scale,
                "lengths_sha256": __import__("hashlib").sha256(split.lengths.cpu().numpy().tobytes()).hexdigest(),
                "labels_sha256": __import__("hashlib").sha256(split.labels.cpu().numpy().tobytes()).hexdigest(),
                "batch_size": cfg["study"]["teacher_batch_size"], "precision": "FP32", "split": "train"}
    signature = digest_json(manifest)
    status_path, target_path = output / "cache_progress.json", output / "train_logits.npy"
    start = 0
    if status_path.exists():
        status = read_json(status_path)
        if status["signature"] != signature:
            raise RuntimeError("Teacher cache provenance changed; choose a new study directory")
        start = status["rows_complete"]
        if status.get("completed"):
            if status["sha256"] != sha256(target_path):
                raise RuntimeError("Teacher target checksum mismatch")
            return target_path
    targets = np.lib.format.open_memmap(target_path, mode="r+" if start else "w+", dtype=np.float32,
                                        shape=(len(split), len(manifest["classes"])))
    model, _ = load_frozen_model(model_path, split.points.device)
    batch = cfg["study"]["teacher_batch_size"]
    with torch.inference_mode():
        for row in range(start, len(split), batch):
            end = min(row + batch, len(split))
            index = torch.arange(row, end, device=split.points.device)
            points, lengths, _ = split.batch(index)
            logits = model(points)
            targets[row:end] = logits[torch.arange(end - row, device=points.device), lengths - 1].cpu().numpy()
            if end % (batch * 20) == 0 or end == len(split):
                targets.flush()
                atomic_json(status_path, {**manifest, "signature": signature, "rows_complete": end,
                                          "completed": False, "updated_utc": utc_now()})
                progress(root, "teacher_targets", rows=end, total=len(split))
                print(f"teacher targets {end:,}/{len(split):,}", flush=True)
    del targets, model
    torch.cuda.empty_cache()
    atomic_json(status_path, {**manifest, "signature": signature, "rows_complete": len(split),
                              "completed": True, "sha256": sha256(target_path), "updated_utc": utc_now()})
    return target_path


def train_arm(cfg, arm, train, selection, meta, root, teacher_targets=None):
    output = Path(root) / arm
    output.mkdir(parents=True, exist_ok=True)
    log = Logger(output / "train.log")
    signature = digest_json({"config": cfg, "arm": arm,
                             "teacher": sha256(teacher_targets) if teacher_targets else None})
    completed = output / "training_complete.json"
    if completed.exists():
        summary = read_json(completed)
        if summary["signature"] != signature or sha256(output / "best.pt") != summary["best_sha256"]:
            raise RuntimeError("Completed training provenance mismatch")
        return output / "best.pt"
    set_seed(cfg["seed"])
    tc = cfg["train"]
    device = train.points.device
    model = build_model(cfg["model"], len(meta["classes"])).to(device)
    initial_sha = __import__("hashlib").sha256(b"".join(
        p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    steps_per_epoch = len(train) // tc["batch_size"]
    if steps_per_epoch < 1:
        raise ValueError("No full training batch")
    total_steps = steps_per_epoch * tc["epochs"]

    def lr_scale(step):
        if step < tc["warmup_steps"]:
            return (step + 1) / tc["warmup_steps"]
        fraction = (step - tc["warmup_steps"]) / max(1, total_steps - tc["warmup_steps"])
        return .5 * (1 + math.cos(math.pi * min(1., fraction)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    state = {"completed_epochs": 0, "batch_in_epoch": 0, "step": 0, "best": -1.,
             "best_epoch": 0, "train_seconds": 0., "val_seconds": 0., "history": [],
             "initial_parameter_sha256": initial_sha}
    last_path = output / "last.pt"
    if last_path.exists():
        checkpoint = torch.load(last_path, map_location=device, weights_only=True)
        if checkpoint["signature"] != signature:
            raise RuntimeError("Resume config/teacher mismatch; refusing incompatible resume")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        state = checkpoint["state"]
        torch.set_rng_state(checkpoint["rng_cpu"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([s.cpu() for s in checkpoint["rng_cuda"]])
        log(f"RESUME completed_epochs={state['completed_epochs']} batch={state['batch_in_epoch']} step={state['step']}")
    targets = None
    if teacher_targets:
        # ~112 MB on GPU; exact sample-index alignment with the shuffle order.
        targets = torch.from_numpy(np.load(teacher_targets).copy()).to(device)
        if targets.shape != (len(train), len(meta["classes"])):
            raise ValueError("Teacher target shape mismatch")

    def weights(epoch, validation):
        return {"model": model.state_dict(), "config": cfg, "classes": meta["classes"],
                "scale": meta["scale"], "epoch": epoch, "val": validation,
                "arm": arm, "signature": signature}

    def save_resume(epoch, validation):
        value = {**weights(epoch, validation), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "state": state,
                 "rng_cpu": torch.get_rng_state(),
                 "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}
        atomic_torch(last_path, value)
        return value

    log(f"START arm={arm} train={len(train)} selection={len(selection)} parameters={count_parameters(model)} "
        f"epochs={tc['epochs']} batch={tc['batch_size']} init={initial_sha}")
    for epoch in range(state["completed_epochs"], tc["epochs"]):
        model.train()
        generator = torch.Generator().manual_seed(cfg["seed"] + epoch)
        order = torch.randperm(len(train), generator=generator).to(device)
        start_batch = state["batch_in_epoch"]
        window = np.zeros(3)
        window_steps, window_time, segment_time = 0, time.perf_counter(), time.perf_counter()
        for batch_index in range(start_batch, steps_per_epoch):
            indices = order[batch_index * tc["batch_size"]:(batch_index + 1) * tc["batch_size"]]
            points, lengths, labels = train.batch(indices)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=tc["amp"]):
                logits = model(points)
            if targets is None:
                ce = dense_cross_entropy(logits, lengths, labels)
                kd, loss = ce.detach() * 0, ce
            else:
                loss, ce, kd = dense_kd_loss(logits, lengths, labels, targets[indices],
                                            cfg["study"]["kd_weight"], cfg["study"]["kd_temperature"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss: arm={arm} epoch={epoch+1} batch={batch_index+1}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            state["step"] += 1
            state["batch_in_epoch"] = batch_index + 1
            window += (loss.item(), ce.item(), kd.item())
            window_steps += 1
            if state["step"] % tc["log_every"] == 0 or batch_index + 1 == steps_per_epoch:
                elapsed = time.perf_counter() - window_time
                averages = window / window_steps
                log(f"{arm} epoch={epoch+1}/{tc['epochs']} batch={batch_index+1}/{steps_per_epoch} "
                    f"loss={averages[0]:.5f} ce={averages[1]:.5f} kd={averages[2]:.5f} "
                    f"grad_norm={norm.item():.3f} lr={scheduler.get_last_lr()[0]:.3g} it/s={window_steps/elapsed:.2f}")
                progress(root, f"train_{arm}", epoch=epoch+1, epochs=tc["epochs"],
                         batch=batch_index+1, batches=steps_per_epoch, step=state["step"],
                         total_steps=total_steps, loss=float(averages[0]))
                window[:] = 0
                window_steps, window_time = 0, time.perf_counter()
            if state["step"] % tc["checkpoint_every"] == 0:
                state["train_seconds"] += time.perf_counter() - segment_time
                save_resume(epoch, {})
                segment_time = time.perf_counter()
        state["train_seconds"] += time.perf_counter() - segment_time
        progress(root, f"validate_{arm}", epoch=epoch+1, epochs=tc["epochs"], samples=len(selection))
        started = time.perf_counter()
        validation = validate(model, selection, cfg["eval"]["fractions"], batch_size=1, amp=False)
        state["val_seconds"] += time.perf_counter() - started
        state["completed_epochs"], state["batch_in_epoch"] = epoch + 1, 0
        state["history"].append({"epoch": epoch+1, **validation})
        if validation["mean_acc"] > state["best"]:
            state["best"], state["best_epoch"] = validation["mean_acc"], epoch+1
            atomic_torch(output / "best.pt", weights(epoch+1, validation))
        value = save_resume(epoch+1, validation)
        atomic_torch(output / "checkpoints" / f"epoch_{epoch+1:03d}.pt", value)
        atomic_json(output / "history.json", state["history"])
        log(f"EPOCH {epoch+1} mean_acc={validation['mean_acc']:.6f} full_acc={validation['final_acc']:.6f} "
            f"best_epoch={state['best_epoch']}")
    summary = {"signature": signature, **state, "completed_utc": utc_now(),
               "best_sha256": sha256(output / "best.pt"), "n_train": len(train),
               "n_selection": len(selection), "n_params": count_parameters(model),
               "teacher_targets_sha256": sha256(teacher_targets) if teacher_targets else None}
    atomic_json(completed, summary)
    return output / "best.pt"
