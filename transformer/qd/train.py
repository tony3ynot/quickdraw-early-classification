"""Training script.

Run (from the repo root on the VM, with the virtualenv active):
  python -m qd.train --config configs/mamba_20cls.yaml            # from scratch
  python -m qd.train --config configs/mamba_20cls.yaml --resume   # continue from where it stopped

Training: a classification loss is applied at every step of the sketch (dense per-step
cross-entropy). Since the model is causal, the loss at position t trains it to classify
from only the first t+1 points. With a loss only at the last step, predictions on
partially drawn sketches are barely learned (see the ablation in SketchMamba,
arXiv 2607.23580).

Outputs (~/runs/<run_name>/):
  train.log           progress log
  history.json        per-epoch validation results and elapsed time
  best.pt / last.pt   checkpoints (best = highest mean valid accuracy over the 10 observation points)
  train_summary.json  summary: total training time, parameter count, etc.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import time

import torch
import torch.nn.functional as F

from qd.common import Logger, count_parameters, load_config, run_dir, set_seed
from qd.data import SketchSplit, build_cache, load_meta, load_split, prefix_lengths
from qd.evaluate import fraction_predictions
from qd.model import build_model


def dense_cross_entropy(logits: torch.Tensor, lengths: torch.Tensor, labels: torch.Tensor,
                        reduction: str = "mean") -> torch.Tensor:
    """Cross-entropy over all non-padding steps. logits [B, L, C]."""
    batch, seq_len, _ = logits.shape
    is_real = torch.arange(seq_len, device=logits.device).unsqueeze(0) < lengths.unsqueeze(1)
    targets = labels.unsqueeze(1).expand(batch, seq_len)
    return F.cross_entropy(logits[is_real].float(), targets[is_real], reduction=reduction)


@torch.no_grad()
def validate(model, split: SketchSplit, fractions, batch_size: int, amp: bool) -> dict:
    """Validation loss and accuracy when predicting at each point from 10% to 100% (no stopping policy)."""
    model.eval()
    if batch_size == 1:
        return validate_one_at_a_time(model, split, fractions, amp)
    loss_sum, n_points = 0.0, 0
    correct = torch.zeros(len(fractions), device=split.points.device)
    for x, lengths, labels in split.batches(batch_size):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(x)
        loss_sum += dense_cross_entropy(logits, lengths, labels, reduction="sum").item()
        n_points += int(lengths.sum())
        preds = fraction_predictions(logits, lengths, fractions)
        correct += (preds == labels.unsqueeze(1)).sum(0)
    acc = (correct / len(split)).tolist()
    return {
        "loss": loss_sum / n_points,
        "acc_by_fraction": [round(a, 4) for a in acc],
        "mean_acc": sum(acc) / len(acc),
        "final_acc": acc[-1],
    }


@torch.no_grad()
def validate_one_at_a_time(model, split: SketchSplit, fractions, amp: bool) -> dict:
    """The same batch-one validation, with invariant preprocessing done once.

    Each forward still receives exactly one unpadded sketch. Precomputing
    normalization and observation indices avoids per-sketch host/device
    synchronization unrelated to the classifier or evaluation protocol.
    """
    model.eval()
    points = split.points.float()
    points[..., :2] /= split.scale
    lengths = split.lengths.cpu().tolist()
    last_indices = prefix_lengths(split.lengths, fractions) - 1
    correct = torch.zeros(len(fractions), device=points.device)
    loss_sum = torch.zeros((), dtype=torch.float64, device=points.device)
    for i, n in enumerate(lengths):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(points[i:i + 1, :n])
        loss_sum += F.cross_entropy(logits[0].float(), split.labels[i].expand(n), reduction="sum")
        predictions = logits[0, last_indices[i]].argmax(-1)
        correct += predictions == split.labels[i]
    acc = (correct / len(split)).tolist()
    return {"loss": loss_sum.item() / sum(lengths),
            "acc_by_fraction": [round(a, 4) for a in acc],
            "mean_acc": sum(acc) / len(acc), "final_acc": acc[-1]}


def main() -> None:
    parser = argparse.ArgumentParser(description="QuickDraw sequence classifier training")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true", help="last.pt가 있으면 이어서 학습")
    parser.add_argument("--max-steps", type=int, default=None, help="동작 확인용: 이 step 수만 돌고 종료")
    parser.add_argument("--run-name", default=None, help="설정 파일의 run_name 덮어쓰기")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.run_name:
        cfg["run_name"] = args.run_name
    tc = cfg["train"]
    out = run_dir(cfg)
    log = Logger(out / "train.log")
    set_seed(cfg["seed"])
    device = torch.device("cuda")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))

    # ---- Data: load everything onto the GPU ----
    cache = build_cache(cfg["data"])
    meta = load_meta(cache)
    train = load_split(cache, "train").to(device)
    valid = load_split(cache, "valid").to(device)

    # ---- Model, optimizer, schedule ----
    model = build_model(cfg["model"], n_classes=len(meta["classes"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    steps_per_epoch = len(train) // tc["batch_size"]
    total_steps = steps_per_epoch * tc["epochs"]

    def lr_scale(step: int) -> float:
        """Linear warmup, then cosine decay."""
        if step < tc["warmup_steps"]:
            return (step + 1) / tc["warmup_steps"]
        progress = (step - tc["warmup_steps"]) / max(1, total_steps - tc["warmup_steps"])
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)

    state = {"epoch": 0, "step": 0, "best": -1.0, "best_epoch": 0,
             "train_seconds": 0.0, "val_seconds": 0.0, "history": []}
    last_path = out / "last.pt"
    if args.resume and last_path.exists():
        ckpt = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        state = ckpt["state"]
        if "rng_state" in ckpt:
            torch.set_rng_state(ckpt["rng_state"]["cpu"].cpu())
            torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["rng_state"]["cuda"]])
        log(f"resume: epoch {state['epoch']} / step {state['step']} 부터 이어서 학습")

    n_params = count_parameters(model)
    log(f"run={cfg['run_name']}  params={n_params:,}  gpu={torch.cuda.get_device_name(0)}")
    log(f"train={len(train):,}  valid={len(valid):,}  classes={len(meta['classes'])}  "
        f"batch={tc['batch_size']}  steps/epoch={steps_per_epoch}  epochs={tc['epochs']}")

    stop_early = False

    for epoch in range(state["epoch"], tc["epochs"]):
        shuffle_rng = torch.Generator().manual_seed(cfg["seed"] + epoch)
        model.train()
        t_epoch = time.time()
        loss_window, t_window = 0.0, time.time()
        for i, (x, lengths, labels) in enumerate(
                train.batches(tc["batch_size"], shuffle=True, generator=shuffle_rng, drop_last=True)):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tc["amp"]):
                logits = model(x)
            loss = dense_cross_entropy(logits, lengths, labels)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            optimizer.step()
            scheduler.step()
            state["step"] += 1

            loss_window += loss.item()
            if (i + 1) % tc["log_every"] == 0:
                speed = tc["log_every"] / (time.time() - t_window)
                log(f"epoch {epoch + 1} step {i + 1}/{steps_per_epoch}  "
                    f"loss {loss_window / tc['log_every']:.4f}  "
                    f"lr {scheduler.get_last_lr()[0]:.2e}  {speed:.1f} it/s")
                loss_window, t_window = 0.0, time.time()
            if args.max_steps and state["step"] >= args.max_steps:
                stop_early = True
                break
        train_seconds = time.time() - t_epoch
        state["train_seconds"] += train_seconds

        # ---- End of epoch: validation + checkpoint ----
        t_val = time.time()
        val = validate(model, valid, cfg["eval"]["fractions"], tc["eval_batch_size"],
                       tc.get("val_amp", tc["amp"]))
        state["val_seconds"] += time.time() - t_val
        state["epoch"] = epoch + 1
        state["history"].append({"epoch": epoch + 1, "train_seconds": round(train_seconds, 1), **val})
        log(f"epoch {epoch + 1} 완료 ({train_seconds / 60:.1f}분)  val_loss {val['loss']:.4f}  "
            f"val_acc@100% {val['final_acc']:.4f}  val_acc 평균(10~100%) {val['mean_acc']:.4f}")

        weights = {"model": model.state_dict(), "config": cfg, "classes": meta["classes"],
                   "scale": meta["scale"], "epoch": epoch + 1, "val": val}
        if val["mean_acc"] > state["best"]:
            state["best"], state["best_epoch"] = val["mean_acc"], epoch + 1
            torch.save(weights, out / "best.pt")
        torch.save({**weights, "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "state": state,
                    "rng_state": {"cpu": torch.get_rng_state(),
                                  "cuda": torch.cuda.get_rng_state_all()}}, last_path)
        checkpoint_dir = out / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        epoch_path = checkpoint_dir / f"epoch_{epoch + 1:03d}.pt"
        if not epoch_path.exists():
            shutil.copy2(last_path, epoch_path)
        with open(out / "history.json", "w", encoding="utf-8") as f:
            json.dump(state["history"], f, indent=2)
        if stop_early:
            log("--max-steps에 도달해 종료")
            break

    summary = {
        "run_name": cfg["run_name"],
        "completed": not stop_early,
        "epochs_done": state["epoch"],
        "steps_done": state["step"],
        "train_seconds": round(state["train_seconds"], 1),
        "val_seconds": round(state["val_seconds"], 1),
        "train_hours": round(state["train_seconds"] / 3600, 3),
        "best_epoch": state["best_epoch"],
        "best_val_mean_acc": round(state["best"], 4),
        "n_params": n_params,
        "gpu": torch.cuda.get_device_name(0),
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "n_train": len(train),
        "n_valid": len(valid),
        "torch": torch.__version__,
        "validation_batch_size": tc["eval_batch_size"],
        "validation_precision": "bf16" if tc.get("val_amp", tc["amp"]) else "fp32",
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    with open(out / "train_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log(f"학습 종료: 학습 시간 {summary['train_hours']:.2f}시간, "
        f"best epoch {summary['best_epoch']} (val 평균 정확도 {summary['best_val_mean_acc']:.4f})")


if __name__ == "__main__":
    main()
