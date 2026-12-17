"""Dense CE + detached historical-margin ranking GRU training.

The official data splits and normalization are shared with the supplied Mamba
baseline. Validation is FP32 and selects the checkpoint with the highest mean
accuracy over the ten observation fractions. A resumed run restarts an
interrupted epoch from the last fully saved epoch; partial epochs are not
mistaken for completed epochs.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from qd_gru.common import Logger, count_parameters, load_config, run_dir, set_seed
from qd_gru.data import SketchSplit, build_cache, load_meta, load_split, prefix_lengths
from qd_gru.model import GRUClassifier
from qd_exp.ranking_loss import LOSS_CONVENTION, dense_cross_entropy, loss_components



@torch.no_grad()
def validate(model: torch.nn.Module, split: SketchSplit, fractions,
             batch_size: int, amp: bool = False) -> dict:
    """Full-split FP32 validation without applying the early stopping policy.

    ``amp`` is accepted for source compatibility; validation always uses FP32.
    Batching cannot expose future points in this unidirectional GRU.
    """
    model.eval()
    loss_sum, n_points = 0.0, 0
    correct = torch.zeros(len(fractions), dtype=torch.long, device=split.points.device)
    for x, lengths, labels in split.batches(batch_size):
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = model(x.float())
        loss_sum += dense_cross_entropy(logits, lengths, labels, reduction="sum").item()
        n_points += int(lengths.sum().item())
        positions = prefix_lengths(lengths, fractions) - 1
        rows = torch.arange(len(labels), device=logits.device)[:, None]
        predictions = logits[rows, positions].argmax(-1)
        correct += (predictions == labels[:, None]).sum(0)
    acc = (correct.double() / len(split)).tolist()
    return {"loss": loss_sum / n_points, "acc_by_fraction": acc,
            "mean_acc": sum(acc) / len(acc), "final_acc": acc[-1],
            "precision": "float32", "batch_size": batch_size}


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _save_atomic(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _write_json(payload, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2, allow_nan=False)
    temporary.replace(path)


def _rng_state() -> dict:
    numpy_state = np.random.get_state()
    return {"python": random.getstate(), "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "numpy": {"algorithm": numpy_state[0],
                      "keys": torch.from_numpy(numpy_state[1].astype(np.int64)),
                      "position": int(numpy_state[2]), "has_gauss": int(numpy_state[3]),
                      "cached_gaussian": float(numpy_state[4])}}


def _restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    ns = state["numpy"]
    np.random.set_state((ns["algorithm"], ns["keys"].cpu().numpy().astype(np.uint32),
                         ns["position"], ns["has_gauss"], ns["cached_gaussian"]))
    if torch.cuda.is_available() and state["torch_cuda"]:
        torch.cuda.set_rng_state_all([item.cpu() for item in state["torch_cuda"]])


def _resume_signature(cfg: dict) -> dict:
    """Paths may move, but data, architecture and optimization must match."""
    data = {k: v for k, v in cfg["data"].items() if k not in ("raw_dir", "cache_dir")}
    training = {k: v for k, v in cfg["train"].items()
                if k not in ("out_dir", "log_every", "eval_batch_size")}
    return {"seed": cfg["seed"], "data": data, "model": cfg["model"],
            "train": training, "fractions": cfg["eval"]["fractions"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="QuickDraw 2-layer GRU with margin Ranking Loss")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true", help="Resume the last complete epoch")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--device", default="cuda", help="cuda (training) or cpu (small tests)")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Smoke test only; requires a separate --run-name; no best.pt/last.pt")
    args = parser.parse_args()
    if args.max_steps is not None and (args.max_steps < 1 or not args.run_name or args.resume):
        parser.error("--max-steps must be positive, use a separate --run-name, and omit --resume")

    cfg = load_config(args.config)
    original_run_name = cfg["run_name"]
    if args.run_name:
        cfg["run_name"] = args.run_name
    if args.max_steps is not None and cfg["run_name"] == original_run_name:
        parser.error("Smoke --run-name must differ from the config's formal run_name")
    tc = cfg["train"]
    tc.setdefault("ranking_lambda", 6.0)
    ranking_lambda = float(tc["ranking_lambda"])
    if not math.isfinite(ranking_lambda) or ranking_lambda < 0:
        raise ValueError("train.ranking_lambda must be finite and nonnegative")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable. Run this in the GPU VM SSH terminal.")
    amp = bool(tc.get("amp", True)) and device.type == "cuda"
    if amp and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unavailable: set train.amp=false explicitly for this device.")
    if int(tc["epochs"]) < 1 or int(tc["batch_size"]) < 1:
        raise ValueError("epochs and batch_size must be positive")
    out = run_dir(cfg)
    last_path = out / "last.pt"
    artifacts = ("last.pt", "best.pt", "smoke_last.pt", "train_summary.json")
    if args.resume and not last_path.exists():
        if any((out / name).exists() for name in artifacts):
            raise FileExistsError(f"{out} has artifacts but no resumable last.pt; use a new run name")
    elif not args.resume and any((out / name).exists() for name in artifacts):
        raise FileExistsError(f"{out} already contains a run; use --resume or a new --run-name")
    out.mkdir(parents=True, exist_ok=True)
    log = Logger(out / "train.log")
    set_seed(int(cfg["seed"]))
    # Match the team's FP32 evaluation settings, including training validation.
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    cache = build_cache(cfg["data"])
    meta = load_meta(cache)
    if list(meta["classes"]) != list(cfg["data"]["classes"]):
        raise ValueError("Cache classes/order disagree with the configuration")
    if not math.isfinite(float(meta["scale"])) or meta["scale"] <= 0:
        raise ValueError("Invalid training normalization scale")
    train = load_split(cache, "train").to(device)
    valid = load_split(cache, "valid").to(device)
    steps_per_epoch = len(train) // int(tc["batch_size"])
    if steps_per_epoch < 1:
        raise ValueError("Training split has fewer samples than one full training batch")
    if args.max_steps is not None and args.max_steps > steps_per_epoch:
        raise ValueError("Smoke --max-steps must fit inside one epoch; lower --max-steps")
    total_steps = steps_per_epoch * int(tc["epochs"])
    model = GRUClassifier(cfg["model"], num_classes=len(meta["classes"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tc["lr"]),
                                  betas=(0.9, 0.999), eps=1e-8,
                                  weight_decay=float(tc["weight_decay"]))

    def lr_scale(step: int) -> float:
        warmup = int(tc["warmup_steps"])
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    state = {"epoch": 0, "step": 0, "best": -1.0, "best_epoch": 0,
             "train_seconds": 0.0, "val_seconds": 0.0, "history": []}
    if args.resume and last_path.exists():
        # This checkpoint is generated locally by this trainer. No pickle
        # classes or NumPy objects are required by weights_only=True.
        ckpt = torch.load(last_path, map_location=device, weights_only=True)
        if (ckpt.get("experiment_type") != "gru_margin_ranking"
                or ckpt.get("loss_convention") != LOSS_CONVENTION):
            raise ValueError("Resume checkpoint uses a different training objective")
        if _resume_signature(ckpt["config"]) != _resume_signature(cfg):
            raise ValueError("Resume config differs in model/data/training schedule; use a new run name")
        if ckpt["classes"] != meta["classes"] or ckpt["scale"] != meta["scale"]:
            raise ValueError("Resume checkpoint and current dataset metadata disagree")
        if ckpt.get("completed_epoch") is not True:
            raise ValueError("Only complete-epoch checkpoints can be resumed")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        state = ckpt["state"]
        _restore_rng(ckpt["rng_state"])
        log(f"resume: completed epochs={state['epoch']}, steps={state['step']}; "
            "an interrupted partial epoch restarts from this checkpoint")

    n_params = count_parameters(model)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    log(f"run={cfg['run_name']} params={n_params:,} device={gpu_name} amp_bf16={amp}")
    log(f"train={len(train):,} valid={len(valid):,} batch={tc['batch_size']} "
        f"steps/epoch={steps_per_epoch} epochs={tc['epochs']} scale={meta['scale']:.12f}")
    log("validation: FP32; selection=mean accuracy at all 10 observation fractions")
    log(f"objective: Dense CE + {ranking_lambda:g} * past-max margin ranking; historical target detached")
    log("fresh seed initialization; architecture and inference policy are unchanged")
    _write_json(cfg, out / "resolved_config.json")

    def weights(epoch: int, val) -> dict:
        return {"model": model.state_dict(), "config": cfg, "classes": meta["classes"],
                "scale": meta["scale"], "epoch": epoch, "val": val,
                "model_type": "gru", "completed_epoch": True,
                "experiment_type": "gru_margin_ranking", "ranking_lambda": ranking_lambda,
                "loss_convention": LOSS_CONVENTION}

    def checkpoint(epoch: int, val) -> None:
        _save_atomic({**weights(epoch, val), "optimizer": optimizer.state_dict(),
                      "scheduler": scheduler.state_dict(), "state": state,
                      "rng_state": _rng_state()}, last_path)

    # Saving epoch zero also makes interruption during the very first epoch
    # resumable without changing the initialized weights/RNG state.
    if not last_path.exists() and args.max_steps is None:
        checkpoint(0, None)

    smoke = args.max_steps is not None
    stop_smoke = False
    for epoch in range(int(state["epoch"]), int(tc["epochs"])):
        model.train()
        shuffle_rng = torch.Generator().manual_seed(int(cfg["seed"]) + epoch)
        _sync(device)
        started = time.perf_counter()
        window_started = started
        loss_window = ce_window = rank_window = 0.0
        epoch_ce_points = epoch_rank_points = epoch_points = 0.0
        window_count = 0
        for i, (x, lengths, labels) in enumerate(train.batches(
                int(tc["batch_size"]), shuffle=True, generator=shuffle_rng, drop_last=True)):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(x)
                components = loss_components(logits, lengths, labels, ranking_lambda)
                loss = components["loss"]
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("Non-finite training loss; last complete epoch is preserved")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tc["grad_clip"]),
                                           error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            state["step"] += 1
            loss_window += loss.item()
            ce_value = components["dense_ce"].item()
            rank_value = components["ranking_loss"].item()
            point_count = int(lengths.sum().item())
            ce_window += ce_value
            rank_window += rank_value
            epoch_ce_points += ce_value * point_count
            epoch_rank_points += rank_value * point_count
            epoch_points += point_count
            window_count += 1
            if (i + 1) % int(tc["log_every"]) == 0:
                elapsed = time.perf_counter() - window_started
                log(f"epoch {epoch+1} step {i+1}/{steps_per_epoch} "
                    f"loss {loss_window/window_count:.4f} ce {ce_window/window_count:.4f} "
                    f"rank {rank_window/window_count:.6f} lr {scheduler.get_last_lr()[0]:.2e} "
                    f"{window_count/max(elapsed, 1e-9):.2f} it/s")
                loss_window = ce_window = rank_window = 0.0
                window_count = 0
                window_started = time.perf_counter()
            if smoke and state["step"] >= args.max_steps:
                stop_smoke = True
                break
        _sync(device)
        epoch_seconds = time.perf_counter() - started
        state["train_seconds"] += epoch_seconds
        if stop_smoke:
            payload = weights(epoch, None)
            payload.update({"completed_epoch": False, "smoke_only": True,
                            "steps_done": state["step"]})
            _save_atomic(payload, out / "smoke_last.pt")
            log(f"smoke passed: {state['step']} optimizer steps; "
                "smoke_last.pt is diagnostic only; formal best.pt/last.pt were not created")
            break

        _sync(device)
        started_val = time.perf_counter()
        val = validate(model, valid, cfg["eval"]["fractions"],
                       int(tc.get("eval_batch_size", cfg["eval"].get("val_batch_size", 512))))
        _sync(device)
        val_seconds = time.perf_counter() - started_val
        state["val_seconds"] += val_seconds
        state["epoch"] = epoch + 1
        state["history"].append({"epoch": epoch+1, "train_seconds": epoch_seconds,
                                  "val_seconds": val_seconds,
                                  "train_dense_ce": epoch_ce_points / epoch_points,
                                  "train_ranking_loss": epoch_rank_points / epoch_points,
                                  "train_objective": (epoch_ce_points + ranking_lambda * epoch_rank_points) / epoch_points,
                                  **val})
        log(f"epoch {epoch+1} done ({epoch_seconds/60:.2f} min); "
            f"val_loss={val['loss']:.4f} mean_acc={val['mean_acc']:.4%} "
            f"final_acc={val['final_acc']:.4%}")
        if val["mean_acc"] > state["best"]:
            state["best"], state["best_epoch"] = val["mean_acc"], epoch + 1
            _save_atomic(weights(epoch+1, val), out / "best.pt")
        checkpoint(epoch+1, val)
        _write_json(state["history"], out / "history.json")

    summary = {"run_name": cfg["run_name"], "completed": not smoke and state["epoch"] >= tc["epochs"],
               "experiment_type": "gru_margin_ranking", "ranking_lambda": ranking_lambda,
               "loss_convention": LOSS_CONVENTION,
               "initialization": "random initialization from configured seed; no baseline fine-tuning",
               "smoke_only": smoke, "epochs_done": state["epoch"], "steps_done": state["step"],
               "train_seconds": state["train_seconds"], "val_seconds": state["val_seconds"],
               "train_hours": state["train_seconds"]/3600, "best_epoch": state["best_epoch"],
               "best_val_mean_acc": state["best"] if state["best"] >= 0 else None,
               "n_params": n_params, "gpu": gpu_name, "device": str(device),
               "peak_gpu_memory_gib": torch.cuda.max_memory_allocated(device)/2**30
                    if device.type == "cuda" else None,
               "n_train": len(train), "n_valid": len(valid), "steps_per_epoch": steps_per_epoch,
               "batch_size": tc["batch_size"], "drop_last": True, "train_amp_bf16": amp,
               "validation_precision": "float32", "torch": str(torch.__version__),
               "cuda_runtime": torch.version.cuda, "classes": meta["classes"],
               "scale": meta["scale"], "checkpoint_selection": "mean validation accuracy over fractions",
               "resume_semantics": "restart incomplete epoch from last completed epoch; RNG restored"}
    _write_json(summary, out / "train_summary.json")
    log(f"finished: completed={summary['completed']} train_hours={summary['train_hours']:.3f} "
        f"best_epoch={summary['best_epoch']}")


if __name__ == "__main__":
    main()
