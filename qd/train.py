"""Training script.

Run (from the repo root on the VM, after activating the virtual environment):
  python -m qd.train --config configs/mamba_20cls.yaml            # from scratch
  python -m qd.train --config configs/mamba_20cls.yaml --resume   # continue from where it stopped

Training: a classification loss is applied at every step of the sketch (dense per-step cross-entropy).
Since the model is causal, the loss at position t is the same as training it to "classify from only the first t+1 points".
If the loss is applied only at the last step, predictions on partly drawn sketches are barely learned
(see the ablation in SketchMamba, arXiv 2607.23580).

Outputs (~/runs/<run_name>/):
  train.log           progress log
  history.json        per-epoch validation results and elapsed time
  best.pt / last.pt   checkpoints (best criterion: mean accuracy over the 10 observation points on valid)
  train_summary.json  summary: total training time, number of parameters, etc.
"""
from __future__ import annotations

import argparse
import json
import math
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


def elects_loss(logits: torch.Tensor, stop_logit: torch.Tensor, lengths: torch.Tensor,
                labels: torch.Tensor, fractions, alpha: float,
                fixed_stop_weights=None) -> torch.Tensor:
    """ELECTS loss (Rußwurm et al., arXiv 1901.10681) applied to the 10 observation points.

    At each observation point k the model outputs a stopping probability δ_k (δ = 1 at the last point).
      P(stop at k) = δ_k · Π_{j<k} (1 − δ_j)
      loss = Σ_k P(stop at k) · [ α · CE_k − (1 − α) · p_k(true class) · (1 − observed fraction_k) ]
    The first term is the classification loss at the stopping point; the second is a reward that is larger the earlier the answer is correct.

    Difference from the original paper: the paper adds ε/T at every step to prevent early collapse;
    here that role is played by the baseline dense cross-entropy (main adds the two losses).

    If fixed_stop_weights (length K) is given, the stop head is not used and P(stop at k) is fixed to these values.
    This is for a comparison that separates "the effect of learning to stop jointly" from "the effect of extra loss weight at the observation points".
    """
    pos = prefix_lengths(lengths, fractions) - 1                                  # [B, K]
    obs_logits = logits.float().gather(1, pos.unsqueeze(-1).expand(-1, -1, logits.shape[-1]))
    if fixed_stop_weights is not None:
        p_stop = torch.tensor(list(fixed_stop_weights), device=logits.device,
                              dtype=torch.float32).unsqueeze(0)                    # [1, K]
    else:
        delta = torch.sigmoid(stop_logit.float().gather(1, pos))
        delta = torch.cat([delta[:, :-1], torch.ones_like(delta[:, :1])], dim=1)   # the last step always stops
        still_going = torch.cumprod(1 - delta[:, :-1], dim=1)
        still_going = torch.cat([torch.ones_like(delta[:, :1]), still_going], dim=1)  # Π_{j<k} (1 − δ_j)
        p_stop = delta * still_going                                               # [B, K], sums to 1

    log_p = F.log_softmax(obs_logits, dim=-1)
    ce = -log_p.gather(-1, labels.view(-1, 1, 1).expand(-1, log_p.shape[1], 1)).squeeze(-1)
    frac = torch.tensor(list(fractions), device=logits.device, dtype=torch.float32)
    earliness_reward = torch.exp(-ce) * (1 - frac)
    return (p_stop * (alpha * ce - (1 - alpha) * earliness_reward)).sum(1).mean()


@torch.no_grad()
def validate(model, split: SketchSplit, fractions, batch_size: int, amp: bool) -> dict:
    """Validation loss, and the accuracy when predicting at each point from 10% to 100% (no stopping policy).

    For a model with a stop head, also reports the accuracy and earliness of the rule "stop when stop probability ≥ 0.5".
    """
    model.eval()
    loss_sum, n_points = 0.0, 0
    correct = torch.zeros(len(fractions), device=split.points.device)
    frac = torch.tensor(list(fractions), device=split.points.device)
    stop_correct, stop_fraction = 0.0, 0.0
    for x, lengths, labels in split.batches(batch_size):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            _, logits, stop_logit = model.readout(model.encode(x))
        loss_sum += dense_cross_entropy(logits, lengths, labels, reduction="sum").item()
        n_points += int(lengths.sum())
        preds = fraction_predictions(logits, lengths, fractions)
        correct += (preds == labels.unsqueeze(1)).sum(0)
        if stop_logit is not None:
            stop = stop_logit.float().gather(1, prefix_lengths(lengths, fractions) - 1) >= 0
            stop[:, -1] = True
            stop_index = stop.float().argmax(1)  # first stopping point
            stop_correct += (preds.gather(1, stop_index.unsqueeze(1)).squeeze(1) == labels).sum().item()
            stop_fraction += frac[stop_index].sum().item()
    acc = (correct / len(split)).tolist()
    result = {
        "loss": loss_sum / n_points,
        "acc_by_fraction": [round(a, 4) for a in acc],
        "mean_acc": sum(acc) / len(acc),
        "final_acc": acc[-1],
    }
    if model.stop_head is not None:
        result["stop_accuracy"] = stop_correct / len(split)
        result["stop_earliness"] = stop_fraction / len(split)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="QuickDraw Mamba 분류기 학습")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true", help="last.pt가 있으면 이어서 학습")
    parser.add_argument("--max-steps", type=int, default=None, help="동작 확인용: 이 step 수만 돌고 종료")
    parser.add_argument("--run-name", default=None, help="설정 파일의 run_name 덮어쓰기")
    parser.add_argument("--init", default=None, help="이 체크포인트의 가중치에서 시작 (미세조정)")
    parser.add_argument("--epochs", type=int, default=None, help="설정 파일의 epochs 덮어쓰기")
    parser.add_argument("--lr", type=float, default=None, help="설정 파일의 lr 덮어쓰기")
    parser.add_argument("--alpha", type=float, default=None, help="설정 파일의 ELECTS alpha 덮어쓰기")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.run_name:
        cfg["run_name"] = args.run_name
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    if args.lr:
        cfg["train"]["lr"] = args.lr
    if args.alpha is not None:
        cfg["train"]["elects"]["alpha"] = args.alpha
    tc = cfg["train"]
    elects = tc.get("elects")  # None means baseline (dense cross-entropy only)
    out = run_dir(cfg)
    log = Logger(out / "train.log")
    set_seed(cfg["seed"])
    device = torch.device("cuda")

    # ---- Data: put all of it on the GPU ----
    cache = build_cache(cfg["data"])
    meta = load_meta(cache)
    train = load_split(cache, "train").to(device)
    valid = load_split(cache, "valid").to(device)

    # ---- Model, optimizer, schedule ----
    model = build_model(cfg["model"], n_classes=len(meta["classes"])).to(device)
    if args.init:
        init = torch.load(args.init, map_location=device, weights_only=True)["model"]
        missing = model.load_state_dict(init, strict=False).missing_keys  # the stop head is newly initialized
        log(f"init: {args.init} 에서 가중치를 불러옴 (새로 초기화된 파라미터: {missing or '없음'})")
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    steps_per_epoch = len(train) // tc["batch_size"]
    total_steps = steps_per_epoch * tc["epochs"]

    def lr_scale(step: int) -> float:
        """Linear warmup followed by cosine decay."""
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
        log(f"resume: epoch {state['epoch']} / step {state['step']} 부터 이어서 학습")

    n_params = count_parameters(model)
    log(f"run={cfg['run_name']}  params={n_params:,}  gpu={torch.cuda.get_device_name(0)}")
    log(f"train={len(train):,}  valid={len(valid):,}  classes={len(meta['classes'])}  "
        f"batch={tc['batch_size']}  steps/epoch={steps_per_epoch}  epochs={tc['epochs']}")

    shuffle_rng = torch.Generator().manual_seed(cfg["seed"] + state["epoch"])
    stop_early = False

    for epoch in range(state["epoch"], tc["epochs"]):
        model.train()
        t_epoch = time.time()
        loss_window, t_window = 0.0, time.time()
        for i, (x, lengths, labels) in enumerate(
                train.batches(tc["batch_size"], shuffle=True, generator=shuffle_rng, drop_last=True)):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tc["amp"]):
                _, logits, stop_logit = model.readout(model.encode(x))
            loss = dense_cross_entropy(logits, lengths, labels)
            if elects:
                loss = loss + elects_loss(logits, stop_logit, lengths, labels,
                                          cfg["eval"]["fractions"], elects["alpha"],
                                          elects.get("fixed_stop_weights"))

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
        val = validate(model, valid, cfg["eval"]["fractions"], tc["eval_batch_size"], tc["amp"])
        state["val_seconds"] += time.time() - t_val
        state["epoch"] = epoch + 1
        state["history"].append({"epoch": epoch + 1, "train_seconds": round(train_seconds, 1), **val})
        log(f"epoch {epoch + 1} 완료 ({train_seconds / 60:.1f}분)  val_loss {val['loss']:.4f}  "
            f"val_acc@100% {val['final_acc']:.4f}  val_acc 평균(10~100%) {val['mean_acc']:.4f}"
            + (f"  정지 head: 정확도 {val['stop_accuracy']:.4f} / 조기성 {val['stop_earliness']:.3f}"
               if "stop_accuracy" in val else ""))

        weights = {"model": model.state_dict(), "config": cfg, "classes": meta["classes"],
                   "scale": meta["scale"], "epoch": epoch + 1, "val": val}
        if val["mean_acc"] > state["best"]:
            state["best"], state["best_epoch"] = val["mean_acc"], epoch + 1
            torch.save(weights, out / "best.pt")
        torch.save({**weights, "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "state": state}, last_path)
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
    }
    with open(out / "train_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log(f"학습 종료: 학습 시간 {summary['train_hours']:.2f}시간, "
        f"best epoch {summary['best_epoch']} (val 평균 정확도 {summary['best_val_mean_acc']:.4f})")


if __name__ == "__main__":
    main()
