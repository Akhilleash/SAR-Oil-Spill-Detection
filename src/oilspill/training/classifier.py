"""Train the ResNet-50 oil / no-oil patch classifier.

One epoch = one pass over the training split, then one pass over the
validation split. After every epoch:

* the epoch's numbers are appended to ``history.json``;
* a resumable checkpoint (model, optimiser, scheduler, AMP scaler, RNG state)
  is written to ``checkpoints/`` (the last two are kept);
* if validation macro F1 (mean of the oil and no-oil F1) improved, the
  weights are saved as ``best_model.pt``: the file used for evaluation and
  prediction. Macro F1 is used rather than oil F1 alone because a model that
  calls everything "oil" already scores 0.54 oil F1 on this data.

Training stops after ``epochs`` epochs or when validation macro F1 has not improved
for ``early_stopping_patience`` epochs. The test split is never loaded here.
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from oilspill.data.patches import CLASSES, IMAGENET_MEAN, IMAGENET_STD, Patch, PatchDataset, build_transform
from oilspill.evaluation.classification import classification_report
from oilspill.models.classification.resnet import PRETRAINED_WEIGHTS, build_resnet50
from oilspill.training.checkpoint import (
    CheckpointMeta,
    ExpectedRun,
    checkpoint_name,
    list_checkpoints,
    load_latest_checkpoint,
    save_checkpoint,
)
from oilspill.utils.seed import seed_everything

KEEP_CHECKPOINTS = 2


def git_commit() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def balanced_subset(patches: list[Patch], n: int, seed: int) -> list[Patch]:
    """At most ``n`` patches, half of each class, chosen with a fixed seed (smoke tests)."""
    rng = random.Random(seed)
    out: list[Patch] = []
    for label in range(len(CLASSES)):
        same = [p for p in patches if p.label == label]
        rng.shuffle(same)
        out += same[: n // len(CLASSES)]
    return sorted(out, key=lambda p: p.sample_id)


def make_loader(patches: list[Patch], image_size: int, train: bool, batch_size: int, num_workers: int,
                seed: int, pin_memory: bool):
    import torch
    from torch.utils.data import DataLoader

    def seed_worker(worker_id: int) -> None:  # numpy/random in each worker
        s = torch.initial_seed() % 2**32
        np.random.seed(s)
        random.seed(s)

    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        PatchDataset(patches, build_transform(image_size, train=train)),
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=g,
        persistent_workers=num_workers > 0,
    )


def run_model(model, loader, device, amp: bool, criterion=None, tta: bool = False) -> dict[str, Any]:
    """Run the model over a loader without training.

    Returns true labels, predicted labels, P(oil) per sample and the mean
    loss (cross-entropy of the predicted probabilities; computed only if
    ``criterion`` is given). With ``tta=True`` each prediction is the average
    over 8 flipped/rotated views (see :func:`predict_proba`).
    """
    import torch

    from oilspill.inference.classifier import predict_proba

    model.eval()
    labels: list[int] = []
    preds: list[int] = []
    p_oil: list[float] = []
    loss_sum = 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            prob = predict_proba(model, x, tta=tta, amp=amp)
            if criterion is not None:
                nll = -torch.log(prob.gather(1, y[:, None]).clamp_min(1e-12)).mean()
                loss_sum += float(nll) * len(y)
            labels += y.tolist()
            preds += prob.argmax(dim=1).tolist()
            p_oil += prob[:, 1].tolist()
    return {"labels": labels, "preds": preds, "p_oil": p_oil,
            "loss": loss_sum / max(len(labels), 1)}


def config_signature(cfg: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def train_classifier(
    cfg: dict[str, Any],
    splits: dict[str, list[Patch]],
    out_dir: str | Path,
    data_fingerprint: str,
    resume: bool = True,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Train on ``splits['train']``, select on ``splits['val']``. Returns a summary."""
    import torch
    import torch.nn as nn

    out_dir = Path(out_dir)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    tc, dc = cfg["train"], cfg["data"]
    seed = int(tc["seed"])
    seed_everything(seed, deterministic=bool(tc.get("deterministic", True)))

    device = torch.device(tc.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = bool(tc.get("amp", True)) and device.type == "cuda"
    log(f"device={device} amp={amp}" + (f" gpu={torch.cuda.get_device_name(0)}" if device.type == "cuda" else ""))

    size, bs, nw = int(dc["image_size"]), int(tc["batch_size"]), int(tc.get("num_workers", 2))
    pin = device.type == "cuda"
    train_loader = make_loader(splits["train"], size, True, bs, nw, seed, pin)
    val_loader = make_loader(splits["val"], size, False, bs, nw, seed, pin)

    model = build_resnet50(len(CLASSES), pretrained=bool(cfg["model"].get("pretrained", True))).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tc["lr"]), weight_decay=float(tc["weight_decay"]))
    epochs = int(tc["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    run = ExpectedRun(job_id=str(cfg.get("experiment", "classifier")), commit=git_commit(),
                      config_sha256=config_signature(cfg), data_fingerprint=data_fingerprint)
    history_path = out_dir / "history.json"
    history: list[dict[str, Any]] = []
    start_epoch, global_step = 1, 0
    if resume and list_checkpoints(ckpt_dir):
        found = load_latest_checkpoint(ckpt_dir, model=model, optimizer=optimizer, expected=run,
                                       scheduler=scheduler, scaler=scaler, map_location=device, log=log)
        if found:
            path, meta = found
            start_epoch, global_step = meta.epoch + 1, meta.global_step
            if history_path.exists():
                history = [h for h in json.loads(history_path.read_text())["epochs"] if h["epoch"] <= meta.epoch]
            log(f"resumed from {path.name}: continuing at epoch {start_epoch}")

    def best_key(h: dict[str, Any]) -> tuple[float, float]:
        return (h["val_macro_f1"], -h["val_loss"])  # higher macro F1 first, then lower loss

    best = max(history, key=best_key) if history else None
    patience = int(tc.get("early_stopping_patience", 0)) or epochs
    stopped_early = False

    for epoch in range(start_epoch, epochs + 1):
        if best is not None and epoch - 1 - best["epoch"] >= patience:
            stopped_early = True
            log(f"early stopping: no val macro F1 improvement for {patience} epochs")
            break
        t0 = time.time()
        model.train()
        loss_sum, correct, seen = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(x)
                loss = criterion(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            global_step += 1
            loss_sum += float(loss.detach()) * len(y)
            correct += int((logits.argmax(dim=1) == y).sum())
            seen += len(y)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        val = run_model(model, val_loader, device, amp, criterion)
        rep = classification_report(val["labels"], val["preds"], CLASSES, val["p_oil"])
        h = {
            "epoch": epoch,
            "train_loss": loss_sum / seen,
            "train_acc": correct / seen,
            "val_loss": val["loss"],
            "val_acc": rep["accuracy"],
            "val_precision_oil": rep["per_class"]["oil"]["precision"],
            "val_recall_oil": rep["per_class"]["oil"]["recall"],
            "val_f1_oil": rep["per_class"]["oil"]["f1"],
            "val_macro_f1": rep["macro_f1"],
            "val_roc_auc": rep.get("roc_auc"),
            "lr": lr,
            "seconds": round(time.time() - t0, 1),
        }
        if device.type == "cuda":
            h["max_gpu_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        history.append(h)
        improved = best is None or best_key(h) > best_key(best)
        if improved:
            best = h
            torch.save({
                "model": model.state_dict(),
                "meta": {
                    "classes": list(CLASSES),
                    "architecture": "resnet50",
                    "pretrained_weights": PRETRAINED_WEIGHTS if cfg["model"].get("pretrained", True) else "none",
                    "image_size": size,
                    "mean": list(IMAGENET_MEAN),
                    "std": list(IMAGENET_STD),
                    "epoch": epoch,
                    "val_macro_f1": h["val_macro_f1"],
                    "val_f1_oil": h["val_f1_oil"],
                    "val_loss": h["val_loss"],
                    "commit": run.commit,
                    "data_fingerprint": data_fingerprint,
                },
            }, out_dir / "best_model.pt")
        save_checkpoint(ckpt_dir / checkpoint_name(epoch), model=model, optimizer=optimizer,
                        scheduler=scheduler, scaler=scaler,
                        meta=CheckpointMeta(run.job_id, run.commit, run.config_sha256, run.data_fingerprint,
                                            epoch, global_step))
        for old in list_checkpoints(ckpt_dir)[:-KEEP_CHECKPOINTS]:
            old.unlink()
        history_path.write_text(json.dumps({"best_epoch": best["epoch"], "epochs": history}, indent=2) + "\n")
        log(
            f"epoch {epoch:2d}/{epochs}  train loss {h['train_loss']:.4f} acc {h['train_acc']:.3f}  |  "
            f"val loss {h['val_loss']:.4f} acc {h['val_acc']:.3f} F1(oil) {h['val_f1_oil']:.3f} "
            f"macroF1 {h['val_macro_f1']:.3f}  "
            f"{h['seconds']:.0f}s{'  *best*' if improved else ''}"
        )

    return {"best_epoch": best["epoch"] if best else None, "best": best, "epochs_run": len(history),
            "stopped_early": stopped_early, "device": str(device)}
