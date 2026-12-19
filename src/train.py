import argparse
import json
import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from dataset import DEFAULT_DATA_PATH, create_dataloaders
from model import ExoDetectNet, count_parameters


def set_seed(seed: int):
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(labels, probs, threshold: float = 0.5):
    preds = (probs >= threshold).astype(int)
    auc = float(roc_auc_score(labels, probs)) if len(np.unique(labels)) > 1 else 0.0
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "roc_auc": auc,
    }


def evaluate_epoch(model, loader, criterion, device, threshold: float = 0.5):
    """Run validation without updating weights and return loss, metrics, probs, and labels."""
    model.eval()
    total_loss = 0.0
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for g_view, l_view, phys, labels in loader:
            g_view = g_view.to(device)
            l_view = l_view.to(device)
            phys = phys.to(device)
            labels = labels.to(device)

            logits = model(g_view, l_view, phys)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)

            probs = torch.sigmoid(logits)
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.long().cpu().numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    avg_loss = total_loss / max(len(loader.dataset), 1)

    metrics = compute_metrics(all_labels, all_probs, threshold=threshold)
    metrics["loss"] = avg_loss
    return metrics, all_probs, all_labels


def find_best_threshold(labels, probs):
    """Select the threshold on the VALIDATION set that best balances Accuracy and F1."""
    best_thresh = 0.5
    best_score = -1.0
    best_metrics = None

    for t in np.arange(0.20, 0.86, 0.02):
        m = compute_metrics(labels, probs, threshold=float(t))
        combined = 0.5 * m["accuracy"] + 0.5 * m["f1"]
        if combined > best_score:
            best_score = combined
            best_thresh = float(t)
            best_metrics = m

    return best_thresh, best_metrics


def plot_history(history, save_path):
    """Plot training vs validation loss and validation AUC/F1 over epochs."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.plot(epochs, history["train_loss"], label="Train Loss")
    ax1.plot(epochs, history["val_loss"], label="Val Loss")
    ax1.set_title("Training vs Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCE Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["val_auc"], label="Val ROC-AUC", color="tab:purple")
    ax2.plot(epochs, history["val_f1"], label="Val F1 (@0.50)", color="tab:green")
    ax2.plot(epochs, history["val_accuracy"], label="Val Acc (@0.50)", linestyle="--")
    ax2.set_title("Validation Metrics")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score")
    ax2.set_ylim(0, 1.05)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Train Multimodal ExoDetectNet v2 from scratch.")
    parser.add_argument("--data-path", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=2e-2)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    train_loader, val_loader, test_loader, meta = create_dataloaders(
        data_path=args.data_path,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    model = ExoDetectNet(dropout=args.dropout).to(device)
    param_count = count_parameters(model)

    pos_weight = torch.tensor([meta["pos_weight"]], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    os.makedirs("checkpoints", exist_ok=True)
    best_ckpt_path = os.path.join("checkpoints", "best_model.pt")
    history_path = os.path.join("checkpoints", "training_history.json")
    plot_path = os.path.join("checkpoints", "training_curves.png")

    print("=" * 76)
    print(f"ExoDetect v2 Multimodal Training | Device: {device} | Params: {param_count:,}")
    print(
        f"Train: {len(train_loader.dataset)} ({meta['train_stars']} stars) | "
        f"Val: {len(val_loader.dataset)} ({meta['val_stars']} stars) | "
        f"Test: {len(test_loader.dataset)} ({meta['test_stars']} stars)"
    )
    print(
        f"Epochs: {args.epochs} | Batch: {args.batch_size} | LR: {args.lr} | "
        f"WD: {args.weight_decay} | pos_weight: {meta['pos_weight']:.2f}"
    )
    print("=" * 76)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_precision": [],
        "val_recall": [],
        "val_f1": [],
        "val_auc": [],
    }

    best_val_auc = -1.0
    best_val_loss = float("inf")
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen_samples = 0

        for g_view, l_view, phys, labels in train_loader:
            g_view = g_view.to(device)
            l_view = l_view.to(device)
            phys = phys.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(g_view, l_view, phys)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * labels.size(0)
            seen_samples += labels.size(0)

        scheduler.step()
        train_loss = running_loss / max(seen_samples, 1)
        val_metrics, _, _ = evaluate_epoch(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["val_precision"].append(val_metrics["precision"])
        history["val_recall"].append(val_metrics["recall"])
        history["val_f1"].append(val_metrics["f1"])
        history["val_auc"].append(val_metrics["roc_auc"])

        # Save best checkpoint by threshold-independent Val ROC-AUC (tie-break on Val Loss)
        is_best = (val_metrics["roc_auc"] > best_val_auc) or (
            abs(val_metrics["roc_auc"] - best_val_auc) < 1e-4 and val_metrics["loss"] < best_val_loss
        )
        saved_tag = ""
        if is_best:
            best_val_auc = val_metrics["roc_auc"]
            best_val_loss = val_metrics["loss"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": val_metrics,
                    "param_count": param_count,
                    "dropout": args.dropout,
                    "phys_mean": meta["phys_mean"],
                    "phys_std": meta["phys_std"],
                    "best_threshold": 0.50,
                    "seed": args.seed,
                },
                best_ckpt_path,
            )
            saved_tag = " *BEST*"

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.3f} | F1: {val_metrics['f1']:.3f} | "
            f"AUC: {val_metrics['roc_auc']:.3f}{saved_tag}"
        )

    # Tune decision threshold on the VALIDATION set using the best saved checkpoint
    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    _, val_probs, val_labels = evaluate_epoch(model, val_loader, criterion, device)
    best_thresh, tuned_val = find_best_threshold(val_labels, val_probs)

    best_ckpt["best_threshold"] = best_thresh
    best_ckpt["val_metrics_tuned"] = tuned_val
    torch.save(best_ckpt, best_ckpt_path)

    elapsed = time.time() - start_time
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    plot_history(history, plot_path)

    print("=" * 76)
    print(f"Training complete in {elapsed:.1f}s | Best Epoch: {best_ckpt['epoch']} | Best Val AUC: {best_val_auc:.3f}")
    print(
        f"Validation-Tuned Threshold: {best_thresh:.2f} -> "
        f"Val Acc: {tuned_val['accuracy']:.3f} | P: {tuned_val['precision']:.3f} | "
        f"R: {tuned_val['recall']:.3f} | F1: {tuned_val['f1']:.3f}"
    )
    print(f"Best checkpoint : {best_ckpt_path}")
    print(f"Training curves : {plot_path}")


if __name__ == "__main__":
    main()