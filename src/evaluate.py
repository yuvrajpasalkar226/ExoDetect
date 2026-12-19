import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from dataset import DEFAULT_DATA_PATH, create_dataloaders
from model import ExoDetectNet


def plot_confusion_matrix(cm, save_path):
    """Save a clean annotated 2x2 confusion matrix image."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)

    labels = ["False Positive (0)", "Confirmed Planet (1)"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True NASA Label")
    ax.set_title("ExoDetect v2 — Unseen Test Set Confusion Matrix")

    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=14, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate ExoDetectNet v2 on the unseen Test Set.")
    parser.add_argument("--data-path", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--checkpoint", type=str, default=os.path.join("checkpoints", "best_model.pt"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=None, help="Override validation-tuned threshold.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, _, test_loader, meta = create_dataloaders(
        data_path=args.data_path,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}. Run src/train.py first.")

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    threshold = args.threshold if args.threshold is not None else float(checkpoint.get("best_threshold", 0.5))
    dropout = float(checkpoint.get("dropout", 0.25))

    model = ExoDetectNet(dropout=dropout).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_probs = []
    all_labels = []

    with torch.no_grad():
        for g_view, l_view, phys, labels in test_loader:
            g_view = g_view.to(device)
            l_view = l_view.to(device)
            phys = phys.to(device)
            logits = model(g_view, l_view, phys)
            probs = torch.sigmoid(logits)

            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.long().numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    all_preds = (all_probs >= threshold).astype(int)

    acc = float(accuracy_score(all_labels, all_preds))
    prec = float(precision_score(all_labels, all_preds, zero_division=0))
    rec = float(recall_score(all_labels, all_preds, zero_division=0))
    f1 = float(f1_score(all_labels, all_preds, zero_division=0))
    auc = float(roc_auc_score(all_labels, all_probs)) if len(np.unique(all_labels)) > 1 else 0.0
    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    print("=" * 70)
    print(f"ExoDetect v2 Test Evaluation (Checkpoint Epoch {checkpoint.get('epoch', '?')})")
    print(f"Test Signals : {len(all_labels)} | Unique Unseen Stars : {meta['test_stars']}")
    print(f"Threshold    : {threshold:.2f} (tuned on Validation Set)")
    print("=" * 70)
    print(f"Accuracy     : {acc:.3f} ({acc * 100:.1f}%)")
    print(f"Precision    : {prec:.3f}")
    print(f"Recall       : {rec:.3f}")
    print(f"F1 Score     : {f1:.3f}")
    print(f"ROC-AUC      : {auc:.3f}")
    print("-" * 70)
    print("Confusion Matrix:")
    print(f"  True Negatives  (Correct False Positives) : {tn}")
    print(f"  False Positives (False Alarms)            : {fp}")
    print(f"  False Negatives (Missed Planets)          : {fn}")
    print(f"  True Positives  (Caught Planets)          : {tp}")
    print("=" * 70)

    test_idx = meta["test_idx"]
    kepids = meta["kepids"][test_idx]
    kepoi_names = meta["kepoi_names"][test_idx]

    false_positives = []
    false_negatives = []
    for i in range(len(all_labels)):
        if all_labels[i] == 0 and all_preds[i] == 1:
            false_positives.append((str(kepoi_names[i]), int(kepids[i]), float(all_probs[i])))
        elif all_labels[i] == 1 and all_preds[i] == 0:
            false_negatives.append((str(kepoi_names[i]), int(kepids[i]), float(all_probs[i])))

    print(f"\nFalse-Positive Analysis ({len(false_positives)} false alarms):")
    for name, kid, p in sorted(false_positives, key=lambda x: -x[2])[:10]:
        print(f"  {name:10s} (KIC {kid}) | Model Prob: {p:.3f} | True: FALSE POSITIVE")

    print(f"\nFalse-Negative Analysis ({len(false_negatives)} missed planets):")
    for name, kid, p in sorted(false_negatives, key=lambda x: x[2])[:10]:
        print(f"  {name:10s} (KIC {kid}) | Model Prob: {p:.3f} | True: CONFIRMED PLANET")

    cm_path = os.path.join("checkpoints", "confusion_matrix.png")
    json_path = os.path.join("checkpoints", "test_evaluation.json")
    plot_confusion_matrix(cm, cm_path)

    results = {
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "test_signals": int(len(all_labels)),
        "test_unique_stars": int(meta["test_stars"]),
        "threshold": threshold,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": auc,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved confusion matrix plot to : {cm_path}")
    print(f"Saved evaluation summary to    : {json_path}")


if __name__ == "__main__":
    main()