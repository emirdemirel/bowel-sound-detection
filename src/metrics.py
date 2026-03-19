"""
Evaluation metrics and model evaluation utilities.
"""

import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    classification_report,
)

from src.models import CNN_LSTM


def safe_roc_auc_score(labels, probs):
    """
    Compute ROC AUC with graceful handling of edge cases.

    Handles: single-class batches, class count mismatches, binary vs. multi-class.

    Returns:
        float or None if AUC cannot be computed.
    """
    try:
        unique = np.unique(labels)
        if len(unique) < 2:
            return None

        if probs.shape[1] == 2:
            return roc_auc_score(labels, probs[:, 1])

        return roc_auc_score(labels, probs, multi_class="ovr")

    except Exception:
        return None


def evaluate_model(model, dataloader, device):
    """
    Run the model on a dataloader and collect predictions.

    Returns:
        (labels, predictions, probabilities) as numpy arrays.
    """
    model.eval()
    all_labels, all_preds, all_probs = [], [], []

    with torch.no_grad():
        for inputs, labels, _ in tqdm(dataloader, desc="Evaluating"):
            inputs = inputs.to(device)
            labels = labels.to(device)

            if isinstance(model, CNN_LSTM):
                inputs = inputs.unsqueeze(1)

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            probs = torch.softmax(outputs, dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def print_evaluation_report(labels, preds, probs, label_encoder=None):
    """
    Print a formatted evaluation report with accuracy, F1, AUC, and confusion matrix.
    """
    accuracy = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="macro")
    auc = safe_roc_auc_score(labels, probs)
    cm = confusion_matrix(labels, preds)

    class_names = label_encoder.classes_ if label_encoder is not None else None

    print("=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  F1 (macro): {f1:.4f}")
    print(f"  AUC (OVR):  {auc:.4f}" if auc is not None else "  AUC: N/A")
    print(f"\nConfusion Matrix:\n{cm}")

    if class_names is not None:
        print(f"\nPer-class report:")
        print(classification_report(labels, preds, target_names=class_names))

        # Per-class AUC
        for i, name in enumerate(class_names):
            try:
                class_auc = roc_auc_score((labels == i).astype(int), probs[:, i])
                print(f"  AUC [{name}]: {class_auc:.4f}")
            except ValueError:
                print(f"  AUC [{name}]: N/A")

    print("=" * 50)
    return {"accuracy": accuracy, "f1": f1, "auc": auc}
