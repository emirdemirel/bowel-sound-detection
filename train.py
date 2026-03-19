"""
Training script for bowel sound classification models.

Usage:
    python train.py                     # uses config.yaml defaults
    python train.py --config my.yaml    # custom config
    python train.py --model resnet      # override model type
    python train.py --resume path.pth   # resume from checkpoint
"""

import os
import time
import argparse
import yaml
import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import accuracy_score

from src.models import create_model, CNN_LSTM
from src.dataset import load_and_split_data, get_dataloaders
from src.metrics import safe_roc_auc_score, evaluate_model, print_evaluation_report


def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def save_checkpoint(model, optimizer, epoch, val_metric, model_type, checkpoint_dir):
    os.makedirs(checkpoint_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    path = os.path.join(checkpoint_dir, f"{model_type}_epoch{epoch}_{timestamp}.pth")
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_metric": val_metric,
        "model_type": model_type,
    }, path)
    return path


def load_checkpoint(path, model, optimizer=None):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt.get("epoch", 0), ckpt.get("val_metric", 0.0)


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    all_labels, all_preds, all_probs = [], [], []

    for inputs, labels, _ in tqdm(dataloader, desc="  Train", leave=False):
        inputs, labels = inputs.to(device), labels.to(device)

        if isinstance(model, CNN_LSTM):
            inputs = inputs.unsqueeze(1)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        probs = torch.softmax(outputs, dim=1)

        all_labels.append(labels.detach().cpu())
        all_preds.append(preds.detach().cpu())
        all_probs.append(probs.detach().cpu())

    epoch_loss = running_loss / len(dataloader.dataset)
    all_labels = torch.cat(all_labels).numpy()
    all_preds = torch.cat(all_preds).numpy()
    all_probs = torch.cat(all_probs).numpy()
    acc = accuracy_score(all_labels, all_preds)
    auc = safe_roc_auc_score(all_labels, all_probs)

    return epoch_loss, acc, auc


def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_labels, all_preds, all_probs = [], [], []

    with torch.no_grad():
        for inputs, labels, _ in tqdm(dataloader, desc="  Val", leave=False):
            inputs, labels = inputs.to(device), labels.to(device)

            if isinstance(model, CNN_LSTM):
                inputs = inputs.unsqueeze(1)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            probs = torch.softmax(outputs, dim=1)

            all_labels.append(labels.detach().cpu())
            all_preds.append(preds.detach().cpu())
            all_probs.append(probs.detach().cpu())

    epoch_loss = running_loss / len(dataloader.dataset)
    all_labels = torch.cat(all_labels).numpy()
    all_preds = torch.cat(all_preds).numpy()
    all_probs = torch.cat(all_probs).numpy()
    acc = accuracy_score(all_labels, all_preds)
    auc = safe_roc_auc_score(all_labels, all_probs)

    return epoch_loss, acc, auc


def main():
    parser = argparse.ArgumentParser(description="Train bowel sound classifier")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    parser.add_argument("--model", default=None, help="Override model type")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    config = load_config(args.config)
    model_type = args.model or config["model"]["type"]
    num_classes = config["model"]["num_classes"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # --- Data ---
    csv_path = config["data"]["segments_csv"]
    ratios = (
        config["splitting"]["train_ratio"],
        config["splitting"]["val_ratio"],
        config["splitting"]["test_ratio"],
    )
    train_df, val_df, test_df, label_encoder = load_and_split_data(csv_path, ratios)

    feature_cfg = config["features"]
    batch_size = config["training"]["batch_size"]
    dataloaders = get_dataloaders(train_df, val_df, test_df, feature_cfg, batch_size)

    # --- Model ---
    model = create_model(model_type, num_classes=num_classes)
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])

    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        start_epoch, best_metric = load_checkpoint(args.resume, model, optimizer)
        print(f"Resumed from epoch {start_epoch} (metric={best_metric:.4f})")

    # --- Training loop ---
    checkpoint_dir = config["training"]["checkpoint_dir"]
    num_epochs = config["training"]["num_epochs"]
    best_metric = 0.0
    best_weights = None

    print(f"\nTraining {model_type.upper()} for {num_epochs} epochs")
    print(f"  Features:   {feature_cfg['type']}")
    print(f"  Classes:    {num_classes} ({list(label_encoder.classes_)})")
    print(f"  Batch size: {batch_size}")
    print(f"  LR:         {config['training']['learning_rate']}")
    print("-" * 60)

    for epoch in range(start_epoch, start_epoch + num_epochs):
        print(f"\nEpoch {epoch + 1}/{start_epoch + num_epochs}")

        train_loss, train_acc, train_auc = train_one_epoch(
            model, dataloaders["train"], criterion, optimizer, device,
        )
        val_loss, val_acc, val_auc = validate(
            model, dataloaders["val"], criterion, device,
        )

        auc_str = f"{train_auc:.4f}" if train_auc else "N/A"
        val_auc_str = f"{val_auc:.4f}" if val_auc else "N/A"
        print(f"  Train -- loss: {train_loss:.4f}  acc: {train_acc:.4f}  auc: {auc_str}")
        print(f"  Val   -- loss: {val_loss:.4f}  acc: {val_acc:.4f}  auc: {val_auc_str}")

        current_metric = val_auc if val_auc is not None else val_acc

        if config["training"]["save_every_epoch"]:
            save_checkpoint(model, optimizer, epoch + 1, current_metric,
                            model_type, checkpoint_dir)

        if current_metric > best_metric:
            best_metric = current_metric
            best_weights = model.state_dict().copy()
            best_path = save_checkpoint(
                model, optimizer, epoch + 1, current_metric,
                f"{model_type}_best", checkpoint_dir,
            )
            print(f"  >> New best ({current_metric:.4f}) saved to {best_path}")

    # --- Final evaluation on test set ---
    if best_weights is not None:
        model.load_state_dict(best_weights)

    print("\n" + "=" * 60)
    print("FINAL TEST SET EVALUATION")
    print("=" * 60)
    labels, preds, probs = evaluate_model(model, dataloaders["test"], device)
    results = print_evaluation_report(labels, preds, probs, label_encoder)

    # Save final model with a predictable name (used by demo/server.py)
    final_payload = {
        "model_state_dict": model.state_dict(),
        "num_classes": num_classes,
        "model_type": model_type,
        "label_encoder_classes": list(label_encoder.classes_),
        "results": results,
    }
    final_path = os.path.join(checkpoint_dir, f"{model_type}_final.pth")
    torch.save(final_payload, final_path)

    # Also save as the stable name the demo config expects (e.g. resnet_best.pth)
    best_stable = os.path.join(checkpoint_dir, f"{model_type}_best.pth")
    torch.save(final_payload, best_stable)

    print(f"\nFinal model saved to {final_path}")
    print(f"Demo-ready checkpoint: {best_stable}")


if __name__ == "__main__":
    main()
