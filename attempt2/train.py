"""
Training script for the ResNet-18 + Transformer gate detection model (Attempt 2).

Improvements:
  - ReduceLROnPlateau scheduler
  - Early stopping (patience=7)
  - Gradient clipping
  - Proper label normalization/denormalization
  - Logs training progress with timestamps
"""

import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model_resnet import GateResNetTransformer, GateRGBDDataset, LABEL_SCALE


def run_epoch(model, loader, device, optimizer=None):
    """One pass over the dataloader. Trains if optimizer given, else evaluates."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    criterion = nn.MSELoss()

    total_loss = 0.0
    n_samples = 0
    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            preds = model(images)
            loss = criterion(preds, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            n_samples += images.size(0)

    return total_loss / n_samples


def train(
    train_csv="dataset/train_labels.csv",
    val_csv="dataset/val_labels.csv",
    images_dir="dataset/images",
    epochs=40,
    batch_size=16,
    lr=3e-4,
    device=None,
    checkpoint_path="best_model_v2.pt",
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_ds = GateRGBDDataset(train_csv, images_dir)
    val_ds = GateRGBDDataset(val_csv, images_dir)
    print(f"Train: {len(train_ds)} samples | Val: {len(val_ds)} samples")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = GateResNetTransformer().to(device)

    # Count trainable vs frozen parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,} | Trainable: {trainable_params:,} | Frozen: {total_params - trainable_params:,}")

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=1e-3,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, verbose=True,
    )

    best_val_loss = float("inf")
    patience_counter = 0
    patience_limit = 7

    print(f"\n{'epoch':>6} | {'train_mse':>10} | {'val_mse':>10} | {'val_m':>8} | {'lr':>10} | {'time':>6}")
    print("-" * 65)

    for epoch in range(epochs):
        t0 = time.time()

        train_loss = run_epoch(model, train_loader, device, optimizer=optimizer)
        val_loss = run_epoch(model, val_loader, device, optimizer=None)

        # Convert val MSE (in normalized space) back to meters for interpretability
        # val_loss is mean((pred_norm - label_norm)^2), so RMSE in meters ≈ sqrt(val_loss) * LABEL_SCALE
        val_rmse_meters = (val_loss ** 0.5) * LABEL_SCALE

        current_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), checkpoint_path)
            marker = " ✓"
            patience_counter = 0
        else:
            patience_counter += 1

        print(f"{epoch+1:>6} | {train_loss:>10.5f} | {val_loss:>10.5f} | {val_rmse_meters:>7.3f}m | {current_lr:>10.6f} | {elapsed:>5.1f}s{marker}")

        scheduler.step(val_loss)

        if patience_counter >= patience_limit:
            print(f"\nEarly stopping at epoch {epoch+1} (no improvement for {patience_limit} epochs)")
            break

    # Reload best checkpoint
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    print(f"\nBest val MSE: {best_val_loss:.5f} (RMSE ≈ {(best_val_loss**0.5)*LABEL_SCALE:.3f}m)")
    print(f"Checkpoint saved: {checkpoint_path}")

    return model


def evaluate_on_test(
    model,
    test_csv="dataset/test_labels.csv",
    images_dir="dataset/images",
    batch_size=16,
    device=None,
):
    """Run once on the held-out test set after training is complete."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    test_ds = GateRGBDDataset(test_csv, images_dir)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    test_loss = run_epoch(model.to(device), test_loader, device, optimizer=None)
    test_rmse = (test_loss ** 0.5) * LABEL_SCALE
    print(f"test_mse={test_loss:.5f}  test_rmse={test_rmse:.3f}m  (n={len(test_ds)})")
    return test_loss


if __name__ == "__main__":
    model = train()
    evaluate_on_test(model)
