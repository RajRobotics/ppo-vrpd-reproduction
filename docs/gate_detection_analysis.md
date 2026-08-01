# 🎯 Gate Detection: What's Wrong & What To Do Differently

## The Smoking Gun: Catastrophic Overfitting

```
epoch 16/20  train_mse=0.26686  val_mse=0.81605
epoch 17/20  train_mse=0.25350  val_mse=3.44248   ← val explodes 4x in ONE epoch
epoch 18/20  train_mse=0.23705  val_mse=3.54302
epoch 19/20  train_mse=0.21792  val_mse=3.74528
epoch 20/20  train_mse=0.19976  val_mse=4.00218   ← train keeps dropping, val keeps climbing
```

Train loss goes down smoothly while val loss rockets up. The model is **memorizing** the 2,400 training samples instead of learning general features. Your best checkpoint was saved at epoch 16 (val_mse=0.82), but even that is mediocre.

---

## Problem-by-Problem Breakdown

### 1. Depth-Only Input Is Fundamentally Ambiguous

Your datagen captures **only depth** images (`capture_depth` → grayscale), but depth maps have a critical weakness: **a gate 3m away and a wall 3m away produce identical depth values**. The model has no way to distinguish "gate frame edge" from "random background object at the same distance."

> [!IMPORTANT]
> RGB gives you **texture, color, and edge contrast** that separates the gate from everything else. Depth gives you **distance**. You need both.

**What to do:** Capture 4-channel images (RGB + Depth) per view. PyBullet's `getCameraImage()` already returns both — you're just throwing away the RGB.

```diff
- depth_buffer = np.reshape(img[3], (height, width))
- # ... only return depth
+ rgb = np.reshape(img[2], (height, width, 4))[:, :, :3]  # RGB, drop alpha
+ depth_buffer = np.reshape(img[3], (height, width))
+ # return both as a 4-channel (H, W, 4) array: [R, G, B, Depth]
```

Then update `CNNEncoder` to accept `in_channels=4` instead of `in_channels=1`.

---

### 2. Too Few Samples for the Model Size

| What | Value |
|------|-------|
| Training samples | 2,400 (80% of 3,000) |
| Model parameters | ~1.5M (4-layer CNN + 2-layer Transformer + MLP head) |
| Parameters-per-sample ratio | ~625:1 |

A good rule of thumb for CNNs trained from scratch is **at least 10–50 samples per parameter** for the layers that matter. You have 625 parameters per sample — that's a recipe for memorization.

**What to do:**
- **Quick fix:** Generate **10,000–20,000** samples instead of 3,000. Set `USE_GUI = False` for headless generation (10x faster).
- **Better fix:** Add data augmentation (random brightness jitter, small random crops, horizontal flips with label adjustment).

---

### 3. No Regularization

The training loop in [gate_cnn_transformer_model.py](file:///f:/Workspace/Working/360drone/tejas_cnn/gate_cnn_transformer_model.py#L208-L242) has:
- ✅ `weight_decay=1e-4` (mild L2 regularization)
- ❌ No dropout in the CNN backbone (only `dropout=0.1` inside the Transformer layer)
- ❌ No learning rate schedule
- ❌ No data augmentation
- ❌ No early stopping (you train all 20 epochs, just save the best checkpoint)

**What to do:**
```python
# Add a scheduler — ReduceLROnPlateau is ideal here:
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=3
)
# After each epoch:
scheduler.step(val_loss)

# Add early stopping — if val hasn't improved in 5 epochs, stop:
patience_counter = 0
for epoch in range(epochs):
    ...
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= 5:
            print("Early stopping!")
            break
```

Also increase Transformer dropout from 0.1 to **0.2–0.3** and add `nn.Dropout(0.3)` after the CNN's `AdaptiveAvgPool2d`.

---

### 4. Label Space Is Unbounded & Not Normalized

Your labels are raw XYZ coordinates in meters, ranging roughly from **-5.5 to +5.5** (plate at ±5 in X, ±3 in Y, gate corners at ±0.5 offset). MSE loss on raw meters means:
- A gate 5m to the right contributes 25x more loss than a gate 1m away
- The model is biased toward learning "big" positions and ignoring fine-grained accuracy for nearby gates

**What to do:** Normalize labels to roughly [-1, 1]:
```python
# In dataset __getitem__:
label = label / 6.0  # divide by max expected range

# In inference, multiply predictions back:
pred_meters = model(x) * 6.0
```

Or use `nn.Sigmoid()` on the output and scale/shift to your known range.

---

### 5. The Camera Setup Has a Blind Spot Problem

From [gate_pybullet_datagen.py](file:///f:/Workspace/Working/360drone/tejas_cnn/gate_pybullet_datagen.py#L46-L51):
```python
camera_directions = {
    "left":  [0, 1, 0],
    "front": [1, 0, 0],
    "right": [0, -1, 0],
    "back":  [-1, 0, 0],
}
```
Each camera has a 90° FOV. The gate is fixed at origin. But the plate spawns at `x ∈ [-5, 5], y ∈ [-3, 3]`. 

When the plate is at `(-5, 0, 0)`, the gate is at `(+5, 0, 0)` relative to it — that's **directly in front** of the `front` camera at 5m distance. Good.

But when the plate is at `(0, -3, 0)`, the gate is at `(0, +3, 0)` relative — that's in the **left** camera's view. And when the plate is at `(3, 3, 0)`, the gate is at `(-3, -3, 0)` relative — it's between **back** and **right**, possibly split across two views or at the edge of one.

> [!WARNING]
> For many spawn positions, the gate appears as a tiny blob at the extreme edge of one camera, or split across two cameras, or barely visible at all. These are the samples where the model fails hardest (your 90th percentile errors of 1.6m).

**What to do:** Either:
- Reduce spawn range so the gate is always prominently visible (e.g., x ∈ [-3, 3], y ∈ [-2, 2])
- Or add a **gate-visibility filter** — skip samples where the gate subtends fewer than N pixels in all views

---

### 6. Resolution Mismatch

The datagen function signature says `width=1024, height=1024` but the docstring says "default resolution dropped from 1024 to 224." The CNN uses `AdaptiveAvgPool2d(1)`, so it will accept any resolution — but if the input is 512×512, that's a lot of unnecessary computation for a gate that might only be 10–20 pixels wide at 5m distance.

**What to do:** Use **256×256** as a sweet spot. Larger wastes GPU memory; smaller loses the gate at long range.

---

## Recommended Architecture (If Starting Fresh)

Instead of the current depth-only Transformer approach, here's what works well for this exact problem:

```
┌─────────────────────────────────────────────┐
│  4 cameras × RGBD (4 channels each)         │
│  Resolution: 256×256                        │
└──────────────┬──────────────────────────────┘
               │
    ┌──────────▼──────────┐
    │  Shared ResNet-18    │  ← Use torchvision pretrained on ImageNet,
    │  (modify first conv  │    replace conv1 to accept 4 channels,
    │   for 4-ch input)    │    freeze early layers
    └──────────┬──────────┘
               │  4 × 512-dim feature vectors
    ┌──────────▼──────────┐
    │  View Embeddings +   │
    │  2-layer Transformer │
    │  (dropout=0.3)       │
    └──────────┬──────────┘
               │  CLS token → 512-dim
    ┌──────────▼──────────┐
    │  MLP Head            │
    │  512 → 256 → 12     │
    │  (with dropout)      │
    └──────────┬──────────┘
               │
         12 values (4 corners × xyz)
```

> [!TIP]
> Using a **pretrained backbone** (even ImageNet, which has nothing to do with drones) gives you edge/texture detectors for free in the early layers. This alone can cut your required training data by 10x.

---

## Priority Action List

| Priority | Change | Expected Impact |
|----------|--------|-----------------|
| 🔴 **P0** | Add RGB channels alongside depth (4-ch input) | Huge — gives the model actual visual features to find the gate |
| 🔴 **P0** | Generate 15,000+ samples (headless) | Huge — fixes the memorization problem |
| 🟡 **P1** | Normalize labels to [-1, 1] | Medium — stabilizes training, prevents large-distance bias |
| 🟡 **P1** | Add LR scheduler + early stopping | Medium — prevents the epoch 17 explosion |
| 🟡 **P1** | Increase dropout to 0.3 everywhere | Medium — direct regularization |
| 🟢 **P2** | Use pretrained ResNet-18 backbone | Large — but requires more code changes |
| 🟢 **P2** | Add data augmentation (brightness, crop, flip) | Medium — free extra data diversity |
| 🟢 **P2** | Reduce spawn range or filter tiny-gate samples | Medium — removes impossible-to-learn edge cases |

With P0 + P1 changes alone, I'd expect center error to drop from **0.8m → 0.1–0.2m**, which is enough for a drone to reliably aim through a 1m gate.
