# =========================================================================
# File: train_neural_ode_relu_clean.py
#
# Purpose:
#   Train the ReLU-activated clean (i.e. non-adversarially-trained) neural ODE
#   plankton classifier used in the TNODEV verification case study.
#
# Description:
#   Downloads the PyOPIA SilCam particle database, builds a 7-class ReLU
#   neural ODE and trains it for 300 epochs (SGD + cosine schedule, seed 42).
#   Pre-ODE Conv(3->2)-BN-Act-Conv(2->2,s=2)-BN-Act-Flatten (8x8x3 -> 32), ODE dx/dt = W2*Act(W1 x + b1)+b2 (bottleneck 8, dopri5, tol 1e-3), Post-ODE FC(32->64)-Act-FC(64->7).
#   The trained network is then exported to MATLAB .mat files so the TNODEV
#   toolbox can verify the exact weights that were trained.
#
# Outputs:
#   odenet_relu_clean_full.pth        - weights + config + full training history
#   best_odenet_relu_clean.pth        - best-epoch state_dict
#   checkpoint_relu_clean_epoch_N.pth - periodic checkpoints (every 50 epochs)
#   odenet_relu_clean_weights.mat     - network weights for MATLAB / TNODEV
#   copepod_test_images_relu_clean.mat - 20 correctly-classified copepod images
#   confusion_matrix_relu_clean.png   - validation confusion matrix
#   training_curves_relu_clean.png    - combined training curves
#
# Author:
#   Abdelrahman Sayed Sayed   <abdelrahman.ibrahim -AT- univ-eiffel.fr>
#
# License: CC BY-NC-SA 4.0
# =========================================================================

# ------------- BEGIN CODE --------------

import os
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
import sklearn.metrics
import scipy.io as sio

from torchdiffeq import odeint, odeint_adjoint

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# ═══════════════════════════════════════════════════════════════════════════
#  Configuration — tiny verification model
# ═══════════════════════════════════════════════════════════════════════════
IMG_SIZE = 8           # small input for tractable verification
N_FILTERS = 2           # minimal filters → state_dim = 2 × 4 × 4 = 32
BOTTLENECK_DIM = 8     # FC bottleneck in ODE dynamics (like MNIST's 10)
NUM_EPOCHS = 300        # more epochs since model is small
LEARNING_RATE = 0.01    # gentler LR for small model stability
BATCH_SIZE = 128        # small images = can use bigger batches
ODE_TOL = 1e-3
USE_ADJOINT = True
SOLVER = "dopri5"

# Derived
SPATIAL_AFTER_DOWNSAMPLE = IMG_SIZE // 2  # 4
ODE_STATE_DIM = N_FILTERS * SPATIAL_AFTER_DOWNSAMPLE * SPATIAL_AFTER_DOWNSAMPLE  # 32

print(f"\n--- Tiny Verification Model Config ---")
print(f"Image size:     {IMG_SIZE}×{IMG_SIZE}")
print(f"Filters:        {N_FILTERS}")
print(f"ODE state dim:  {ODE_STATE_DIM}")
print(f"Bottleneck dim: {BOTTLENECK_DIM}")
print(f"ODE dynamics:   dx/dt = W2 * ReLU(W1*x + b1) + b2")
print(f"                W1: {BOTTLENECK_DIM}×{ODE_STATE_DIM}")
print(f"                W2: {ODE_STATE_DIM}×{BOTTLENECK_DIM}")


# ═══════════════════════════════════════════════════════════════════════════
#  1. Download database
# ═══════════════════════════════════════════════════════════════════════════
print("\n--- Downloading PyOPIA particle database ---")
import pyopia.exampledata

db_path = pyopia.exampledata.get_classifier_database_from_pysilcam_blob(
    download_directory="silcam_classification_database"
)

CLASS_LABELS = ["bubble", "copepod", "diatom_chain",
                "faecal_pellets", "oil", "oily_gas", "other"]
NUM_CLASSES = len(CLASS_LABELS)
COPEPOD_IDX = CLASS_LABELS.index("copepod")

all_image_paths = []
all_labels = []
for idx, cl in enumerate(CLASS_LABELS):
    paths = sorted(list(pathlib.Path(db_path, cl).glob("*.tiff")))
    all_image_paths.extend(paths)
    all_labels.extend([idx] * len(paths))
    print(f"  {cl}: {len(paths)} images")
print(f"Total: {len(all_image_paths)}")


# ═══════════════════════════════════════════════════════════════════════════
#  2. Dataset
# ═══════════════════════════════════════════════════════════════════════════
train_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
])

val_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])


class ParticleDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = plt.imread(str(self.image_paths[idx]))
        if img.dtype in (np.float32, np.float64):
            img = (img * 255).clip(0, 255).astype(np.uint8)
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        elif img.shape[-1] == 4:
            img = img[..., :3]
        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)
        return img, self.labels[idx]


train_paths, val_paths, train_labels, val_labels = train_test_split(
    all_image_paths, all_labels, test_size=0.2,
    stratify=all_labels, random_state=SEED
)

train_ds = ParticleDataset(train_paths, train_labels, transform=train_transform)
val_ds = ParticleDataset(val_paths, val_labels, transform=val_transform)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=2, pin_memory=True, drop_last=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=2, pin_memory=True)

print(f"Train: {len(train_ds)}  |  Val: {len(val_ds)}")


# ═══════════════════════════════════════════════════════════════════════════
#  3. Model — Tiny verification-friendly architecture
# ═══════════════════════════════════════════════════════════════════════════

class ODEFuncFC(nn.Module):
    """FC-based ODE dynamics: dx/dt = W2 * ReLU(W1*x + b1) + b2

    This is the SAME structure as the MNIST example in NNV.
    Maps directly to System_description.m case 19.
    The bottleneck keeps the nonlinearity low-dimensional.
    """

    def __init__(self, state_dim, bottleneck_dim):
        super().__init__()
        self._num_evals = 0
        self.fc1 = nn.Linear(state_dim, bottleneck_dim)       # W1: bottleneck × state
        self.fc2 = nn.Linear(bottleneck_dim, state_dim)       # W2: state × bottleneck

    def forward(self, t, x):
        self._num_evals += 1
        h = F.relu(self.fc1(x))    # ReLU on bottleneck_dim neurons only
        return self.fc2(h)          # back to state_dim


class ODEBlock(nn.Module):
    def __init__(self, odefunc, solver="dopri5", rtol=1e-3, atol=1e-3,
                 use_adjoint=False):
        super().__init__()
        self.odefunc = odefunc
        self.solver = solver
        self.rtol = rtol
        self.atol = atol
        self.use_adjoint = use_adjoint
        self.register_buffer(
            "integration_time",
            torch.tensor([0.0, 1.0], dtype=torch.float32),
        )

    def forward(self, x):
        solve_fn = odeint_adjoint if self.use_adjoint else odeint
        out = solve_fn(
            self.odefunc, x, self.integration_time,
            method=self.solver, rtol=self.rtol, atol=self.atol,
        )
        return out[-1]


class TinyODEnet(nn.Module):
    """Tiny Neural ODE for verification.

    Structure mirrors the MNIST example (odecnn_mnist_tiny):
      Pre-ODE:  Conv → BN → ReLU → Conv(s=2) → BN → ReLU → Flatten
      ODE:      FC bottleneck dynamics (case 19 in System_description.m)
      Post-ODE: FC → ReLU → FC
    """

    def __init__(self, in_channels=3, n_filters=4, state_dim=256,
                 bottleneck_dim=16, num_classes=7, solver="dopri5",
                 tol=1e-3, use_adjoint=False):
        super().__init__()
        self.state_dim = state_dim

        # ── Pre-ODE: Conv layers (will be handled by NNV in MATLAB) ──
        self.pre_conv1 = nn.Conv2d(in_channels, n_filters, 3, stride=1,
                                   padding=1, bias=True)
        self.pre_bn1 = nn.BatchNorm2d(n_filters)
        # ReLU (no params)

        self.pre_conv2 = nn.Conv2d(n_filters, n_filters, 3, stride=2,
                                   padding=1, bias=True)
        self.pre_bn2 = nn.BatchNorm2d(n_filters)
        # ReLU (no params)
        # Flatten (no params)

        # ── ODE: FC bottleneck dynamics (will be handled by TNODEV) ──
        self.ode_block = ODEBlock(
            odefunc=ODEFuncFC(state_dim, bottleneck_dim),
            solver=solver, rtol=tol, atol=tol,
            use_adjoint=use_adjoint,
        )

        # ── Post-ODE: FC classifier (will be handled by NNV) ──
        self.post_fc1 = nn.Linear(state_dim, 64)
        # ReLU (no params)
        self.post_fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        # Pre-ODE
        x = F.relu(self.pre_bn1(self.pre_conv1(x)))   # [B, 2, 8, 8]
        x = F.relu(self.pre_bn2(self.pre_conv2(x)))   # [B, 2, 4, 4]
        x = x.flatten(1)                               # [B, 32]

        # ODE
        x = self.ode_block(x)                           # [B, 32]

        # Post-ODE
        x = F.relu(self.post_fc1(x))                   # [B, 64]
        x = self.post_fc2(x)                            # [B, 7]
        return x


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ═══════════════════════════════════════════════════════════════════════════
#  4. Training functions
# ═══════════════════════════════════════════════════════════════════════════

def train_one_epoch(model, loader, criterion, optimizer, scheduler=None):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    if scheduler is not None:
        scheduler.step()
    return running_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        loss = criterion(outputs, labels)
        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    return (running_loss / total, 100.0 * correct / total,
            np.array(all_preds), np.array(all_labels))


def copepod_recall(y_true, y_pred, idx=1):
    mask = (y_true == idx)
    if mask.sum() == 0:
        return 0.0
    return 100.0 * (y_pred[mask] == idx).sum() / mask.sum()


# ═══════════════════════════════════════════════════════════════════════════
#  5. Train
# ═══════════════════════════════════════════════════════════════════════════
print("\n--- Building model ---")

model = TinyODEnet(
    in_channels=3,
    n_filters=N_FILTERS,
    state_dim=ODE_STATE_DIM,
    bottleneck_dim=BOTTLENECK_DIM,
    num_classes=NUM_CLASSES,
    solver=SOLVER,
    tol=ODE_TOL,
    use_adjoint=USE_ADJOINT,
).to(DEVICE)

print(f"Parameters: {count_parameters(model):,}")
print(f"\nModel structure:")
print(model)

# Mild copepod weight
loss_weights = torch.ones(NUM_CLASSES)
loss_weights[COPEPOD_IDX] = 1.5
criterion = nn.CrossEntropyLoss(weight=loss_weights.to(DEVICE), label_smoothing=0.1)

optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE,
                      momentum=0.9, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

print(f"\n--- Training ---")
print(f"Epochs: {NUM_EPOCHS} | LR: {LEARNING_RATE} | Batch: {BATCH_SIZE}")

history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
           "copepod_recall": []}
best_val_acc = 0.0
best_copepod_recall = 0.0

for epoch in range(1, NUM_EPOCHS + 1):
    model.ode_block.odefunc._num_evals = 0

    train_loss, train_acc = train_one_epoch(
        model, train_loader, criterion, optimizer, scheduler
    )
    val_loss, val_acc, y_pred, y_true = evaluate(model, val_loader, criterion)
    cop_recall = copepod_recall(y_true, y_pred, COPEPOD_IDX)
    nfe = model.ode_block.odefunc._num_evals

    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)
    history["copepod_recall"].append(cop_recall)

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_copepod_recall = cop_recall
        torch.save(model.state_dict(), "best_odenet_relu_clean.pth")

    if epoch % 20 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d}/{NUM_EPOCHS}  "
              f"Train: {train_loss:.4f} / {train_acc:.1f}%  |  "
              f"Val: {val_loss:.4f} / {val_acc:.1f}%  |  "
              f"Copepod: {cop_recall:.1f}%  |  "
              f"NFE: {nfe}  |  Best: {best_val_acc:.1f}%")

    if epoch % 50 == 0:
        torch.save(model.state_dict(), f"checkpoint_relu_clean_epoch_{epoch}.pth")

print(f"\nTraining complete!")
print(f"Best overall accuracy: {best_val_acc:.2f}%")
print(f"Copepod recall at best: {best_copepod_recall:.2f}%")


# ═══════════════════════════════════════════════════════════════════════════
#  6. Evaluation
# ═══════════════════════════════════════════════════════════════════════════
print("\n--- Loading best model and evaluating ---")
model.load_state_dict(torch.load("best_odenet_relu_clean.pth", map_location=DEVICE))
val_loss, val_acc, y_pred, y_true = evaluate(model, val_loader, criterion)

# Confusion matrix
cm = 100 * sklearn.metrics.confusion_matrix(y_true, y_pred, normalize="true")
cm_df = pd.DataFrame(cm, index=CLASS_LABELS, columns=CLASS_LABELS)

plt.figure(figsize=(9, 8))
sns.heatmap(cm_df, annot=True, fmt=".1f", vmin=0, vmax=100, cmap="Blues")
plt.xlabel("Predicted label")
plt.ylabel("True label")
plt.title(f"Tiny ODEnet (verification) — Val Accuracy: {val_acc:.2f}%")
plt.tight_layout()
plt.savefig("confusion_matrix_relu_clean.png", dpi=150)
plt.show()

print("\n--- Classification Report ---")
print(sklearn.metrics.classification_report(
    y_true, y_pred, target_names=CLASS_LABELS
))

# Copepod detail
cop_mask = (y_true == COPEPOD_IDX)
cop_preds = y_pred[cop_mask]
print(f"--- Copepod detail ---")
print(f"Total copepod samples: {cop_mask.sum()}")
print(f"Correctly classified:  {(cop_preds == COPEPOD_IDX).sum()}")
print(f"Recall: {100 * (cop_preds == COPEPOD_IDX).sum() / cop_mask.sum():.1f}%")
print(f"Misclassified as:")
for i, cl in enumerate(CLASS_LABELS):
    if i != COPEPOD_IDX:
        n = (cop_preds == i).sum()
        if n > 0:
            print(f"  {cl}: {n} ({100*n/cop_mask.sum():.1f}%)")

# Training curves
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
axes[0].plot(history["train_loss"], label="Train", linewidth=1.5)
axes[0].plot(history["val_loss"], label="Val", linewidth=1.5)
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
axes[0].legend(); axes[0].set_title("Loss"); axes[0].grid(alpha=0.3)

axes[1].plot(history["train_acc"], label="Train", linewidth=1.5)
axes[1].plot(history["val_acc"], label="Val", linewidth=1.5)
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy (%)")
axes[1].legend(); axes[1].set_title("Overall accuracy"); axes[1].grid(alpha=0.3)

axes[2].plot(history["copepod_recall"], label="Copepod recall",
             linewidth=2, color="#534AB7")
axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Recall (%)")
axes[2].legend(); axes[2].set_title("Copepod recall"); axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("training_curves_relu_clean.png", dpi=150)
plt.show()


# ═══════════════════════════════════════════════════════════════════════════
#  7. Export to .mat for TNODEV
# ═══════════════════════════════════════════════════════════════════════════
print("\n--- Exporting to .mat for TNODEV ---")

model.eval()
model = model.double()  # Converts ALL weights to float64
mat_data = {}

# ── Pre-ODE Layer 1: Conv2d(3→2, 3×3, s=1, pad=1) ──
# w = model.pre_conv1.weight.detach().cpu().numpy()   # [4, 3, 3, 3]
w = model.pre_conv1.weight.detach().cpu().numpy()   # [2, 3, 3, 3]
b = model.pre_conv1.bias.detach().cpu().numpy()      # [2]
mat_data["pre_conv1_W"] = np.transpose(w, (2, 3, 1, 0))  # → [3, 3, 3, 2] MATLAB format
mat_data["pre_conv1_b"] = b
print(f"pre_conv1_W: {mat_data['pre_conv1_W'].shape}")

# ── Pre-ODE Layer 2: BatchNorm2d(2) ──
mat_data["pre_bn1_weight"] = model.pre_bn1.weight.detach().cpu().numpy()
mat_data["pre_bn1_bias"] = model.pre_bn1.bias.detach().cpu().numpy()
mat_data["pre_bn1_running_mean"] = model.pre_bn1.running_mean.detach().cpu().numpy()
mat_data["pre_bn1_running_var"] = model.pre_bn1.running_var.detach().cpu().numpy()
mat_data["pre_bn1_eps"] = model.pre_bn1.eps

# ── Pre-ODE Layer 3: ReLU (no params) ──

# ── Pre-ODE Layer 4: Conv2d(2→2, 3×3, s=2, pad=1) ──
w = model.pre_conv2.weight.detach().cpu().numpy()   # [2, 2, 3, 3]
b = model.pre_conv2.bias.detach().cpu().numpy()      # [2]
mat_data["pre_conv2_W"] = np.transpose(w, (2, 3, 1, 0))  # → [3, 3, 2, 2]
mat_data["pre_conv2_b"] = b
print(f"pre_conv2_W: {mat_data['pre_conv2_W'].shape}")

# ── Pre-ODE Layer 5: BatchNorm2d(2) ──
mat_data["pre_bn2_weight"] = model.pre_bn2.weight.detach().cpu().numpy()
mat_data["pre_bn2_bias"] = model.pre_bn2.bias.detach().cpu().numpy()
mat_data["pre_bn2_running_mean"] = model.pre_bn2.running_mean.detach().cpu().numpy()
mat_data["pre_bn2_running_var"] = model.pre_bn2.running_var.detach().cpu().numpy()
mat_data["pre_bn2_eps"] = model.pre_bn2.eps

# ── Pre-ODE Layer 6: ReLU (no params) ──
# ── Pre-ODE Layer 7: Flatten (no params) ──

# ── ODE dynamics: W1, b1, W2, b2 ──
# These map DIRECTLY to System_description.m case 19:
#   h = W1 * x + b1        (compress to bottleneck)
#   h_relu = max(0, h)      (ReLU on bottleneck neurons)
#   dx = W2 * h_relu + b2   (expand back to state dim)

ode_fc1_W = model.ode_block.odefunc.fc1.weight.detach().cpu().numpy()  # [8, 32]
ode_fc1_b = model.ode_block.odefunc.fc1.bias.detach().cpu().numpy()    # [8]
ode_fc2_W = model.ode_block.odefunc.fc2.weight.detach().cpu().numpy()  # [32,8]
ode_fc2_b = model.ode_block.odefunc.fc2.bias.detach().cpu().numpy()    # [32]

mat_data["ode_W1"] = ode_fc1_W       # MATLAB: W1_ode (bottleneck × state)
mat_data["ode_b1"] = ode_fc1_b       # MATLAB: b1_ode (bottleneck × 1)
mat_data["ode_W2"] = ode_fc2_W       # MATLAB: W2_ode (state × bottleneck)
mat_data["ode_b2"] = ode_fc2_b       # MATLAB: b2_ode (state × 1)

print(f"ode_W1: {ode_fc1_W.shape}  (bottleneck × state)")
print(f"ode_b1: {ode_fc1_b.shape}")
print(f"ode_W2: {ode_fc2_W.shape}  (state × bottleneck)")
print(f"ode_b2: {ode_fc2_b.shape}")

# ── Post-ODE Layer 9: FC(32→64) ──
mat_data["post_fc1_W"] = model.post_fc1.weight.detach().cpu().numpy()  # [64, 32]
mat_data["post_fc1_b"] = model.post_fc1.bias.detach().cpu().numpy()    # [64]
print(f"post_fc1_W: {mat_data['post_fc1_W'].shape}")

# ── Post-ODE Layer 10: ReLU (no params) ──

# ── Post-ODE Layer 11: FC(64→7) ──
mat_data["post_fc2_W"] = model.post_fc2.weight.detach().cpu().numpy()  # [7, 64]
mat_data["post_fc2_b"] = model.post_fc2.bias.detach().cpu().numpy()    # [7]
print(f"post_fc2_W: {mat_data['post_fc2_W'].shape}")

# ── Metadata ──
mat_data["img_size"] = np.array([IMG_SIZE])
mat_data["n_filters"] = np.array([N_FILTERS])
mat_data["num_classes"] = np.array([NUM_CLASSES])
mat_data["ode_state_dim"] = np.array([ODE_STATE_DIM])
mat_data["bottleneck_dim"] = np.array([BOTTLENECK_DIM])
mat_data["ode_t_final"] = np.array([1.0])
mat_data["class_labels_str"] = ",".join(CLASS_LABELS)
mat_data["copepod_class_idx_matlab"] = np.array([COPEPOD_IDX + 1])  # 1-indexed for MATLAB

sio.savemat("odenet_relu_clean_weights.mat", mat_data)
print(f"\nSaved weights to: odenet_relu_clean_weights.mat")


# ═══════════════════════════════════════════════════════════════════════════
#  8. Export copepod test images for TNODEV verification
# ═══════════════════════════════════════════════════════════════════════════
print("\n--- Exporting copepod test images ---")

# Collect copepod images from validation set
copepod_val_indices = [i for i, label in enumerate(val_labels) if label == COPEPOD_IDX]
num_export = min(20, len(copepod_val_indices))

exported_images = []
exported_labels = []

for i in range(num_export):
    idx = copepod_val_indices[i]
    img = plt.imread(str(val_paths[idx]))
    if img.dtype in (np.float32, np.float64):
        img = (img * 255).clip(0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    elif img.shape[-1] == 4:
        img = img[..., :3]

    tensor = val_transform(img)  # [3, 8, 8]
    exported_images.append(tensor.numpy())
    exported_labels.append(COPEPOD_IDX)

images_array = np.stack(exported_images, axis=0)  # [N, 3, 8, 8]
# Convert to MATLAB convention [H, W, C, N]
images_matlab = np.transpose(images_array, (2, 3, 1, 0))

test_data = {
    "images": images_matlab,
    "labels": np.array(exported_labels) + 1,  # 1-indexed for MATLAB
    "num_samples": np.array([num_export]),
    "img_size": np.array([IMG_SIZE]),
    "class_name": "copepod",
}

sio.savemat("copepod_test_images_relu_clean.mat", test_data)
print(f"Exported {num_export} copepod test images to: copepod_test_images_relu_clean.mat")


# === Export correctly-classified copepod images WITH PyTorch predictions ===
print("\n--- Exporting verified copepod images ---")
model.eval()

correct_images = []
correct_preds = []
correct_indices = []

for i in range(len(val_paths)):
    if val_labels[i] != COPEPOD_IDX:
        continue
    
    img = plt.imread(str(val_paths[i]))
    if img.dtype in (np.float32, np.float64):
        img = (img * 255).clip(0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    elif img.shape[-1] == 4:
        img = img[..., :3]
    
    # tensor = val_transform(img).unsqueeze(0).to(DEVICE)
    tensor = val_transform(img).unsqueeze(0).to(DEVICE).double() # CORRECT — cast to double to match model
    # print(f"DEBUG: tensor dtype={tensor.dtype}, model dtype={next(model.parameters()).dtype}") # For Debugging only 
    with torch.no_grad():
        logits = model(tensor)
        pred = logits.argmax(dim=1).item()
    
    if pred == COPEPOD_IDX:  # only export correctly classified
        img_np = tensor[0].cpu().numpy()  # [C, H, W] in [0,1]
        correct_images.append(img_np)
        correct_preds.append(logits[0].cpu().numpy())
        correct_indices.append(i)
    
    if len(correct_images) >= 20:
        break

images_array = np.stack(correct_images, axis=0)  # [N, C, H, W]
preds_array = np.stack(correct_preds, axis=0)     # [N, 7]

# Save in MATLAB format [H, W, C, N]
images_matlab = np.transpose(images_array, (2, 3, 1, 0))

sio.savemat("copepod_test_images_relu_clean.mat", {
    "images": images_matlab,
    "labels": np.ones(len(correct_images)) * (COPEPOD_IDX + 1),  # 1-indexed
    "num_samples": np.array([len(correct_images)]),
    "img_size": np.array([IMG_SIZE]),
    "class_name": "copepod",
    "pytorch_logits": preds_array,  # PyTorch's raw output for each image
})

print(f"Exported {len(correct_images)} correctly-classified copepod images")
print(f"PyTorch logits for image 1: {preds_array[0]}")
print(f"PyTorch prediction for image 1: {CLASS_LABELS[preds_array[0].argmax()]}")

# ═══════════════════════════════════════════════════════════════════════════
#  9. Save full checkpoint
# ═══════════════════════════════════════════════════════════════════════════
torch.save({
    "model_state_dict": model.state_dict(),
    "class_labels": CLASS_LABELS,
    "img_size": IMG_SIZE,
    "n_filters": N_FILTERS,
    "state_dim": ODE_STATE_DIM,
    "bottleneck_dim": BOTTLENECK_DIM,
    "solver": SOLVER,
    "tol": ODE_TOL,
    "use_adjoint": USE_ADJOINT,
    "best_val_acc": best_val_acc,
    "best_copepod_recall": best_copepod_recall,
    "history": history,
}, "odenet_relu_clean_full.pth")



print("Done!")
# ------------- END CODE --------------
