# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                train.py — LipNet Training with Full Analytics               ║
# ║                                                                              ║
# ║  Features:                                                                   ║
# ║    • Per-speaker stratified train/test split                                 ║
# ║    • Optional data augmentation (noise, time warp, mirror, frame drop)       ║
# ║    • Mini-batch training                                                     ║
# ║    • Logs: JSON metrics, training curves, confusion matrix, class report     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

import os
import json
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")   # headless backend — no display needed
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from sklearn.metrics import confusion_matrix, classification_report

from config import (
    WORDS, DATA_PATH, NUM_SPEAKERS, SAMPLES_PER_SPEAKER,
    FEATURE_DIM, MAX_FRAMES, RANDOM_SEED,
    GRU_HIDDEN, GRU_LAYERS, GRU_DROPOUT, FC_DROPOUT,
    EPOCHS, LEARNING_RATE, BATCH_SIZE, SCHEDULER_STEP, SCHEDULER_GAMMA,
    TEST_SIZE, LOG_INTERVAL, LOG_DIR, MODEL_PATH, BEST_MODEL_PATH,
    AUGMENT, AUG_MULTIPLIER,
    AUG_NOISE, AUG_NOISE_STD, AUG_NOISE_PROB,
    AUG_TIME_WARP, AUG_TIME_WARP_LOW, AUG_TIME_WARP_HIGH, AUG_TIME_WARP_PROB,
    AUG_MIRROR_X, AUG_MIRROR_PROB,
    AUG_FRAME_DROP, AUG_FRAME_DROP_PROB, AUG_FRAME_DROP_RATE,
)

# ══════════════════════════════════════════════════════════════════════════════
# Reproducibility
# ══════════════════════════════════════════════════════════════════════════════

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# ══════════════════════════════════════════════════════════════════════════════
# Logging setup
# ══════════════════════════════════════════════════════════════════════════════

LOG_DIR.mkdir(exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
run_dir   = LOG_DIR / timestamp
run_dir.mkdir(parents=True, exist_ok=True)

print(f"\n{'═' * 60}")
print("  LipNet Training")
print(f"  Run directory: {run_dir}")
print(f"{'═' * 60}\n")

# ══════════════════════════════════════════════════════════════════════════════
# Data helpers
# ══════════════════════════════════════════════════════════════════════════════

def sample_path(word: str, speaker: int, idx: int) -> Path:
    return DATA_PATH / word / f"speaker_{speaker}" / str(idx) / "data.npy"


def pad_or_truncate(seq: np.ndarray) -> np.ndarray:
    """Normalise a variable-length (T, F) sequence to (MAX_FRAMES, F)."""
    T = len(seq)
    if T >= MAX_FRAMES:
        return seq[:MAX_FRAMES]
    pad = np.zeros((MAX_FRAMES - T, seq.shape[1]), dtype=np.float32)
    return np.vstack([seq, pad])


# ══════════════════════════════════════════════════════════════════════════════
# Data augmentation
# ══════════════════════════════════════════════════════════════════════════════

def augment(seq: np.ndarray) -> np.ndarray:
    """
    Apply a random combination of augmentations to a (MAX_FRAMES, FEATURE_DIM) array.
    Input is already padded/truncated; output preserves that shape.
    """
    aug = seq.copy()

    # 1. Gaussian noise on landmark coordinates
    if AUG_NOISE and np.random.random() < AUG_NOISE_PROB:
        aug += np.random.normal(0, AUG_NOISE_STD, aug.shape).astype(np.float32)

    # 2. Temporal stretch / compress
    if AUG_TIME_WARP and np.random.random() < AUG_TIME_WARP_PROB:
        factor   = np.random.uniform(AUG_TIME_WARP_LOW, AUG_TIME_WARP_HIGH)
        src_len  = MAX_FRAMES
        new_len  = max(1, int(src_len * factor))
        # Resample to new_len then re-pad/truncate back to MAX_FRAMES
        indices  = np.linspace(0, src_len - 1, new_len)
        resampled = np.array(
            [aug[min(int(i), src_len - 1)] for i in indices], dtype=np.float32
        )
        aug = pad_or_truncate(resampled)

    # 3. Horizontal mirror (negate x-coordinates: every 3rd column from 0)
    if AUG_MIRROR_X and np.random.random() < AUG_MIRROR_PROB:
        aug = aug.copy()
        aug[:, 0::3] = -aug[:, 0::3]

    # 4. Random frame dropout (zero out a fraction of frames)
    if AUG_FRAME_DROP and np.random.random() < AUG_FRAME_DROP_PROB:
        n_drop  = max(1, int(MAX_FRAMES * AUG_FRAME_DROP_RATE))
        drop_idx = np.random.choice(MAX_FRAMES, n_drop, replace=False)
        aug[drop_idx] = 0.0

    return aug


# ══════════════════════════════════════════════════════════════════════════════
# Load data — per-speaker stratified split
# ══════════════════════════════════════════════════════════════════════════════

print("Loading dataset …\n")

X_train_raw, y_train_raw = [], []   # (seq, label) tuples before augmentation
X_test,      y_test      = [], []

speaker_sample_counts = {s: {w: 0 for w in WORDS} for s in range(NUM_SPEAKERS)}
missing_report        = []

for label, word in enumerate(WORDS):
    word_train, word_test = [], []

    for speaker in range(NUM_SPEAKERS):
        speaker_seqs = []

        for idx in range(SAMPLES_PER_SPEAKER):
            p = sample_path(word, speaker, idx)
            if p.exists():
                raw = np.load(p)
                if len(raw) >= 2:                    # skip obviously corrupt files
                    speaker_seqs.append(pad_or_truncate(raw.astype(np.float32)))
                    speaker_sample_counts[speaker][word] += 1

        n = len(speaker_seqs)
        if n == 0:
            missing_report.append(f"  WARNING: no data for '{word}' speaker_{speaker}")
            continue

        # ── Per-speaker split ────────────────────────────────────────────────
        rng      = np.random.RandomState(RANDOM_SEED + label * 100 + speaker)
        perm     = rng.permutation(n)
        n_test   = max(1, int(n * TEST_SIZE))
        test_idx = perm[:n_test]
        train_idx = perm[n_test:]

        for i in train_idx:
            word_train.append((speaker_seqs[i], label))
        for i in test_idx:
            word_test.append((speaker_seqs[i], label))

    X_train_raw.extend([s for s, _ in word_train])
    y_train_raw.extend([l for _, l in word_train])
    X_test.extend([s for s, _ in word_test])
    y_test.extend([l for _, l in word_test])

# ── Dataset summary ───────────────────────────────────────────────────────────

print(f"{'Word':<14}", end="")
for s in range(NUM_SPEAKERS):
    print(f"  S{s}", end="")
print("   Train   Test")
print("─" * (14 + NUM_SPEAKERS * 5 + 14))

for word in WORDS:
    counts = [speaker_sample_counts[s][word] for s in range(NUM_SPEAKERS)]
    total  = sum(counts)
    n_test_w = max(1, int(total * TEST_SIZE)) if total > 0 else 0
    print(f"  {word:<12}", end="")
    for c in counts:
        print(f"  {c:>2}", end="")
    print(f"    {total - n_test_w:>3}     {n_test_w:>3}")

print(f"\n  Total training (before augmentation): {len(X_train_raw)}")
print(f"  Total test:                          {len(X_test)}")

if missing_report:
    print()
    for msg in missing_report:
        print(msg)

if len(X_train_raw) == 0:
    print("\n  ERROR: No training data found. Run collect_data.py first!")
    raise SystemExit(1)

# ── Augmentation ─────────────────────────────────────────────────────────────

if AUGMENT and AUG_MULTIPLIER > 0:
    print(f"\n  Augmenting training set (×{AUG_MULTIPLIER} extra copies) …")
    X_aug, y_aug = [], []
    for seq, label in zip(X_train_raw, y_train_raw):
        for _ in range(AUG_MULTIPLIER):
            X_aug.append(augment(seq))
            y_aug.append(label)
    X_train_all = X_train_raw + X_aug
    y_train_all = y_train_raw + y_aug
    print(f"  Training set after augmentation:     {len(X_train_all)}")
else:
    X_train_all = X_train_raw
    y_train_all = y_train_raw

# ── Tensors ───────────────────────────────────────────────────────────────────

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n  Device: {device}")
if torch.cuda.is_available():
    print(f"  GPU:    {torch.cuda.get_device_name(0)}")

X_train_t = torch.tensor(np.array(X_train_all), dtype=torch.float32)
y_train_t = torch.tensor(np.array(y_train_all), dtype=torch.long)
X_test_t  = torch.tensor(np.array(X_test),      dtype=torch.float32)
y_test_t  = torch.tensor(np.array(y_test),       dtype=torch.long)

# Shuffle training set once
perm = torch.randperm(len(X_train_t))
X_train_t, y_train_t = X_train_t[perm], y_train_t[perm]

# ══════════════════════════════════════════════════════════════════════════════
# Model
# ══════════════════════════════════════════════════════════════════════════════

class LipNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(
            FEATURE_DIM, GRU_HIDDEN,
            num_layers=GRU_LAYERS,
            batch_first=True,
            bidirectional=True,
            dropout=GRU_DROPOUT if GRU_LAYERS > 1 else 0.0,
        )
        self.dropout = nn.Dropout(FC_DROPOUT)
        self.fc      = nn.Linear(GRU_HIDDEN * 2, len(WORDS))   # ×2 for bidir

    def forward(self, x):                      # x: (B, T, F)
        out, _ = self.gru(x)                   # (B, T, H*2)
        return self.fc(self.dropout(out[:, -1, :]))


model     = LipNet().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer, step_size=SCHEDULER_STEP, gamma=SCHEDULER_GAMMA
)

n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n  Model parameters: {n_params:,}")

# ── Mini-batch helper ─────────────────────────────────────────────────────────

def iter_batches(X, y, batch_size):
    """Yield (X_batch, y_batch) tensors on device."""
    n = len(X)
    if batch_size is None or batch_size >= n:
        yield X.to(device), y.to(device)
        return
    for start in range(0, n, batch_size):
        yield X[start:start + batch_size].to(device), y[start:start + batch_size].to(device)


# ══════════════════════════════════════════════════════════════════════════════
# Logging structures
# ══════════════════════════════════════════════════════════════════════════════

run_log = {
    "timestamp": timestamp,
    "device":    str(device),
    "config": {
        "words":                WORDS,
        "num_speakers":         NUM_SPEAKERS,
        "samples_per_speaker":  SAMPLES_PER_SPEAKER,
        "max_frames":           MAX_FRAMES,
        "feature_dim":          FEATURE_DIM,
        "gru_hidden":           GRU_HIDDEN,
        "gru_layers":           GRU_LAYERS,
        "gru_dropout":          GRU_DROPOUT,
        "fc_dropout":           FC_DROPOUT,
        "epochs":               EPOCHS,
        "learning_rate":        LEARNING_RATE,
        "batch_size":           BATCH_SIZE,
        "scheduler_step":       SCHEDULER_STEP,
        "scheduler_gamma":      SCHEDULER_GAMMA,
        "test_size":            TEST_SIZE,
        "augment":              AUGMENT,
        "aug_multiplier":       AUG_MULTIPLIER,
    },
    "dataset": {
        "train_before_aug": len(X_train_raw),
        "train_after_aug":  len(X_train_all),
        "test":             len(X_test),
        "speaker_counts":   {
            str(s): {w: speaker_sample_counts[s][w] for w in WORDS}
            for s in range(NUM_SPEAKERS)
        },
    },
    "n_params":    n_params,
    "epochs_log":  [],          # populated during training
    "best_epoch":  None,
    "best_test_acc": 0.0,
    "final_confusion_matrix": None,
    "classification_report":  None,
}

# ══════════════════════════════════════════════════════════════════════════════
# Training loop
# ══════════════════════════════════════════════════════════════════════════════

history = {"train_loss": [], "train_acc": [], "test_acc": [], "lr": []}
best_acc = 0.0

X_test_dev = X_test_t.to(device)
y_test_dev = y_test_t.to(device)

print(f"\n{'─' * 60}")
print(f"  {'Epoch':>6}  {'Train loss':>11}  {'Train acc':>10}  {'Test acc':>9}  {'LR':>9}")
print(f"{'─' * 60}")

for epoch in range(1, EPOCHS + 1):

    # ── Train ────────────────────────────────────────────────────────────────
    model.train()
    epoch_loss = 0.0
    correct    = 0
    total      = 0

    for Xb, yb in iter_batches(X_train_t, y_train_t, BATCH_SIZE):
        optimizer.zero_grad()
        logits = model(Xb)
        loss   = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item() * len(yb)
        correct    += (logits.argmax(1) == yb).sum().item()
        total      += len(yb)

    scheduler.step()

    avg_loss  = epoch_loss / total
    train_acc = correct / total * 100
    cur_lr    = scheduler.get_last_lr()[0]

    # ── Evaluate ─────────────────────────────────────────────────────────────
    model.eval()
    with torch.no_grad():
        preds    = model(X_test_dev).argmax(1)
        test_acc = (preds == y_test_dev).float().mean().item() * 100

    # ── Log ──────────────────────────────────────────────────────────────────
    history["train_loss"].append(avg_loss)
    history["train_acc"].append(train_acc)
    history["test_acc"].append(test_acc)
    history["lr"].append(cur_lr)

    epoch_entry = {
        "epoch":     epoch,
        "train_loss": round(avg_loss,  4),
        "train_acc":  round(train_acc, 2),
        "test_acc":   round(test_acc,  2),
        "lr":         cur_lr,
    }
    run_log["epochs_log"].append(epoch_entry)

    if (epoch) % LOG_INTERVAL == 0 or epoch == 1:
        print(f"  {epoch:>6}  {avg_loss:>11.4f}  {train_acc:>9.1f}%  {test_acc:>8.1f}%  {cur_lr:>9.6f}")

    # ── Checkpoint best model ────────────────────────────────────────────────
    if test_acc > best_acc:
        best_acc = test_acc
        torch.save(model.state_dict(), BEST_MODEL_PATH)
        run_log["best_epoch"]    = epoch
        run_log["best_test_acc"] = round(best_acc, 2)

# ── Save final model ──────────────────────────────────────────────────────────
torch.save(model.state_dict(), MODEL_PATH)

print(f"{'─' * 60}")
print(f"\n  Best test accuracy: {best_acc:.1f}%  (epoch {run_log['best_epoch']})")
print(f"  Saved: {BEST_MODEL_PATH}  (best)  +  {MODEL_PATH}  (final)\n")

# ══════════════════════════════════════════════════════════════════════════════
# Final evaluation & confusion matrix
# ══════════════════════════════════════════════════════════════════════════════

model.eval()
with torch.no_grad():
    final_preds = model(X_test_dev).argmax(1).cpu().numpy()
    final_true  = y_test_dev.cpu().numpy()

cm     = confusion_matrix(final_true, final_preds)
report = classification_report(final_true, final_preds, target_names=WORDS, digits=3)

run_log["final_confusion_matrix"] = cm.tolist()
run_log["classification_report"]  = report

print("── Per-class results ─────────────────────────────────────")
print(report)

# ══════════════════════════════════════════════════════════════════════════════
# Save analytics artefacts
# ══════════════════════════════════════════════════════════════════════════════

# ── 1. JSON log ───────────────────────────────────────────────────────────────
json_path = run_dir / "training_log.json"
with open(json_path, "w") as f:
    json.dump(run_log, f, indent=2)
print(f"\n  [LOG] Metrics saved → {json_path}")

# ── 2. Training curves ────────────────────────────────────────────────────────
epochs_range = range(1, EPOCHS + 1)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle(f"LipNet Training — {timestamp}", fontsize=13)

# Loss curve
axes[0].plot(epochs_range, history["train_loss"], color="#534AB7", linewidth=1.2)
axes[0].set_title("Training loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Cross-entropy loss")
axes[0].grid(True, alpha=0.3)

# Accuracy curves
axes[1].plot(epochs_range, history["train_acc"], label="Train", color="#534AB7", linewidth=1.2)
axes[1].plot(epochs_range, history["test_acc"],  label="Test",  color="#1D9E75", linewidth=1.2)
best_ep = run_log["best_epoch"]
axes[1].axvline(best_ep, color="#D85A30", linestyle="--", linewidth=1, label=f"Best ({best_acc:.1f}%)")
axes[1].set_title("Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy (%)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# Learning rate
axes[2].plot(epochs_range, history["lr"], color="#BA7517", linewidth=1.2)
axes[2].set_title("Learning rate schedule")
axes[2].set_xlabel("Epoch")
axes[2].set_ylabel("LR")
axes[2].set_yscale("log")
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
curves_path = run_dir / "training_curves.png"
plt.savefig(curves_path, dpi=150)
plt.close()
print(f"  [LOG] Training curves → {curves_path}")

# ── 3. Confusion matrix ───────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 9))
im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

ax.set_xticks(range(len(WORDS)))
ax.set_yticks(range(len(WORDS)))
ax.set_xticklabels(WORDS, rotation=45, ha="right", fontsize=9)
ax.set_yticklabels(WORDS, fontsize=9)
ax.set_xlabel("Predicted", fontsize=11)
ax.set_ylabel("True",      fontsize=11)
ax.set_title(f"Confusion matrix — test set (best model)\nTest acc: {best_acc:.1f}%", fontsize=12)

# Annotate each cell
thresh = cm.max() / 2.0
for i in range(len(WORDS)):
    for j in range(len(WORDS)):
        color = "white" if cm[i, j] > thresh else "black"
        ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                fontsize=9, color=color, fontweight="bold" if i == j else "normal")

plt.tight_layout()
cm_path = run_dir / "confusion_matrix.png"
plt.savefig(cm_path, dpi=150)
plt.close()
print(f"  [LOG] Confusion matrix → {cm_path}")

# ── 4. Classification report text ─────────────────────────────────────────────
report_path = run_dir / "classification_report.txt"
with open(report_path, "w") as f:
    f.write(f"LipNet — Classification Report\n")
    f.write(f"Run: {timestamp}\n")
    f.write(f"Best epoch: {best_ep}  |  Best test acc: {best_acc:.2f}%\n\n")
    f.write(f"Dataset\n")
    f.write(f"  Train (before aug): {run_log['dataset']['train_before_aug']}\n")
    f.write(f"  Train (after aug):  {run_log['dataset']['train_after_aug']}\n")
    f.write(f"  Test:               {run_log['dataset']['test']}\n\n")
    f.write("Per-class results:\n")
    f.write(report)
    f.write("\nConfusion matrix (rows=true, cols=predicted):\n")
    f.write("  " + "  ".join(f"{w[:5]:>5}" for w in WORDS) + "\n")
    for i, row in enumerate(cm):
        f.write(f"{WORDS[i]:<10}" + "  ".join(f"{v:>5}" for v in row) + "\n")
print(f"  [LOG] Classification report → {report_path}")

# ── 5. Config snapshot ────────────────────────────────────────────────────────
cfg_path = run_dir / "config_snapshot.json"
with open(cfg_path, "w") as f:
    json.dump(run_log["config"], f, indent=2)
print(f"  [LOG] Config snapshot → {cfg_path}")

# ── 6. Summary ────────────────────────────────────────────────────────────────
print(f"\n{'═' * 60}")
print(f"  Run directory : {run_dir}")
print(f"  Best test acc : {best_acc:.1f}%  (epoch {best_ep}/{EPOCHS})")
print(f"  Files saved   : training_log.json, training_curves.png,")
print(f"                  confusion_matrix.png, classification_report.txt,")
print(f"                  config_snapshot.json")
print(f"  Models        : {BEST_MODEL_PATH}  (best)  |  {MODEL_PATH}  (final)")
print(f"{'═' * 60}\n")
