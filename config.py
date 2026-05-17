# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                    config.py — Central Configuration                         ║
# ║         Edit this file to control every aspect of the project.               ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

from pathlib import Path

# ── Vocabulary ─────────────────────────────────────────────────────────────────
WORDS = [
    "hello", "no", "salem", "help", "chokran",
    "pause"
]
#"forward", "backward", "please", "thanks"]

# ── Data Layout ────────────────────────────────────────────────────────────────
DATA_PATH           = Path("LipData")
NUM_SPEAKERS        = 2               # number of speakers
SAMPLES_PER_SPEAKER = 40              # recordings per word per speaker
# Total recordings per word = NUM_SPEAKERS × SAMPLES_PER_SPEAKER = 80

# Folder structure produced:
#   LipData/<word>/speaker_<id>/<sample_index>/data.npy

# ── Lip Landmarks (MediaPipe FaceMesh indices) ─────────────────────────────────
LIP_INDICES = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
               185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
NUM_LANDMARKS = len(LIP_INDICES)      # 21
FEATURE_DIM   = NUM_LANDMARKS * 3    # 21 × (x, y, z) = 63

# ── Camera ─────────────────────────────────────────────────────────────────────
CAMERA_INDEX = 0        # 0 = built-in laptop cam | 1 = first external camera
MIN_FRAMES   = 8        # recordings shorter than this are rejected

# ── Sequence Normalisation ─────────────────────────────────────────────────────
MAX_FRAMES = 50         # all sequences are padded / truncated to this length

# ── Model Architecture ─────────────────────────────────────────────────────────
GRU_HIDDEN  = 128       # hidden units per direction in each GRU layer
GRU_LAYERS  = 2         # number of stacked GRU layers
GRU_DROPOUT = 0.3       # dropout between GRU layers (ignored when layers=1)
FC_DROPOUT  = 0.4       # dropout before the final linear layer

# ── Training ───────────────────────────────────────────────────────────────────
EPOCHS          = 300
LEARNING_RATE   = 0.001
BATCH_SIZE      = 32           # mini-batch size (set to None to use full batch)
SCHEDULER_STEP  = 100          # halve LR every N epochs
SCHEDULER_GAMMA = 0.5
TEST_SIZE       = 0.15         # fraction pulled from EACH speaker for test set
                               # → ~6 test samples per speaker per word
RANDOM_SEED     = 42
LOG_INTERVAL    = 50           # epochs between console prints

# ── Confidence Threshold (live inference) ─────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.70    # predictions below this show "???"

# ── Data Augmentation ─────────────────────────────────────────────────────────
AUGMENT             = True     # master switch
AUG_MULTIPLIER      = 3        # augmented copies added per training sample

# Gaussian noise on landmark coordinates
AUG_NOISE           = True
AUG_NOISE_STD       = 0.005    # standard deviation (landmark units are ~0–1)
AUG_NOISE_PROB      = 0.80     # probability this transform is applied per sample

# Temporal stretch / compress (speed perturbation)
AUG_TIME_WARP       = True
AUG_TIME_WARP_LOW   = 0.80     # minimum speed ratio  (0.80 → 20% slower)
AUG_TIME_WARP_HIGH  = 1.20     # maximum speed ratio  (1.20 → 20% faster)
AUG_TIME_WARP_PROB  = 0.70

# Horizontal mirror (negate x-coordinates of all landmarks)
AUG_MIRROR_X        = True
AUG_MIRROR_PROB     = 0.50

# Random frame dropout (simulate blink / occlusion)
AUG_FRAME_DROP      = True
AUG_FRAME_DROP_PROB = 0.30     # probability this transform is applied per sample
AUG_FRAME_DROP_RATE = 0.10     # fraction of frames zeroed out when applied

# ── Paths ──────────────────────────────────────────────────────────────────────
LOG_DIR         = Path("logs")
MODEL_PATH      = Path("lip_model.pth")
BEST_MODEL_PATH = Path("lip_model_best.pth")
