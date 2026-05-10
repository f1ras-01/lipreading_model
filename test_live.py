# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║              test_live.py — Real-time Lip Reading Inference                 ║
# ║                                                                              ║
# ║  Controls:                                                                   ║
# ║    SPACE  →  start / stop speaking                                           ║
# ║    Q      →  quit                                                            ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp
import sys

from config import (
    WORDS, LIP_INDICES, FEATURE_DIM, MAX_FRAMES,
    GRU_HIDDEN, GRU_LAYERS, GRU_DROPOUT, FC_DROPOUT,
    CAMERA_INDEX, CONFIDENCE_THRESHOLD,
    MODEL_PATH, BEST_MODEL_PATH,
)

# ══════════════════════════════════════════════════════════════════════════════
# Model definition  (must match train.py exactly)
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
        self.fc      = nn.Linear(GRU_HIDDEN * 2, len(WORDS))

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(self.dropout(out[:, -1, :]))


# ══════════════════════════════════════════════════════════════════════════════
# Load checkpoint
# ══════════════════════════════════════════════════════════════════════════════

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = LipNet().to(device)

ckpt = BEST_MODEL_PATH if BEST_MODEL_PATH.exists() else MODEL_PATH
if not ckpt.exists():
    print(f"  ERROR: No model file found.")
    print(f"  Expected: {BEST_MODEL_PATH}  or  {MODEL_PATH}")
    print("  Run train.py first.")
    sys.exit(1)

model.load_state_dict(torch.load(ckpt, map_location=device))
model.eval()
print(f"\n  Model loaded: {ckpt}")
print(f"  Device:       {device}")
print(f"  Vocabulary:   {WORDS}\n")

# ══════════════════════════════════════════════════════════════════════════════
# MediaPipe
# ══════════════════════════════════════════════════════════════════════════════

mp_face_mesh = mp.solutions.face_mesh
face_mesh    = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    static_image_mode=False,
)


def extract_lips(landmarks) -> np.ndarray:
    cx = (landmarks[0].x + landmarks[17].x) / 2
    cy = (landmarks[0].y + landmarks[17].y) / 2
    cz = (landmarks[0].z + landmarks[17].z) / 2
    feats = []
    for idx in LIP_INDICES:
        feats.extend([
            landmarks[idx].x - cx,
            landmarks[idx].y - cy,
            landmarks[idx].z - cz,
        ])
    return np.array(feats, dtype=np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# Camera
# ══════════════════════════════════════════════════════════════════════════════

cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print(f"  ERROR: Cannot open camera {CAMERA_INDEX}.")
    print("  Edit CAMERA_INDEX in config.py  (0 = built-in, 1 = external, ...)")
    sys.exit(1)

# ══════════════════════════════════════════════════════════════════════════════
# Inference helpers
# ══════════════════════════════════════════════════════════════════════════════

def pad_or_truncate(seq: np.ndarray) -> np.ndarray:
    T = len(seq)
    if T >= MAX_FRAMES:
        return seq[:MAX_FRAMES]
    pad = np.zeros((MAX_FRAMES - T, FEATURE_DIM), dtype=np.float32)
    return np.vstack([seq, pad])


def predict(seq: list) -> tuple[str, float]:
    """Run inference on a collected sequence. Returns (word, confidence)."""
    s = pad_or_truncate(np.array(seq, dtype=np.float32))
    t = torch.tensor(s).unsqueeze(0).to(device)           # (1, T, F)
    with torch.no_grad():
        probs      = torch.softmax(model(t), dim=1)[0]
        conf, pred = torch.max(probs, 0)
    word = WORDS[pred.item()] if conf.item() >= CONFIDENCE_THRESHOLD else "???"
    return word, conf.item()


# ══════════════════════════════════════════════════════════════════════════════
# UI helpers
# ══════════════════════════════════════════════════════════════════════════════

def draw_ui(frame, status_text, status_color, recording: bool,
            result_word: str, result_conf: float):
    h, w = frame.shape[:2]

    # Top bar
    cv2.rectangle(frame, (0, 0), (w, 75), (18, 18, 18), -1)
    cv2.putText(frame, status_text, (20, 52),
                cv2.FONT_HERSHEY_DUPLEX, 1.05, status_color, 2)

    # Recording border
    if recording:
        cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 200), 3)

    # Result overlay (bottom bar)
    if result_word and not recording:
        cv2.rectangle(frame, (0, h - 70), (w, h), (18, 18, 18), -1)
        conf_color = (0, 210, 80) if result_word != "???" else (0, 100, 255)
        cv2.putText(frame,
                    f"  {result_word.upper()}  ({result_conf * 100:.0f}%)",
                    (20, h - 25), cv2.FONT_HERSHEY_DUPLEX, 1.0, conf_color, 2)

    # Bottom hint
    cv2.putText(frame, "SPACE = speak    Q = quit",
                (20, h - (80 if result_word and not recording else 15)),
                cv2.FONT_HERSHEY_DUPLEX, 0.52, (120, 120, 120), 1)


# ══════════════════════════════════════════════════════════════════════════════
# Main loop
# ══════════════════════════════════════════════════════════════════════════════

print("  Press SPACE to start speaking, SPACE again to classify.")
print("  Press Q to quit.\n")

recording   = False
seq         = []
result_word = ""
result_conf = 0.0
status_text  = "Press SPACE to speak"
status_color = (180, 180, 180)

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    key   = cv2.waitKey(1) & 0xFF

    # ── Keys ──────────────────────────────────────────────────────────────────
    if key == ord('q'):
        break

    if key == ord(' '):
        if not recording:
            recording    = True
            seq          = []
            result_word  = ""
            result_conf  = 0.0
            status_text  = "RECORDING …"
            status_color = (0, 50, 255)
        else:
            recording = False
            if len(seq) < 5:
                status_text  = "Too short — try again"
                status_color = (0, 140, 255)
            else:
                result_word, result_conf = predict(seq)
                status_text  = f"=> {result_word.upper()}  ({result_conf * 100:.0f}%)"
                status_color = (0, 210, 80) if result_word != "???" else (0, 100, 255)
                print(f"  Prediction: {result_word.upper():>10}  confidence: {result_conf * 100:.1f}%")

    # ── Extract lip landmarks when recording ──────────────────────────────────
    if recording:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = face_mesh.process(rgb)
        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            seq.append(extract_lips(lm))
            h, w = frame.shape[:2]
            for idx in LIP_INDICES:
                cx = int(lm[idx].x * w)
                cy = int(lm[idx].y * h)
                cv2.circle(frame, (cx, cy), 2, (0, 0, 255), -1)
        else:
            seq.append(np.zeros(FEATURE_DIM, dtype=np.float32))

    # ── Draw UI ───────────────────────────────────────────────────────────────
    draw_ui(frame, status_text, status_color, recording, result_word, result_conf)
    cv2.imshow("Lip Reader", frame)

# ══════════════════════════════════════════════════════════════════════════════
# Cleanup
# ══════════════════════════════════════════════════════════════════════════════

cap.release()
cv2.destroyAllWindows()
print("\n  Lip Reader closed.")
