# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                collect_data.py — Lip Reading Data Studio                    ║
# ║                                                                              ║
# ║  Controls:                                                                   ║
# ║    SPACE  →  start / stop a recording                                        ║
# ║    U      →  (while idle)     undo / delete the last saved sample            ║
# ║    U      →  (while rec.)     cancel this take, retry the same sample        ║
# ║    Q      →  quit — all progress is saved automatically                      ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

import cv2
import mediapipe as mp
import numpy as np
import os
import sys
from pathlib import Path

from config import (
    WORDS, DATA_PATH, NUM_SPEAKERS, SAMPLES_PER_SPEAKER,
    LIP_INDICES, FEATURE_DIM, CAMERA_INDEX, MIN_FRAMES,
)

# ══════════════════════════════════════════════════════════════════════════════
# Utility helpers
# ══════════════════════════════════════════════════════════════════════════════

def sample_path(word: str, speaker: int, idx: int) -> Path:
    return DATA_PATH / word / f"speaker_{speaker}" / str(idx) / "data.npy"


def existing_indices(word: str, speaker: int) -> list[int]:
    """Sorted list of sample indices that already exist on disk."""
    return sorted(
        i for i in range(SAMPLES_PER_SPEAKER)
        if sample_path(word, speaker, i).exists()
    )


def missing_indices(word: str, speaker: int) -> list[int]:
    saved = set(existing_indices(word, speaker))
    return [i for i in range(SAMPLES_PER_SPEAKER) if i not in saved]


def delete_sample(word: str, speaker: int, idx: int) -> bool:
    p = sample_path(word, speaker, idx)
    if p.exists():
        os.remove(p)
        return True
    return False


def extract_lips(landmarks) -> np.ndarray:
    """Center-normalised (x, y, z) for each lip landmark → shape (63,)."""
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


# ── Progress table ─────────────────────────────────────────────────────────────

def print_progress_table(highlight_speaker: int | None = None):
    col_w = max(len(w) for w in WORDS) + 2
    header = f"  {'Word':<{col_w}}"
    for s in range(NUM_SPEAKERS):
        tag = f"*S{s}*" if s == highlight_speaker else f" S{s} "
        header += f"  {tag}"
    header += "   Total"
    print(header)
    print("  " + "─" * (col_w + NUM_SPEAKERS * 7 + 10))

    total_recorded = 0
    total_needed   = len(WORDS) * NUM_SPEAKERS * SAMPLES_PER_SPEAKER

    for word in WORDS:
        counts = [len(existing_indices(word, s)) for s in range(NUM_SPEAKERS)]
        total  = sum(counts)
        total_recorded += total
        full   = SAMPLES_PER_SPEAKER * NUM_SPEAKERS
        done   = "✓" if total == full else " "
        row    = f"  {word:<{col_w}}"
        for c in counts:
            bar = "█" if c == SAMPLES_PER_SPEAKER else ("▓" if c > 0 else "░")
            row += f"  {c:>2}{bar} "
        row += f"  {total:>3}/{full} {done}"
        print(row)

    pct = total_recorded / total_needed * 100 if total_needed else 0
    print(f"\n  Overall: {total_recorded}/{total_needed} ({pct:.1f}%)\n")


# ══════════════════════════════════════════════════════════════════════════════
# Initialise directories
# ══════════════════════════════════════════════════════════════════════════════

for _word in WORDS:
    for _s in range(NUM_SPEAKERS):
        for _i in range(SAMPLES_PER_SPEAKER):
            sample_path(_word, _s, _i).parent.mkdir(parents=True, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# MediaPipe
# ══════════════════════════════════════════════════════════════════════════════

mp_face_mesh = mp.solutions.face_mesh
face_mesh    = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
)

# ══════════════════════════════════════════════════════════════════════════════
# Startup — speaker selection
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "═" * 55)
print("   LIP READING  —  DATA COLLECTION STUDIO")
print("═" * 55 + "\n")
print_progress_table()

while True:
    try:
        speaker = int(input(f"  Enter speaker ID (0 – {NUM_SPEAKERS - 1}): ").strip())
        if 0 <= speaker < NUM_SPEAKERS:
            break
        print(f"  Please enter a number between 0 and {NUM_SPEAKERS - 1}.")
    except (ValueError, EOFError):
        print("  Invalid input — try again.")

print(f"\n  Recording as: Speaker {speaker}")
print("  ─────────────────────────────────────────────")
print("  SPACE  →  start / stop a recording")
print("  U      →  undo last save  (or cancel current take)")
print("  Q      →  quit  (progress is always saved)")
print("  ─────────────────────────────────────────────\n")

# ══════════════════════════════════════════════════════════════════════════════
# Camera
# ══════════════════════════════════════════════════════════════════════════════

cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print(f"  ERROR: Cannot open camera {CAMERA_INDEX}.")
    print("  Edit CAMERA_INDEX in config.py  (0 = built-in, 1 = external, ...)")

    sys.exit(1)

# ══════════════════════════════════════════════════════════════════════════════
# UI drawing helper
# ══════════════════════════════════════════════════════════════════════════════

def draw_ui(frame, word, speaker, target_idx, session_done, recording, n_frames):
    h, w = frame.shape[:2]

    # Dark header bar
    cv2.rectangle(frame, (0, 0), (w, 190), (22, 22, 22), -1)

    # Word label
    cv2.putText(frame, f"WORD: {word.upper()}", (20, 50),
                cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 165, 255), 2)

    # Speaker / sample info
    cv2.putText(frame,
                f"Speaker {speaker}  |  Sample {target_idx + 1}/{SAMPLES_PER_SPEAKER}  |  Session: {session_done} saved",
                (20, 92), cv2.FONT_HERSHEY_DUPLEX, 0.62, (200, 200, 200), 1)

    if recording:
        # Red border + recording label
        cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 200), 3)
        cv2.putText(frame,
                    ">>> RECORDING <<<  SPACE=stop  U=cancel take",
                    (20, 135), cv2.FONT_HERSHEY_DUPLEX, 0.66, (0, 50, 255), 2)
        cv2.putText(frame, f"Frames captured: {n_frames}",
                    (20, 168), cv2.FONT_HERSHEY_DUPLEX, 0.58, (180, 180, 180), 1)
    else:
        cv2.putText(frame,
                    "SPACE=start rec  |  U=undo last  |  Q=quit",
                    (20, 135), cv2.FONT_HERSHEY_DUPLEX, 0.66, (0, 210, 80), 1)
        saved_count = len(existing_indices(word, speaker))
        cv2.putText(frame, f"Saved: {saved_count}/{SAMPLES_PER_SPEAKER}",
                    (20, 168), cv2.FONT_HERSHEY_DUPLEX, 0.58, (180, 180, 180), 1)


# ══════════════════════════════════════════════════════════════════════════════
# Main collection loop
# ══════════════════════════════════════════════════════════════════════════════

for word in WORDS:
    miss = missing_indices(word, speaker)

    if not miss:
        print(f"  [{word:<12}] All {SAMPLES_PER_SPEAKER} samples exist — skipping.")
        continue

    print(f"\n{'═' * 55}")
    existing_count = SAMPLES_PER_SPEAKER - len(miss)
    print(f"  WORD: {word.upper():<12}  "
          f"Existing: {existing_count}/{SAMPLES_PER_SPEAKER}  "
          f"Remaining: {len(miss)}")
    print(f"  Missing indices: {miss}")
    print(f"{'═' * 55}")

    missing_queue = list(miss)   # ordered queue of sample indices to record
    session_done  = 0            # samples saved in this run

    # ── Per-word recording loop ────────────────────────────────────────────────
    while missing_queue:
        target_idx = missing_queue[0]
        seq        = []
        recording  = False
        action     = None   # 'saved' | 'quit' | 'undo' | 'retry'

        # ── Per-sample event loop ──────────────────────────────────────────────
        while action is None:
            ret, frame = cap.read()
            if not ret:
                continue
            frame = cv2.flip(frame, 1)
            key   = cv2.waitKey(1) & 0xFF
            h, w  = frame.shape[:2]

            # ── Keys ──────────────────────────────────────────────────────────
            if key == ord('q'):
                action = 'quit'

            elif key == ord('u'):
                if recording:
                    # Cancel this take — do not save, retry same index
                    action = 'retry'
                    print(f"  [CANCEL] Take cancelled. Retrying sample {target_idx + 1}.")
                else:
                    action = 'undo'

            elif key == ord(' '):
                if not recording:
                    recording = True
                    seq       = []
                    print(f"  REC >> '{word}' speaker_{speaker} "
                          f"sample {target_idx + 1}/{SAMPLES_PER_SPEAKER}")
                else:
                    # Stop button pressed
                    if len(seq) < MIN_FRAMES:
                        print(f"  [SHORT] {len(seq)} frames recorded "
                              f"(minimum {MIN_FRAMES}). Try again.")
                        recording = False
                        seq       = []
                    else:
                        action = 'saved'

            # ── Extract landmarks when recording ──────────────────────────────
            if recording and action is None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = face_mesh.process(rgb)
                if res.multi_face_landmarks:
                    lm = res.multi_face_landmarks[0].landmark
                    seq.append(extract_lips(lm))
                    for idx in LIP_INDICES:
                        cx_px = int(lm[idx].x * w)
                        cy_px = int(lm[idx].y * h)
                        cv2.circle(frame, (cx_px, cy_px), 2, (0, 255, 0), -1)
                else:
                    # Face not detected: store a zero frame to keep sequence aligned
                    seq.append(np.zeros(FEATURE_DIM, dtype=np.float32))

            # ── Draw UI ───────────────────────────────────────────────────────
            draw_ui(frame, word, speaker, target_idx, session_done,
                    recording, len(seq))
            cv2.imshow(f"Lip Data Studio  —  Speaker {speaker}", frame)
        
        # ── Handle action ──────────────────────────────────────────────────────
        if action == 'quit':
            cap.release()
            cv2.destroyAllWindows()
            print(f"\n  [QUIT] Progress saved. Run again to resume from where you left off.")
            print_progress_table(highlight_speaker=speaker)
            sys.exit(0)

        elif action == 'saved':
            save_path = sample_path(word, speaker, target_idx)
            np.save(save_path, np.array(seq, dtype=np.float32))
            print(f"  [SAVED] '{word}' speaker_{speaker} "
                  f"sample {target_idx + 1}/{SAMPLES_PER_SPEAKER} | {len(seq)} frames")
            missing_queue.pop(0)
            session_done += 1

        elif action == 'undo':
            saved_list = existing_indices(word, speaker)
            if saved_list:
                last = saved_list[-1]
                delete_sample(word, speaker, last)
                print(f"  [UNDO] Deleted '{word}' speaker_{speaker} sample {last + 1}.")
                # Re-insert at the front of the queue if not already there
                if last not in missing_queue:
                    missing_queue.insert(0, last)
                # Also ensure the current target_idx is at [0]
                # (it was never saved, so it's still in the queue)
            else:
                print("  [UNDO] Nothing to undo — no saved samples for this word/speaker.")
            # Do NOT pop missing_queue[0] — same target_idx next iteration

        # action == 'retry': no queue changes, same target_idx next iteration

# ══════════════════════════════════════════════════════════════════════════════
# Cleanup
# ══════════════════════════════════════════════════════════════════════════════

cap.release()
cv2.destroyAllWindows()

print("\n" + "═" * 55)
print("   DATA COLLECTION COMPLETE")
print("═" * 55)
print_progress_table(highlight_speaker=speaker)
