import cv2
import mediapipe as mp
import numpy as np
import os

#WORDS = ["hello", "no", "stop", "help", "play", "pause", "forward", "backward", "please", "thanks"]
WORDS = ["hello", "no","please" ]
NUM_SAMPLES = 40
DATA_PATH = 'LipData'

for word in WORDS:
    for i in range(NUM_SAMPLES):
        os.makedirs(os.path.join(DATA_PATH, word, str(i)), exist_ok=True)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)
LIP_INDICES = [61,146,91,181,84,17,314,405,321,375,291,185,40,39,37,0,267,269,270,409,291]

def extract_normalized_lips(landmarks):
    cx = (landmarks[0].x + landmarks[17].x) / 2
    cy = (landmarks[0].y + landmarks[17].y) / 2
    cz = (landmarks[0].z + landmarks[17].z) / 2
    feats = []
    for idx in LIP_INDICES:
        feats.extend([landmarks[idx].x - cx, landmarks[idx].y - cy, landmarks[idx].z - cz])
    return np.array(feats)

cap = cv2.VideoCapture(0)
print("=== DATA COLLECTION STARTED ===")
print(f"Words: {WORDS}")
print(f"Samples per word: {NUM_SAMPLES}")
print("SPACE = start/stop recording | Q = quit\n")

for word in WORDS:
    print(f"\n{'='*40}")
    print(f"  NEXT WORD: {word.upper()}")
    print(f"{'='*40}")
    sample = 0
    while sample < NUM_SAMPLES:
        seq, recording = [], False
        while True:
            ret, frame = cap.read()
            if not ret:
                continue
            frame = cv2.flip(frame, 1)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                exit()

            if key == ord(' '):
                if not recording:
                    recording = True
                    print(f"  REC >> {word} ({sample+1}/{NUM_SAMPLES})")
                else:
                    break

            # UI
            cv2.rectangle(frame, (0,0), (frame.shape[1], 100), (30,30,30), -1)
            cv2.putText(frame, f"WORD: {word.upper()}", (20,45), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0,165,255), 2)
            cv2.putText(frame, f"Sample: {sample+1}/{NUM_SAMPLES}", (20,90), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255,255,255), 2)

            if recording:
                cv2.putText(frame, ">>> RECORDING <<< (SPACE to STOP)", (20,135), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0,0,255), 2)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = face_mesh.process(rgb)
                if res.multi_face_landmarks:
                    lm = res.multi_face_landmarks[0].landmark
                    seq.append(extract_normalized_lips(lm))
                    for idx in LIP_INDICES:
                        h, w, _ = frame.shape
                        cv2.circle(frame, (int(lm[idx].x*w), int(lm[idx].y*h)), 2, (0,255,0), -1)
                else:
                    seq.append(np.zeros(63))
            else:
                cv2.putText(frame, "Press SPACE to START", (20,135), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0,255,0), 2)

            cv2.imshow('Lip Reading - Data Studio', frame)

        if len(seq) < 8:
            print("  Too short! Try again.")
            continue

        np.save(os.path.join(DATA_PATH, word, str(sample), "data.npy"), np.array(seq))
        print(f"  Saved: {word} [{sample+1}/{NUM_SAMPLES}] | {len(seq)} frames")
        sample += 1

cap.release()
cv2.destroyAllWindows()
print("\n=== DATA COLLECTION COMPLETE. LipData is ready. ===")
