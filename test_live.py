import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp

#WORDS = ["hello", "no", "stop", "help", "play", "pause", "forward", "backward", "please", "thanks"]
WORDS = ["hello", "no", "stop"]
MAX_FRAMES = 50
CONFIDENCE_THRESHOLD = 0.40   # below this → shows "?" instead of guessing

class LipNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(63, 128, num_layers=2, batch_first=True,
                          bidirectional=True, dropout=0.3)
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(256, len(WORDS))
    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(self.dropout(out[:, -1, :]))

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = LipNet().to(device)
# Load best checkpoint if available
import os
ckpt = 'lip_model_best.pth' if os.path.exists('lip_model_best.pth') else 'lip_model.pth'
model.load_state_dict(torch.load(ckpt, map_location=device))
model.eval()
print(f"Model loaded from: {ckpt} | Device: {device}")

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
LIP_INDICES = [61,146,91,181,84,17,314,405,321,375,291,185,40,39,37,0,267,269,270,409,291]

def extract(landmarks):
    cx = (landmarks[0].x + landmarks[17].x) / 2
    cy = (landmarks[0].y + landmarks[17].y) / 2
    cz = (landmarks[0].z + landmarks[17].z) / 2
    f = []
    for i in LIP_INDICES:
        f.extend([landmarks[i].x-cx, landmarks[i].y-cy, landmarks[i].z-cz])
    return np.array(f)

cap = cv2.VideoCapture(0)
recording, seq = False, []
result_word, result_conf = "", 0.0
status_text = "Press SPACE to speak"

while True:
    ret, frame = cap.read()
    if not ret:
        continue
    frame = cv2.flip(frame, 1)
    key = cv2.waitKey(1) & 0xFF

    if key == ord(' '):
        if not recording:
            recording, seq = True, []
            status_text = "RECORDING..."
        else:
            recording = False
            if len(seq) >= 5:
                s = np.array(seq)
                s = s[:MAX_FRAMES] if len(s) >= MAX_FRAMES else np.pad(s, ((0, MAX_FRAMES-len(s)), (0,0)))
                t = torch.tensor(s, dtype=torch.float32).unsqueeze(0).to(device)
                with torch.no_grad():
                    logits = model(t)
                    probs = torch.softmax(logits, dim=1)[0]
                    conf, pred = torch.max(probs, 0)
                    result_conf = conf.item()
                    result_word = WORDS[pred.item()] if result_conf >= CONFIDENCE_THRESHOLD else "???"
                status_text = f"=> {result_word.upper()}  ({result_conf*100:.0f}%)"
            else:
                status_text = "Too short!"

    # ── Draw UI ──
    cv2.rectangle(frame, (0,0), (frame.shape[1], 70), (20,20,20), -1)
    color = (0,0,255) if recording else ((0,255,100) if result_word else (200,200,200))
    cv2.putText(frame, status_text, (20,50), cv2.FONT_HERSHEY_DUPLEX, 1.1, color, 2)
    cv2.putText(frame, "SPACE=speak  Q=quit", (20, frame.shape[0]-15),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, (150,150,150), 1)

    if recording:
        res = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cv2.rectangle(frame, (0,0), (frame.shape[1], frame.shape[0]), (0,0,200), 3)
        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            seq.append(extract(lm))
            for i in LIP_INDICES:
                cv2.circle(frame, (int(lm[i].x*frame.shape[1]), int(lm[i].y*frame.shape[0])), 2, (0,0,255), -1)
        else:
            seq.append(np.zeros(63))

    cv2.imshow('Lip Reader', frame)
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
