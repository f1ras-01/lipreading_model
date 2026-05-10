import os
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

#WORDS = ["hello", "no", "stop", "help", "play", "pause", "forward", "backward", "please", "thanks"]
WORDS = ["hello", "no", "stop"]
MAX_FRAMES = 50
DATA_PATH = 'LipData'
EPOCHS = 300
LR = 0.001

# ── Load data ──────────────────────────────────────────────
X, y = [], []
for label, word in enumerate(WORDS):
    found = 0
    for sample in range(40):
        path = os.path.join(DATA_PATH, word, str(sample), "data.npy")
        if os.path.exists(path):
            seq = np.load(path)
            seq = seq[:MAX_FRAMES] if len(seq) >= MAX_FRAMES else np.pad(seq, ((0, MAX_FRAMES-len(seq)), (0,0)))
            X.append(seq)
            y.append(label)
            found += 1
    print(f"  {word:<12} → {found} samples loaded")

print(f"\nTotal: {len(X)} samples | {len(WORDS)} classes")

if len(X) == 0:
    print("\nERROR: No data found. Run collect_data.py first!")
    exit()

X = torch.tensor(np.array(X), dtype=torch.float32)
y = torch.tensor(np.array(y), dtype=torch.long)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}\n")

# ── Model ──────────────────────────────────────────────────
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

model = LipNet().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.5)

X_train, y_train = X_train.to(device), y_train.to(device)
X_test, y_test = X_test.to(device), y_test.to(device)

# ── Training loop ──────────────────────────────────────────
print("Starting training...")
best_acc = 0.0

for epoch in range(EPOCHS):
    model.train()
    optimizer.zero_grad()
    loss = criterion(model(X_train), y_train)
    loss.backward()
    optimizer.step()
    scheduler.step()

    if (epoch+1) % 50 == 0:
        model.eval()
        with torch.no_grad():
            preds = torch.max(model(X_test), 1)[1]
            acc = (preds == y_test).float().mean().item() * 100
        print(f"Epoch {epoch+1:>3}/{EPOCHS} | Loss: {loss.item():.4f} | Test Acc: {acc:.1f}%")
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), 'lip_model_best.pth')

torch.save(model.state_dict(), 'lip_model.pth')
print(f"\nDone! Best accuracy: {best_acc:.1f}%")
print("Saved: lip_model.pth + lip_model_best.pth (best checkpoint)")
