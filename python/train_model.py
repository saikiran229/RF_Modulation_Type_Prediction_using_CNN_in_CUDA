"""
train_model.py
==============
Trains the Modulation CNN from scratch using Python-generated data
(same parameters as your MATLAB signal generation scripts).

Run this if you cannot export weights from MATLAB.

Usage:
    python train_model.py
    python train_model.py --epochs 30 --samples 5000
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import argparse
import time

from predict_modulation import ModulationCNN, CLASS_NAMES, generate_test_signal

# ── Dataset ───────────────────────────────────────────────────────────────────
class ModulationDataset(Dataset):
    def __init__(self, samples_per_class=3000, snr_db=15):
        print(f"Generating training data ({samples_per_class} samples per class)...")
        self.signals = []
        self.labels  = []

        Fs = 10000
        fc = 1000
        fm = 100

        for label, mod in enumerate(CLASS_NAMES):
            for _ in range(samples_per_class):

                # Use random SNR between 5-20 dB for robustness
                snr = np.random.uniform(5, 20)
                t   = np.arange(100) / Fs

                if mod == 'AM':
                    m      = np.random.uniform(0.5, 1.0)
                    signal = (1 + m * np.cos(2 * np.pi * fm * t)) * np.cos(2 * np.pi * fc * t)

                elif mod == 'FM':
                    freq_dev = np.random.uniform(100, 300)
                    beta     = freq_dev / fm
                    signal   = np.cos(2 * np.pi * fc * t + beta * np.sin(2 * np.pi * fm * t))

                elif mod == 'BPSK':
                    bit    = np.random.choice([-1, 1])
                    signal = bit * np.cos(2 * np.pi * fc * t)

                elif mod == 'QPSK':
                    I      = np.random.choice([-1, 1])
                    Q      = np.random.choice([-1, 1])
                    signal = I * np.cos(2 * np.pi * fc * t) - Q * np.sin(2 * np.pi * fc * t)

                elif mod == '16-QAM':
                    I      = np.random.choice([-3, -1, 1, 3])
                    Q      = np.random.choice([-3, -1, 1, 3])
                    signal = I * np.cos(2 * np.pi * fc * t) - Q * np.sin(2 * np.pi * fc * t)

                elif mod == '2-DPSK':
                    phase  = np.random.choice([0, np.pi])
                    signal = np.cos(2 * np.pi * fc * t + phase)

                # Add AWGN
                sp    = np.mean(signal ** 2)
                np_   = sp / (10 ** (snr / 10))
                noise = np.sqrt(np_) * np.random.randn(100)
                signal = signal + noise

                # Normalize
                mx = np.max(np.abs(signal))
                if mx > 0:
                    signal = signal / mx

                self.signals.append(signal.astype(np.float32))
                self.labels.append(label)

        self.signals = np.array(self.signals)
        self.labels  = np.array(self.labels)
        print(f"Dataset ready: {len(self.signals)} total samples")

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        x = torch.tensor(self.signals[idx]).unsqueeze(0)  # (1, 100)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


# ── Training Loop ─────────────────────────────────────────────────────────────
def train(epochs=20, samples_per_class=3000, batch_size=64, lr=0.001):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nTraining on: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Dataset
    dataset    = ModulationDataset(samples_per_class=samples_per_class)
    train_size = int(0.85 * len(dataset))
    val_size   = len(dataset) - train_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)

    # Model
    model     = ModulationCNN(num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    best_val_acc = 0.0

    print(f"\nStarting training for {epochs} epochs...")
    print("="*60)

    for epoch in range(1, epochs + 1):
        # Training
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
        t0 = time.time()

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out  = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

            train_loss    += loss.item() * len(y)
            preds          = out.argmax(dim=1)
            train_correct += (preds == y).sum().item()
            train_total   += len(y)

        # Validation
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y  = x.to(device), y.to(device)
                out   = model(x)
                preds = out.argmax(dim=1)
                val_correct += (preds == y).sum().item()
                val_total   += len(y)

        train_acc = train_correct / train_total * 100
        val_acc   = val_correct   / val_total   * 100
        avg_loss  = train_loss / train_total
        elapsed   = time.time() - t0

        print(f"Epoch {epoch:3d}/{epochs} | "
              f"Loss: {avg_loss:.4f} | "
              f"Train: {train_acc:.1f}% | "
              f"Val: {val_acc:.1f}% | "
              f"Time: {elapsed:.1f}s")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'modulation_cnn.pth')
            print(f"  → Saved best model (val_acc={val_acc:.1f}%)")

        scheduler.step()

    print("="*60)
    print(f"\nTraining complete. Best validation accuracy: {best_val_acc:.1f}%")
    print("Model saved to: modulation_cnn.pth")
    print("\nNow run: python predict_modulation.py --demo")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs',  type=int, default=20,   help='Number of training epochs')
    parser.add_argument('--samples', type=int, default=3000, help='Samples per class')
    parser.add_argument('--batch',   type=int, default=64,   help='Batch size')
    parser.add_argument('--lr',      type=float, default=0.001, help='Learning rate')
    args = parser.parse_args()

    train(epochs=args.epochs,
          samples_per_class=args.samples,
          batch_size=args.batch,
          lr=args.lr)
