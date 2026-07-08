"""
predict_modulation.py
=====================
GPU-accelerated RF Modulation Classifier
Classifies: AM, FM, BPSK, QPSK, 16-QAM, 2-DPSK

Usage:
    python predict_modulation.py --signal your_signal.npy
    python predict_modulation.py --demo   (runs with a synthetic test signal)
"""

import numpy as np
import torch
import torch.nn as nn
import argparse
import os

# ── Class labels (must match MATLAB training order) ──────────────────────────
CLASS_NAMES = ['AM', 'FM', 'BPSK', 'QPSK', '16-QAM', '2-DPSK']

# ── CNN Architecture (mirrors the MATLAB trainedModulationCNN) ───────────────
class ModulationCNN(nn.Module):
    """
    1D CNN for RF modulation classification.
    Input:  (batch, 1, 100) — 100-sample signal segment
    Output: (batch, 6)      — class scores
    """
    def __init__(self, num_classes=6):
        super(ModulationCNN, self).__init__()

        self.features = nn.Sequential(
            # Block 1
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),          # 100 -> 50

            # Block 2
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),          # 50 -> 25

            # Block 3
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),          # 25 -> 12 (floor)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 12, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ── Inference Engine ──────────────────────────────────────────────────────────
class ModulationClassifier:
    def __init__(self, model_path='modulation_cnn.pth', device=None):
        # Auto-select GPU if available
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        print(f"Using device: {self.device}")
        if self.device.type == 'cuda':
            print(f"GPU: {torch.cuda.get_device_name(0)}")

        self.model = ModulationCNN(num_classes=len(CLASS_NAMES))

        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint)
            print(f"Loaded weights from: {model_path}")
        else:
            print(f"WARNING: No weights file found at '{model_path}'.")
            print("Run export_from_matlab.m first, or train using train_model.py")

        self.model.to(self.device)
        self.model.eval()

    def predict(self, signal_segment: np.ndarray) -> dict:
        """
        Predict modulation type from a 100-sample signal segment.

        Args:
            signal_segment: numpy array of shape (100,) or (100,1) — float64

        Returns:
            dict with keys: 'class_name', 'class_index', 'confidence', 'scores'
        """
        # Validate input
        signal = np.array(signal_segment, dtype=np.float32).flatten()
        if len(signal) != 100:
            raise ValueError(f"Expected 100 samples, got {len(signal)}")

        # Reshape to (1, 1, 100): batch=1, channels=1, length=100
        x = torch.tensor(signal).unsqueeze(0).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(x)
            probs  = torch.softmax(logits, dim=1).cpu().numpy()[0]

        class_idx  = int(np.argmax(probs))
        confidence = float(probs[class_idx]) * 100

        return {
            'class_index': class_idx,
            'class_name':  CLASS_NAMES[class_idx],
            'confidence':  confidence,
            'scores':      {CLASS_NAMES[i]: float(probs[i]) * 100 for i in range(len(CLASS_NAMES))}
        }

    def predict_batch(self, signals: np.ndarray) -> list:
        """
        Predict on multiple segments at once (faster for bulk processing).

        Args:
            signals: numpy array of shape (N, 100)

        Returns:
            list of dicts
        """
        signals = np.array(signals, dtype=np.float32)
        if signals.ndim == 1:
            signals = signals.reshape(1, -1)

        x = torch.tensor(signals).unsqueeze(1).to(self.device)  # (N, 1, 100)

        with torch.no_grad():
            logits = self.model(x)
            probs  = torch.softmax(logits, dim=1).cpu().numpy()

        results = []
        for i in range(len(probs)):
            class_idx  = int(np.argmax(probs[i]))
            confidence = float(probs[i][class_idx]) * 100
            results.append({
                'class_index': class_idx,
                'class_name':  CLASS_NAMES[class_idx],
                'confidence':  confidence,
                'scores':      {CLASS_NAMES[j]: float(probs[i][j]) * 100 for j in range(len(CLASS_NAMES))}
            })
        return results


# ── Signal Generators (same parameters as your MATLAB scripts) ────────────────
def generate_test_signal(modulation='AM'):
    """Generate a clean 100-sample test signal matching your MATLAB parameters."""
    Fs = 10000
    fc = 1000
    fm = 100
    t  = np.arange(100) / Fs

    if modulation == 'AM':
        m = 0.8
        signal = (1 + m * np.cos(2 * np.pi * fm * t)) * np.cos(2 * np.pi * fc * t)

    elif modulation == 'FM':
        freq_dev = 200
        beta     = freq_dev / fm
        signal   = np.cos(2 * np.pi * fc * t + beta * np.sin(2 * np.pi * fm * t))

    elif modulation == 'BPSK':
        bit = np.random.randint(0, 2) * 2 - 1  # single bit for 100 samples
        signal = bit * np.cos(2 * np.pi * fc * t)

    elif modulation == 'QPSK':
        I = np.random.choice([-1, 1])
        Q = np.random.choice([-1, 1])
        signal = I * np.cos(2 * np.pi * fc * t) - Q * np.sin(2 * np.pi * fc * t)

    elif modulation == '16-QAM':
        I = np.random.choice([-3, -1, 1, 3])
        Q = np.random.choice([-3, -1, 1, 3])
        signal = I * np.cos(2 * np.pi * fc * t) - Q * np.sin(2 * np.pi * fc * t)

    elif modulation == '2-DPSK':
        phase  = np.random.choice([0, np.pi])
        signal = np.cos(2 * np.pi * fc * t + phase)

    else:
        raise ValueError(f"Unknown modulation: {modulation}")

    # Add AWGN noise (15 dB SNR, same as your MATLAB scripts)
    signal_power = np.mean(signal ** 2)
    noise_power  = signal_power / (10 ** (15 / 10))
    noise        = np.sqrt(noise_power) * np.random.randn(100)
    return signal + noise


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='RF Modulation Classifier')
    parser.add_argument('--signal',  type=str, help='Path to .npy file with 100-sample signal')
    parser.add_argument('--model',   type=str, default='modulation_cnn.pth', help='Path to model weights')
    parser.add_argument('--demo',    action='store_true', help='Run demo with all 6 modulation types')
    args = parser.parse_args()

    classifier = ModulationClassifier(model_path=args.model)

    if args.demo:
        print("\n" + "="*55)
        print("  DEMO: Testing all 6 modulation types")
        print("="*55)
        for mod in CLASS_NAMES:
            signal = generate_test_signal(mod)
            result = classifier.predict(signal)
            status = "✓" if result['class_name'] == mod else "✗"
            print(f"\n[{status}] True: {mod:8s} → Predicted: {result['class_name']:8s} "
                  f"({result['confidence']:.1f}%)")
            for name, score in result['scores'].items():
                bar = '█' * int(score / 5)
                print(f"      {name:8s}: {bar:20s} {score:5.1f}%")

    elif args.signal:
        signal = np.load(args.signal).flatten()
        result = classifier.predict(signal)
        print(f"\nPredicted modulation: {result['class_name']}")
        print(f"Confidence: {result['confidence']:.1f}%")
        for name, score in result['scores'].items():
            print(f"  {name:8s}: {score:.1f}%")

    else:
        print("\nNo input specified. Running quick demo with AM signal...")
        signal = generate_test_signal('AM')
        result = classifier.predict(signal)
        print(f"Predicted: {result['class_name']} ({result['confidence']:.1f}%)")
        print("\nTip: Use --demo to test all modulation types")
        print("     Use --signal path/to/signal.npy to classify a real signal")


if __name__ == '__main__':
    main()
