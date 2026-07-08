"""
predict_torch.py
================
GPU-accelerated RF Modulation Classifier
Loads your MATLAB-exported ONNX model using PyTorch (no ONNX Runtime needed)

Classes: 16QAM, AM, BPSK, FM, QPSK

Usage:
    python predict_torch.py --demo
    python predict_torch.py --signal your_signal.npy
"""

import numpy as np
import torch
import torch.nn as nn
import onnx
from onnx2torch import convert
import argparse
import os

# Must match MATLAB training order exactly
CLASS_NAMES = ['16QAM', 'AM', 'BPSK', 'FM', 'QPSK']


def load_model(onnx_path='modulation_cnn.onnx'):
    """Load ONNX model into PyTorch and move to GPU."""

    if not os.path.exists(onnx_path):
        print(f"ERROR: Model file not found: {onnx_path}")
        exit(1)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if device.type == 'cuda':
        print(f"Running on: GPU (CUDA) - {torch.cuda.get_device_name(0)} ✓")
    else:
        print("Running on: CPU (no GPU found)")

    print(f"Loading model: {onnx_path}")
    onnx_model = onnx.load(onnx_path)
    model      = convert(onnx_model)
    model      = model.to(device)
    model.eval()
    print("Model loaded successfully!")

    return model, device


def predict(model, device, signal: np.ndarray) -> dict:
    """
    Predict modulation type from a 100-sample signal segment.

    Args:
        signal: numpy array of 100 samples (float64 or float32)

    Returns:
        dict with class_name, confidence, scores
    """
    signal = np.array(signal, dtype=np.float32).flatten()
    if len(signal) != 100:
        raise ValueError(f"Expected 100 samples, got {len(signal)}")

    # Shape: [BatchSize=1, Channels=1, Height=100, Width=1]
    x = torch.tensor(signal.reshape(1, 1, 100, 1)).to(device)

    with torch.no_grad():
        logits = model(x)
        probs  = torch.softmax(logits, dim=1).cpu().numpy()[0]

    class_idx  = int(np.argmax(probs))
    confidence = float(probs[class_idx]) * 100

    return {
        'class_index': class_idx,
        'class_name':  CLASS_NAMES[class_idx],
        'confidence':  confidence,
        'scores':      {CLASS_NAMES[i]: float(probs[i]) * 100 for i in range(len(CLASS_NAMES))}
    }


def generate_test_signal(modulation='AM'):
    """Generate a synthetic 100-sample test signal (same params as your MATLAB scripts)."""
    Fs = 10000
    fc = 1000
    fm = 100
    t  = np.arange(100) / Fs

    if modulation == 'AM':
        sig = (1 + 0.8 * np.cos(2*np.pi*fm*t)) * np.cos(2*np.pi*fc*t)
    elif modulation == 'FM':
        beta = 200 / fm
        sig  = np.cos(2*np.pi*fc*t + beta * np.sin(2*np.pi*fm*t))
    elif modulation == 'BPSK':
        b   = np.random.choice([-1, 1])
        sig = b * np.cos(2*np.pi*fc*t)
    elif modulation == 'QPSK':
        I   = np.random.choice([-1, 1])
        Q   = np.random.choice([-1, 1])
        sig = I*np.cos(2*np.pi*fc*t) - Q*np.sin(2*np.pi*fc*t)
    elif modulation == '16QAM':
        I   = np.random.choice([-3, -1, 1, 3])
        Q   = np.random.choice([-3, -1, 1, 3])
        sig = I*np.cos(2*np.pi*fc*t) - Q*np.sin(2*np.pi*fc*t)
    else:
        raise ValueError(f"Unknown modulation: {modulation}")

    # Add AWGN noise at 15 dB SNR (same as your MATLAB scripts)
    sp    = np.mean(sig**2)
    np_   = sp / (10**(15/10))
    noise = np.sqrt(np_) * np.random.randn(100)
    return sig + noise


def main():
    parser = argparse.ArgumentParser(description='RF Modulation Classifier (PyTorch)')
    parser.add_argument('--onnx',   type=str, default='modulation_cnn.onnx',
                        help='Path to ONNX model')
    parser.add_argument('--signal', type=str,
                        help='Path to .npy file with 100-sample signal')
    parser.add_argument('--demo',   action='store_true',
                        help='Test all 5 modulation types')
    args = parser.parse_args()

    model, device = load_model(args.onnx)

    if args.demo:
        print("\n" + "="*55)
        print("  DEMO: Testing all 5 modulation types")
        print("="*55)

        correct = 0
        for mod in CLASS_NAMES:
            signal = generate_test_signal(mod)
            result = predict(model, device, signal)
            status = "✓" if result['class_name'] == mod else "✗"
            if result['class_name'] == mod:
                correct += 1
            print(f"\n[{status}] True: {mod:8s} → Predicted: {result['class_name']:8s} "
                  f"({result['confidence']:.1f}%)")
            for name, score in result['scores'].items():
                bar = '█' * int(score / 5)
                print(f"      {name:8s}: {bar:<20s} {score:5.1f}%")

        print(f"\n{'='*55}")
        print(f"  Result: {correct}/{len(CLASS_NAMES)} correct on synthetic signals")
        print(f"{'='*55}")

    elif args.signal:
        if not os.path.exists(args.signal):
            print(f"ERROR: Signal file not found: {args.signal}")
            return
        signal = np.load(args.signal).flatten()
        result = predict(model, device, signal)
        print(f"\n{'='*40}")
        print(f"  Predicted: {result['class_name']}")
        print(f"  Confidence: {result['confidence']:.1f}%")
        print(f"{'='*40}")
        print("\nAll class scores:")
        for name, score in result['scores'].items():
            bar = '█' * int(score / 5)
            print(f"  {name:8s}: {bar:<20s} {score:5.1f}%")

    else:
        print("\nUsage:")
        print("  python predict_torch.py --demo")
        print("  python predict_torch.py --signal your_signal.npy")


if __name__ == '__main__':
    main()
