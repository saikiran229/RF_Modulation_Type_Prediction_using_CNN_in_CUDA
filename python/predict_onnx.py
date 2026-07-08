"""
predict_onnx.py
===============
GPU-accelerated RF Modulation Classifier using ONNX Runtime
Classes: 16QAM, AM, BPSK, FM, QPSK (matches your MATLAB trained model exactly)

Usage:
    python predict_onnx.py --demo
    python predict_onnx.py --signal your_signal.npy
"""

import numpy as np
import argparse
import os

# Must match MATLAB training order exactly
CLASS_NAMES = ['16QAM', 'AM', 'BPSK', 'FM', 'QPSK']


def load_session(onnx_path='modulation_cnn.onnx'):
    try:
        import onnxruntime as ort
    except ImportError:
        print("ERROR: onnxruntime not installed.")
        print("Run: pip install onnxruntime-gpu")
        exit(1)

    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    session   = ort.InferenceSession(onnx_path, providers=providers)
    used      = session.get_providers()[0]

    if used == 'CUDAExecutionProvider':
        print("Running on: GPU (CUDA) ✓")
    else:
        print("Running on: CPU (GPU not available)")

    return session


def predict(session, signal: np.ndarray) -> dict:
    """
    Predict modulation type from a 100-sample signal segment.
    Input:  numpy array of 100 samples
    Output: dict with class_name, confidence, scores
    """
    signal = np.array(signal, dtype=np.float32).flatten()
    if len(signal) != 100:
        raise ValueError(f"Expected 100 samples, got {len(signal)}")

    # MATLAB model expects shape: [BatchSize, 1, 100, 1]
    x = signal.reshape(1, 1, 100, 1)

    input_name = session.get_inputs()[0].name
    outputs    = session.run(None, {input_name: x})
    logits     = outputs[0][0]

    # Softmax to get probabilities
    e     = np.exp(logits - np.max(logits))
    probs = e / e.sum()

    class_idx  = int(np.argmax(probs))
    confidence = float(probs[class_idx]) * 100

    return {
        'class_index': class_idx,
        'class_name':  CLASS_NAMES[class_idx],
        'confidence':  confidence,
        'scores':      {CLASS_NAMES[i]: float(probs[i]) * 100 for i in range(len(CLASS_NAMES))}
    }


def generate_test_signal(modulation='AM'):
    """Generate a synthetic 100-sample test signal with AWGN noise (15 dB SNR)."""
    Fs = 10000
    fc = 1000
    fm = 100
    t  = np.arange(100) / Fs

    if modulation == 'AM':
        sig = (1 + 0.8 * np.cos(2*np.pi*fm*t)) * np.cos(2*np.pi*fc*t)

    elif modulation == 'FM':
        beta = 200 / fm
        sig  = np.cos(2*np.pi*fc*t + beta*np.sin(2*np.pi*fm*t))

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

    # Add AWGN (15 dB SNR, same as your MATLAB scripts)
    sp    = np.mean(sig**2)
    np_   = sp / (10**(15/10))
    noise = np.sqrt(np_) * np.random.randn(100)
    return sig + noise


def main():
    parser = argparse.ArgumentParser(description='RF Modulation Classifier')
    parser.add_argument('--onnx',   type=str, default='modulation_cnn.onnx',
                        help='Path to ONNX model file')
    parser.add_argument('--signal', type=str,
                        help='Path to .npy file with 100-sample signal')
    parser.add_argument('--demo',   action='store_true',
                        help='Test all 5 modulation types with synthetic signals')
    args = parser.parse_args()

    if not os.path.exists(args.onnx):
        print(f"ERROR: Model file not found: {args.onnx}")
        return

    print(f"Loading model: {args.onnx}")
    session = load_session(args.onnx)

    if args.demo:
        print("\n" + "="*55)
        print("  DEMO: Testing all 5 modulation types")
        print("="*55)

        correct = 0
        for mod in CLASS_NAMES:
            signal = generate_test_signal(mod)
            result = predict(session, signal)
            status = "✓" if result['class_name'] == mod else "✗"
            if result['class_name'] == mod:
                correct += 1
            print(f"\n[{status}] True: {mod:8s} → Predicted: {result['class_name']:8s} "
                  f"({result['confidence']:.1f}%)")
            for name, score in result['scores'].items():
                bar = '█' * int(score / 5)
                print(f"      {name:8s}: {bar:<20s} {score:5.1f}%")

        print(f"\n{'='*55}")
        print(f"  Result: {correct}/{len(CLASS_NAMES)} correct")
        print(f"{'='*55}")

    elif args.signal:
        if not os.path.exists(args.signal):
            print(f"ERROR: Signal file not found: {args.signal}")
            return
        signal = np.load(args.signal).flatten()
        result = predict(session, signal)
        print(f"\n{'='*40}")
        print(f"  Predicted: {result['class_name']}")
        print(f"  Confidence: {result['confidence']:.1f}%")
        print(f"{'='*40}")
        print("\nAll scores:")
        for name, score in result['scores'].items():
            bar = '█' * int(score / 5)
            print(f"  {name:8s}: {bar:<20s} {score:5.1f}%")

    else:
        print("\nUsage:")
        print("  python predict_onnx.py --demo")
        print("  python predict_onnx.py --signal your_signal.npy")


if __name__ == '__main__':
    main()
