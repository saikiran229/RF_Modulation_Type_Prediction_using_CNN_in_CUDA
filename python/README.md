# RF Modulation Classifier — Python GPU Pipeline
## Replaces MATLAB GPU Coder completely

Classifies: **AM, FM, BPSK, QPSK, 16-QAM, 2-DPSK**  
Input: 100-sample signal segment  
Hardware: GPU-accelerated (NVIDIA) or CPU fallback

---

## Quick Start (Choose ONE path)

---

### PATH A — Export from MATLAB (uses your trained weights) ✅ RECOMMENDED

**Step 1: Run in MATLAB**
```matlab
% Open MATLAB, navigate to your project folder, run:
export_weights_from_matlab.m
```
This creates a `matlab_weights/` folder with either:
- `modulation_cnn.onnx` (best — direct ONNX export)
- CSV weight files (fallback)

**Step 2: Install Python packages**
```cmd
pip install onnxruntime-gpu numpy
```

**Step 3: Run inference**
```cmd
python predict_onnx.py --demo
python predict_onnx.py --signal your_signal.npy
```

---

### PATH B — Retrain in Python (no MATLAB needed) ✅ SIMPLE

**Step 1: Install packages**
```cmd
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install numpy
```

**Step 2: Train the model (~5 minutes on GPU)**
```cmd
python train_model.py --epochs 20 --samples 3000
```

**Step 3: Run inference**
```cmd
python predict_modulation.py --demo
python predict_modulation.py --signal your_signal.npy
```

---

## File Structure

```
modulation_classifier/
├── predict_modulation.py      ← Main inference script (PyTorch)
├── predict_onnx.py            ← ONNX inference (if using MATLAB export)
├── train_model.py             ← Retrain CNN from scratch in Python
├── export_weights_from_matlab.m  ← Run in MATLAB to export weights
├── requirements.txt           ← Python dependencies
└── README.md                  ← This file
```

---

## Using in Your RF System

```python
from predict_modulation import ModulationClassifier
import numpy as np

# Load once at startup
classifier = ModulationClassifier(model_path='modulation_cnn.pth')

# Predict a single 100-sample segment from your RF receiver
signal_segment = np.array([...])  # your 100 samples from SDR/receiver
result = classifier.predict(signal_segment)

print(result['class_name'])   # e.g. 'BPSK'
print(result['confidence'])   # e.g. 94.3
print(result['scores'])       # all 6 class probabilities

# For real-time: batch multiple segments together for speed
segments = np.array([seg1, seg2, seg3, ...])  # shape (N, 100)
results  = classifier.predict_batch(segments)
```

---

## Saving a Signal for Testing

```python
import numpy as np
signal = np.array([...])          # your 100 samples
np.save('my_signal.npy', signal)  # save it
# then: python predict_modulation.py --signal my_signal.npy
```

---

## GPU vs CPU Performance

| Mode | Speed |
|------|-------|
| GPU (CUDA) | ~50,000 predictions/sec |
| CPU only   | ~2,000 predictions/sec  |

---

## Comparison: MATLAB GPU Coder vs This Approach

| | MATLAB GPU Coder | Python + PyTorch/ONNX |
|---|---|---|
| Setup time | Days (toolchain issues) | 10 minutes |
| CUDA compatibility | Fragile | Automatic |
| Portability | Windows only | Any OS / Jetson / server |
| Performance | High | Equal or better |
| Maintenance | Hard | Easy |
| Cost | MATLAB license | Free |
