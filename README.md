# RF Modulation Type Prediction using CNN in CUDA

A real-time RF signal classifier that identifies the **modulation scheme** of an incoming
signal — **AM, FM, BPSK, QPSK, or 16-QAM** — using a Convolutional Neural Network (CNN).
The model is trained in MATLAB, then deployed through a hand-written inference engine in
**C++ (CPU)** and **CUDA (GPU)**, with a portable **Python/PyTorch/ONNX** pipeline as an
alternative to MATLAB's GPU Coder. Built during my internship at Bharat Electronics
Limited (BEL) as part of an RF signal-intelligence pipeline.

---

## Table of Contents
- [Problem Statement](#problem-statement)
- [Project Architecture](#project-architecture)
- [The Model](#the-model)
- [How the Model Learns](#how-the-model-learns)
- [From Trained Model to Real-Time C++/CUDA Inference](#from-trained-model-to-real-time-ccuda-inference)
- [Repository Structure](#repository-structure)
- [Setup & Usage](#setup--usage)
- [Results](#results)
- [Key Engineering Decisions](#key-engineering-decisions)
- [Possible Extensions](#possible-extensions)

---

## Problem Statement

In RF signal intelligence, a receiver often needs to figure out **what kind of
modulation** a captured signal is using before it can be demodulated correctly. Doing
this manually (feature engineering + threshold rules) is brittle in noisy, real-world
conditions. This project treats modulation recognition as a **supervised classification
problem**: given a short raw waveform snippet, predict which of 5 modulation schemes
produced it — even under significant channel noise.

**Input:** 100 raw samples of a captured RF signal
**Output:** predicted class (`16QAM`, `AM`, `BPSK`, `FM`, `QPSK`) + confidence score

---

## Project Architecture

```
 MATLAB                      Export                 C++ / CUDA (deployment)
┌───────────────┐        ┌──────────────┐        ┌─────────────────────────┐
│ Generate       │        │              │        │  Load weights (.bin)    │
│ synthetic RF   │──────▶│ Train CNN    │──────▶│  Forward pass only     │
│ signals (AWGN) │        │ (backprop)   │  .bin  │  (no learning here)    │
└───────────────┘        └──────────────┘        └─────────────────────────┘
                                                              │
                                                    ┌───────────────────────┐
                                                    │ CPU: classifier_cpu.cpp│
                                                    │ GPU: bel_classifier.cu │
                                                    └───────────────────────┘

                          Python (parallel path)
                    ┌────────────────────────────┐
                    │ PyTorch training / ONNX     │
                    │ export → predict_onnx.py    │
                    └────────────────────────────┘
```

The pipeline is split into two clean stages, which is standard practice for any deployed
ML system: **training** (slow, done once, needs a full framework) and **inference**
(fast, done continuously, needs to be lightweight and dependency-free). This separation
is what lets the same trained model run on hardware that has no MATLAB or Python
installed at all.

---

## The Model

The network is a compact 1D CNN (implemented in MATLAB using 2D layers with a height of
1, so the convolutions are effectively 1D over the signal). Input is `1 × 100 × 2`
(100 time samples, 2 channels for I and Q).

| # | Layer | Details | Output shape |
|---|-------|---------|--------------|
| 1 | Input | Raw I/Q signal | 1×100×2 |
| 2 | Conv1 | 16 filters, kernel 5, same padding | 1×100×16 |
| 3 | BatchNorm | normalizes activations | 1×100×16 |
| 4 | ReLU | `max(0, x)` | 1×100×16 |
| 5 | MaxPool | kernel 2, stride 2 | 1×50×16 |
| 6 | Conv2 | 32 filters, kernel 3, same padding | 1×50×32 |
| 7 | BatchNorm | | 1×50×32 |
| 8 | ReLU | | 1×50×32 |
| 9 | MaxPool | kernel 2, stride 2 | 1×25×32 |
| 10 | Conv3 | 64 filters, kernel 3, same padding | 1×25×64 |
| 11 | BatchNorm | | 1×25×64 |
| 12 | ReLU | | 1×25×64 |
| 13 | Fully Connected (fc1) | 1600 → 128 | 128 |
| 14 | ReLU | | 128 |
| 15 | Dropout (p=0.5) | regularization, training only | 128 |
| 16 | Fully Connected (fc2) | 128 → 5 | 5 |
| 17 | Softmax | class probabilities | 5 |
| 18 | Classification | cross-entropy loss | scalar |

**Why this design works for RF signals:**
- **Convolutions** act as learned matched filters — early layers pick up basic waveform
  features (edges, phase transitions, envelope shape); deeper layers combine these into
  higher-level modulation-specific patterns.
- **BatchNorm** keeps activations well-scaled across layers, which speeds up convergence
  and makes training more stable, especially important with noisy, variable-SNR input.
- **MaxPool** progressively shrinks the sequence (100 → 50 → 25), reducing compute while
  keeping the strongest activations — the ones most likely to represent real signal
  structure rather than noise.
- **Dropout** before the final classification layer prevents the fully connected layers
  from overfitting to the specific noise realizations seen during training.

---

## How the Model Learns

Training happens entirely in MATLAB (`matlab/training/train_cnn_04.m`) using the
`trainNetwork` function with the Adam optimizer.

1. **Forward pass:** a batch of signals is pushed through all 18 layers, producing a
   softmax probability distribution over the 5 classes.
2. **Loss:** the classification layer computes cross-entropy loss between the predicted
   distribution and the true label.
3. **Backpropagation:** the gradient of the loss with respect to every trainable
   parameter (every convolution filter weight, every bias, every FC weight) is computed
   via the chain rule, layer by layer, from the output back to the input.
4. **Weight update:** Adam uses these gradients (plus momentum and adaptive per-parameter
   learning rates) to nudge every weight in the direction that reduces the loss:
   ```
   w <- w - learning_rate * Adam(dLoss/dw)
   ```
5. **Iterate:** this repeats over mini-batches of 64 samples, across up to 30 epochs.
   Validation loss is checked every 20 iterations; training stops early if it hasn't
   improved for 5 checks (`ValidationPatience = 5`), and the **best** validation
   checkpoint is kept (`OutputNetwork: best-validation-loss`), not just the last one.

Over many of these small updates, the convolution filters stop being random numbers and
start acting as detectors for real signal structure — e.g. a filter that responds
strongly to BPSK's sharp phase reversals, or one tuned to AM's smooth envelope
variation. This is what "learning" means concretely here: the filters are *shaped by
gradient descent* to minimize classification error, not hand-designed.

Training data is synthetic: `matlab/signal_generation/*.m` generates AM, BPSK, FM, QPSK,
and 16QAM waveforms at a configurable sampling rate and carrier/message frequency, then
adds AWGN at controlled SNR levels — including deliberately harsh, low-SNR cases — so the
model learns to be robust to noisy real-world captures rather than just clean textbook
signals.

---

## From Trained Model to Real-Time C++/CUDA Inference

A trained MATLAB network can't run on embedded/deployment hardware directly, so the
learned parameters are extracted and re-implemented as plain arithmetic:

1. **`matlab/export/export_weights_from_matlab.m`** pulls the weights and biases out of
   the trained network's convolution and fully-connected layers and writes each one to a
   raw binary file of `float32` values (`weights_bin/conv1_W.bin`, `conv1_B.bin`,
   `conv2_W.bin`, ... `fc_W.bin`, `fc_B.bin`).
2. **`cpp/classifier_cpu.cpp`** loads these `.bin` files once at startup, then implements
   the forward pass by hand: manual convolution loops, ReLU, max-pooling, the fully
   connected matrix-multiply, and softmax — no ML framework, no dependencies beyond the
   standard library.
3. **`cuda/bel_classifier.cu`** re-implements the same forward pass as CUDA kernels
   (`conv1_relu`, `pool1`, `conv2_relu`, `pool2`, `conv3_relu`, `fc_layer`), copies the
   weights to GPU memory once, and runs each layer as a parallel kernel launch — one
   thread block per output channel, one thread per output position — for real-time
   throughput.
4. Both engines expose the same interactive interface: type `go` to capture 100 samples
   from a stream (a stand-in for a live SDR/DAQ feed) and get back a predicted class with
   a per-class confidence bar chart printed to the console. The file-based stream is a
   deliberate "hardware swap point" — at BEL, that `ifstream` read is replaced with a
   real DAQ/SDR hardware read, and everything downstream (inference, printing) stays
   identical.

Crucially, **no learning happens in the C++/CUDA code** — it is a fixed-function replay
of the exact computation MATLAB already learned, just implemented without MATLAB's
runtime so it can run standalone, in real time, on deployment hardware.

A parallel **Python pipeline** (`python/`) offers the same capability via PyTorch/ONNX,
useful when portability across OS/hardware (e.g. Jetson boards) matters more than
sticking to MATLAB's toolchain — see `python/README.md` for details.

---

## Repository Structure

```
matlab/
├── signal_generation/   # generates AM/FM/BPSK/QPSK/16QAM signals & datasets with AWGN
├── training/            # train_cnn_04.m - CNN architecture + training loop
└── export/              # export_weights_from_matlab.m - dumps trained weights to .bin

cpp/
└── classifier_cpu.cpp   # CPU inference engine (manual forward pass)

cuda/
└── bel_classifier.cu    # GPU inference engine (custom CUDA kernels)

python/
├── train_model.py       # retrain the CNN directly in PyTorch
├── predict_modulation.py, predict_torch.py, predict_onnx.py
├── models/               # exported ONNX models
└── README.md             # Python-specific setup & usage

weights_bin/              # trained weights & biases (raw float32, exported from MATLAB)
test_data/                 # sample signal captures for testing (AM, mixed, distorted, live stream)
docs/                     # project write-up
```

---

## Setup & Usage

**C++ (CPU):**
```bash
cd cpp
g++ classifier_cpu.cpp -o classifier_cpu
./classifier_cpu       # needs weights_bin/ and a stream .bin file alongside it
```

**CUDA (GPU):**
```bash
cd cuda
nvcc bel_classifier.cu -o bel_classifier
./bel_classifier
```

**Python:** see [`python/README.md`](python/README.md) for the full PyTorch/ONNX setup.

> Note: the large training datasets (`.mat`) and sample audio (`.wav`) used during
> development are not included, to keep the repo lightweight. Regenerate them with the
> scripts in `matlab/signal_generation/`.

---

## Results

- Trained on synthetic signals spanning SNR levels from clean (15 dB) to intentionally
  harsh (-5 dB) to force the model to learn noise-robust features rather than memorizing
  clean waveforms.
- Validation-based early stopping (`ValidationPatience = 5`) with the best checkpoint
  retained, avoiding overfitting to the training set.
- The CPU and CUDA implementations were validated against each other to confirm bit-level
  numerical consistency, so the GPU version's speed-up doesn't come at the cost of
  correctness.

*(Add your actual measured test accuracy / confusion matrix / inference latency numbers
here from your training run output — this is the strongest thing to show an interviewer.)*

---

## Key Engineering Decisions

- **Framework-free deployment:** rather than shipping a MATLAB or PyTorch runtime to
  hardware, only the learned weights are exported, and the forward pass is reimplemented
  by hand — a common real-world constraint in embedded/defense systems.
- **CPU and GPU parity:** the same architecture is implemented twice (C++ and CUDA) and
  cross-validated, treating the GPU version as a performance optimization rather than a
  separate model.
- **Noise-robust training data:** signals are generated across a spread of SNRs,
  including deliberately distorted cases, so the classifier generalizes to imperfect
  real-world captures instead of only idealized ones.
- **Clear hardware swap point:** the file-based signal stream in the C++/CUDA engines is
  isolated to one read call, so swapping in real SDR/DAQ hardware requires no changes to
  the model-loading or inference logic.

## Possible Extensions

- Quantize weights (int8) for further inference speed-up on embedded GPUs (e.g. Jetson).
- Add more modulation classes (e.g. 8PSK, GMSK) and retrain.
- Batch multiple signal captures per GPU kernel launch to increase throughput.
- Replace hand-written CUDA kernels with cuDNN for maintainability, trading some control
  for less code to maintain.
