// classifier_cpu.cpp
// ============================================================
// BEL Modulation Classifier — Interactive Mode
//
// How it works:
//   - Weights load once at startup
//   - Program waits for user to type "go" and press Enter
//   - Reads exactly 100 samples from the SDR stream
//   - Runs the full CNN forward pass
//   - Prints the predicted modulation and confidence
//   - Waits for the next "go"
//   - Type "quit" to exit
//
// At BEL: replace the ifstream read with your DAQ/SDR hardware read.
//         Everything else stays identical.
//
// Compile:  g++ classifier_cpu.cpp -o classifier_cpu
// Run:      ./classifier_cpu
// ============================================================

#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <string>
#include <algorithm>

// ── Exact MATLAB Architecture Dimensions ─────────────────────
const int IN_CH        = 1;
const int IN_LEN       = 100;
const int C1_CH        = 16;
const int C1_K         = 5;
const int P1_LEN       = 50;    // After MaxPool1 (100 → 50)
const int C2_CH        = 32;
const int C2_K         = 3;
const int P2_LEN       = 25;    // After MaxPool2 (50 → 25)
const int C3_CH        = 64;
const int C3_K         = 3;
const int FLATTEN_SIZE = C3_CH * P2_LEN;  // 64 x 25 = 1600
const int NUM_CLASSES  = 5;

// Must match MATLAB training order exactly
const std::string CLASS_NAMES[NUM_CLASSES] = {
    "16QAM", "AM", "BPSK", "FM", "QPSK"
};

// ── Load a binary file into a float buffer ────────────────────
bool load_binary(const std::string& path, float* buffer, int size) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "  ERROR: Cannot open: " << path << std::endl;
        return false;
    }
    file.read(reinterpret_cast<char*>(buffer), size * sizeof(float));
    if (file.gcount() != (std::streamsize)(size * sizeof(float))) {
        std::cerr << "  ERROR: File too small: " << path << std::endl;
        return false;
    }
    return true;
}

// ── Full CNN forward pass ─────────────────────────────────────
int run_inference(
        const std::vector<float>& input_data,
        const std::vector<float>& c1_W, const std::vector<float>& c1_B,
        const std::vector<float>& c2_W, const std::vector<float>& c2_B,
        const std::vector<float>& c3_W, const std::vector<float>& c3_B,
        const std::vector<float>& fc_W, const std::vector<float>& fc_B,
        std::vector<float>& probs_out) {

    // Layer 1: Conv1 (K=5, same padding=2) + ReLU
    std::vector<float> a1(C1_CH * IN_LEN, 0.0f);
    for (int f = 0; f < C1_CH; ++f) {
        for (int i = 0; i < IN_LEN; ++i) {
            float sum = c1_B[f];
            for (int c = 0; c < IN_CH; ++c) {
                for (int k = 0; k < C1_K; ++k) {
                    int idx = i + k - 2;
                    if (idx >= 0 && idx < IN_LEN)
                        sum += input_data[c * IN_LEN + idx]
                             * c1_W[f + c * C1_CH + k * (C1_CH * IN_CH)];
                }
            }
            a1[f * IN_LEN + i] = std::max(0.0f, sum);
        }
    }

    // MaxPool1 (stride=2): 100 → 50
    std::vector<float> p1(C1_CH * P1_LEN, 0.0f);
    for (int f = 0; f < C1_CH; ++f)
        for (int i = 0; i < P1_LEN; ++i)
            p1[f * P1_LEN + i] = std::max(a1[f * IN_LEN + i*2],
                                           a1[f * IN_LEN + i*2+1]);

    // Layer 2: Conv2 (K=3, same padding=1) + ReLU
    std::vector<float> a2(C2_CH * P1_LEN, 0.0f);
    for (int f = 0; f < C2_CH; ++f) {
        for (int i = 0; i < P1_LEN; ++i) {
            float sum = c2_B[f];
            for (int c = 0; c < C1_CH; ++c) {
                for (int k = 0; k < C2_K; ++k) {
                    int idx = i + k - 1;
                    if (idx >= 0 && idx < P1_LEN)
                        sum += p1[c * P1_LEN + idx]
                             * c2_W[f + c * C2_CH + k * (C2_CH * C1_CH)];
                }
            }
            a2[f * P1_LEN + i] = std::max(0.0f, sum);
        }
    }

    // MaxPool2 (stride=2): 50 → 25
    std::vector<float> p2(C2_CH * P2_LEN, 0.0f);
    for (int f = 0; f < C2_CH; ++f)
        for (int i = 0; i < P2_LEN; ++i)
            p2[f * P2_LEN + i] = std::max(a2[f * P1_LEN + i*2],
                                           a2[f * P1_LEN + i*2+1]);

    // Layer 3: Conv3 (K=3, same padding=1) + ReLU, no pool after
    std::vector<float> a3(C3_CH * P2_LEN, 0.0f);
    for (int f = 0; f < C3_CH; ++f) {
        for (int i = 0; i < P2_LEN; ++i) {
            float sum = c3_B[f];
            for (int c = 0; c < C2_CH; ++c) {
                for (int k = 0; k < C3_K; ++k) {
                    int idx = i + k - 1;
                    if (idx >= 0 && idx < P2_LEN)
                        sum += p2[c * P2_LEN + idx]
                             * c3_W[f + c * C3_CH + k * (C3_CH * C2_CH)];
                }
            }
            a3[f * P2_LEN + i] = std::max(0.0f, sum);
        }
    }

    // Fully Connected: 1600 → 5
    std::vector<float> fc_out(NUM_CLASSES, 0.0f);
    for (int c = 0; c < NUM_CLASSES; ++c) {
        float sum = fc_B[c];
        for (int i = 0; i < FLATTEN_SIZE; ++i)
            sum += a3[i] * fc_W[c * FLATTEN_SIZE + i];
        fc_out[c] = sum;
    }

    // Softmax
    float max_score = *std::max_element(fc_out.begin(), fc_out.end());
    float exp_sum   = 0.0f;
    probs_out.resize(NUM_CLASSES);
    for (int c = 0; c < NUM_CLASSES; ++c) {
        probs_out[c] = std::exp(fc_out[c] - max_score);
        exp_sum     += probs_out[c];
    }

    int   best_idx  = 0;
    float best_prob = 0.0f;
    for (int c = 0; c < NUM_CLASSES; ++c) {
        probs_out[c] /= exp_sum;
        if (probs_out[c] > best_prob) { best_prob = probs_out[c]; best_idx = c; }
    }
    return best_idx;
}

// ── Print result ──────────────────────────────────────────────
void print_result(int best_idx, const std::vector<float>& probs, int num) {
    std::cout << std::endl;
    std::cout << "  +-----------------------------------------+" << std::endl;
    std::cout << "  |  Capture #" << std::setw(2) << num
              << "  ->  DETECTED: " << std::setw(5)
              << CLASS_NAMES[best_idx]
              << "  ("
              << std::fixed << std::setprecision(1)
              << probs[best_idx]*100.0f << "%)   |" << std::endl;
    std::cout << "  +-----------------------------------------+" << std::endl;
    std::cout << std::endl;
    for (int c = 0; c < NUM_CLASSES; ++c) {
        int bar = (int)(probs[c] * 30);
        std::cout << "  " << std::setw(5) << CLASS_NAMES[c] << "  |";
        for (int b = 0; b < bar; ++b)  std::cout << "#";
        for (int b = bar; b < 30; ++b) std::cout << " ";
        std::cout << "|  " << std::fixed << std::setprecision(1)
                  << probs[c] * 100.0f << "%" << std::endl;
    }
    std::cout << std::endl;
}

// ═════════════════════════════════════════════════════════════
int main() {

    std::cout << std::endl;
    std::cout << "  +-----------------------------------------+" << std::endl;
    std::cout << "  |    BEL RF Modulation Classifier v1.0    |" << std::endl;
    std::cout << "  |    16QAM  |  AM  |  BPSK  |  FM  |  QPSK  |" << std::endl;
    std::cout << "  +-----------------------------------------+" << std::endl;
    std::cout << std::endl;

    // ── Load all weights once at startup ──────────────────────
    std::cout << "  Loading network weights..." << std::endl;

    std::vector<float> c1_W(C1_CH * IN_CH * C1_K);
    std::vector<float> c1_B(C1_CH);
    std::vector<float> c2_W(C2_CH * C1_CH * C2_K);
    std::vector<float> c2_B(C2_CH);
    std::vector<float> c3_W(C3_CH * C2_CH * C3_K);
    std::vector<float> c3_B(C3_CH);
    std::vector<float> fc_W(NUM_CLASSES * FLATTEN_SIZE);
    std::vector<float> fc_B(NUM_CLASSES);

    if (!load_binary("weights_bin/conv1_W.bin", c1_W.data(), c1_W.size()) ||
        !load_binary("weights_bin/conv1_B.bin", c1_B.data(), c1_B.size()) ||
        !load_binary("weights_bin/conv2_W.bin", c2_W.data(), c2_W.size()) ||
        !load_binary("weights_bin/conv2_B.bin", c2_B.data(), c2_B.size()) ||
        !load_binary("weights_bin/conv3_W.bin", c3_W.data(), c3_W.size()) ||
        !load_binary("weights_bin/conv3_B.bin", c3_B.data(), c3_B.size()) ||
        !load_binary("weights_bin/fc_W.bin",    fc_W.data(), fc_W.size()) ||
        !load_binary("weights_bin/fc_B.bin",    fc_B.data(), fc_B.size())) {
        std::cerr << "  FATAL: Missing weight files. Run export_weights.m first." << std::endl;
        return -1;
    }

    std::cout << "  Weights loaded. Engine ready." << std::endl;
    std::cout << std::endl;
    std::cout << "  Commands:" << std::endl;
    std::cout << "    go    -> capture 100 samples from SDR and classify" << std::endl;
    std::cout << "    quit  -> shut down engine" << std::endl;

    // ── Open SDR stream ───────────────────────────────────────
    // ─────────────────────────────────────────────────────────
    // BEL HARDWARE SWAP POINT:
    // This ifstream simulates your SDR/signal generator.
    // At BEL, replace it with your hardware read call, e.g.:
    //   open your DAQ device handle here
    // The rest of the code (inference + printing) stays identical.
    // ─────────────────────────────────────────────────────────
    std::ifstream sdr_stream("live_stream.bin", std::ios::binary);
    if (!sdr_stream.is_open()) {
        std::cerr << "  ERROR: Cannot open live_stream.bin" << std::endl;
        std::cerr << "  Run generate_all_class_streams.m in MATLAB first." << std::endl;
        return -1;
    }

    std::vector<float> input_data(IN_LEN);
    std::vector<float> probs;
    int capture_num = 1;
    std::string command;

    // ═══════════════════════════════════════════════════════════
    // MAIN INTERACTIVE LOOP
    // Blocks here waiting for user input.
    // "go"   -> read 100 samples from SDR -> run CNN -> print result
    // "quit" -> clean shutdown
    // ═══════════════════════════════════════════════════════════
    while (true) {

        std::cout << std::endl;
        std::cout << "  [Capture #" << capture_num << "] Type 'go' : ";
        std::cin >> command;

        if (command == "quit" || command == "exit" || command == "q") {
            std::cout << std::endl;
            std::cout << "  Engine shut down. "
                      << (capture_num - 1) << " capture(s) completed." << std::endl;
            break;
        }

        if (command != "go") {
            std::cout << "  Unknown command. Type 'go' or 'quit'." << std::endl;
            continue;
        }

        // ── Read exactly 100 float32 samples from SDR ─────────
        // BEL: swap this read with your hardware DAQ read
        if (!sdr_stream.read(reinterpret_cast<char*>(input_data.data()),
                              IN_LEN * sizeof(float))) {
            std::cout << "  Stream ended. At BEL hardware streams continuously." << std::endl;
            break;
        }

        std::cout << "  Captured 100 samples. Running CNN inference..." << std::endl;

        int best_idx = run_inference(
            input_data,
            c1_W, c1_B, c2_W, c2_B, c3_W, c3_B,
            fc_W, fc_B, probs);

        print_result(best_idx, probs, capture_num);
        capture_num++;
    }

    return 0;
}
