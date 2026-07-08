#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <string>
#include <cuda_runtime.h>

const int IN_CH = 1, IN_LEN = 100;
const int C1_CH = 16, C1_K = 5, P1_LEN = 50;
const int C2_CH = 32, C2_K = 3, P2_LEN = 25;
const int C3_CH = 64, C3_K = 3;
const int FLATTEN_SIZE = 1600;
const int NUM_CLASSES = 5;
const std::string CLASS_NAMES[] = {"16QAM", "AM", "BPSK", "FM", "QPSK"};

// --- CUDA KERNELS ---
__global__ void conv1_relu(const float* in, const float* w, const float* b, float* out) {
    int f = blockIdx.x; int i = threadIdx.x;
    if (f < 16 && i < 100) {
        float sum = b[f];
        for (int k = 0; k < 5; ++k) {
            int idx = i + k - 2;
            if (idx >= 0 && idx < 100) sum += in[idx] * w[f + k * 16]; 
        }
        out[f * 100 + i] = fmaxf(0.0f, sum);
    }
}

__global__ void pool1(const float* in, float* out) {
    int f = blockIdx.x; int i = threadIdx.x;
    if (f < 16 && i < 50) {
        float v1 = in[f * 100 + i * 2];
        float v2 = in[f * 100 + i * 2 + 1];
        out[f * 50 + i] = fmaxf(v1, v2);
    }
}

__global__ void conv2_relu(const float* in, const float* w, const float* b, float* out) {
    int f = blockIdx.x; int i = threadIdx.x;
    if (f < 32 && i < 50) {
        float sum = b[f];
        for (int c = 0; c < 16; ++c) {
            for (int k = 0; k < 3; ++k) {
                int idx = i + k - 1;
                if (idx >= 0 && idx < 50) {
                    sum += in[c * 50 + idx] * w[f + c * 32 + k * (32 * 16)];
                }
            }
        }
        out[f * 50 + i] = fmaxf(0.0f, sum);
    }
}

__global__ void pool2(const float* in, float* out) {
    int f = blockIdx.x; int i = threadIdx.x;
    if (f < 32 && i < 25) {
        float v1 = in[f * 50 + i * 2];
        float v2 = in[f * 50 + i * 2 + 1];
        out[f * 25 + i] = fmaxf(v1, v2);
    }
}

__global__ void conv3_relu(const float* in, const float* w, const float* b, float* out) {
    int f = blockIdx.x; int i = threadIdx.x;
    if (f < 64 && i < 25) {
        float sum = b[f];
        for (int c = 0; c < 32; ++c) {
            for (int k = 0; k < 3; ++k) {
                int idx = i + k - 1;
                if (idx >= 0 && idx < 25) {
                    sum += in[c * 25 + idx] * w[f + c * 64 + k * (64 * 32)];
                }
            }
        }
        out[f * 25 + i] = fmaxf(0.0f, sum);
    }
}

__global__ void fc_layer(const float* in, const float* w, const float* b, float* out) {
    int c = threadIdx.x;
    if (c < 5) {
        float sum = b[c];
        for (int i = 0; i < 1600; ++i) {
            sum += in[i] * w[c * 1600 + i];
        }
        out[c] = sum;
    }
}

bool load_binary(const std::string& path, std::vector<float>& buffer) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) return false;
    file.read(reinterpret_cast<char*>(buffer.data()), buffer.size() * sizeof(float));
    return true;
}

int main() {
    std::cout << "+-----------------------------------------+\n";
    std::cout << "|     BEL RF Modulation Classifier v1.0   |\n";
    std::cout << "|     16QAM |  AM | BPSK |  FM | QPSK     |\n";
    std::cout << "+-----------------------------------------+\n\n";
    std::cout << "Loading network weights...\n";

    // Allocate Host Memory
    std::vector<float> c1_W(C1_CH * IN_CH * C1_K), c1_B(C1_CH);
    std::vector<float> c2_W(C2_CH * C1_CH * C2_K), c2_B(C2_CH);
    std::vector<float> c3_W(C3_CH * C2_CH * C3_K), c3_B(C3_CH);
    std::vector<float> fc_W(NUM_CLASSES * FLATTEN_SIZE), fc_B(NUM_CLASSES);

    if (!load_binary("weights_bin/conv1_W.bin", c1_W) || !load_binary("weights_bin/conv1_B.bin", c1_B) ||
        !load_binary("weights_bin/conv2_W.bin", c2_W) || !load_binary("weights_bin/conv2_B.bin", c2_B) ||
        !load_binary("weights_bin/conv3_W.bin", c3_W) || !load_binary("weights_bin/conv3_B.bin", c3_B) ||
        !load_binary("weights_bin/fc_W.bin", fc_W) || !load_binary("weights_bin/fc_B.bin", fc_B)) {
        std::cerr << "Execution stopped due to a missing weight file.\n"; return -1;
    }

    // Allocate Device Memory
    float *d_in, *d_c1_W, *d_c1_B, *d_a1, *d_p1;
    float *d_c2_W, *d_c2_B, *d_a2, *d_p2;
    float *d_c3_W, *d_c3_B, *d_a3, *d_fc_W, *d_fc_B, *d_out;
    cudaMalloc(&d_in, IN_LEN * sizeof(float));
    cudaMalloc(&d_c1_W, c1_W.size() * sizeof(float)); cudaMalloc(&d_c1_B, c1_B.size() * sizeof(float)); cudaMalloc(&d_a1, C1_CH * IN_LEN * sizeof(float)); cudaMalloc(&d_p1, C1_CH * P1_LEN * sizeof(float));
    cudaMalloc(&d_c2_W, c2_W.size() * sizeof(float)); cudaMalloc(&d_c2_B, c2_B.size() * sizeof(float)); cudaMalloc(&d_a2, C2_CH * P1_LEN * sizeof(float)); cudaMalloc(&d_p2, C2_CH * P2_LEN * sizeof(float));
    cudaMalloc(&d_c3_W, c3_W.size() * sizeof(float)); cudaMalloc(&d_c3_B, c3_B.size() * sizeof(float)); cudaMalloc(&d_a3, C3_CH * P2_LEN * sizeof(float));
    cudaMalloc(&d_fc_W, fc_W.size() * sizeof(float)); cudaMalloc(&d_fc_B, fc_B.size() * sizeof(float)); cudaMalloc(&d_out, NUM_CLASSES * sizeof(float));

    // Copy Weights to Device
    cudaMemcpy(d_c1_W, c1_W.data(), c1_W.size() * sizeof(float), cudaMemcpyHostToDevice); cudaMemcpy(d_c1_B, c1_B.data(), c1_B.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_c2_W, c2_W.data(), c2_W.size() * sizeof(float), cudaMemcpyHostToDevice); cudaMemcpy(d_c2_B, c2_B.data(), c2_B.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_c3_W, c3_W.data(), c3_W.size() * sizeof(float), cudaMemcpyHostToDevice); cudaMemcpy(d_c3_B, c3_B.data(), c3_B.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_fc_W, fc_W.data(), fc_W.size() * sizeof(float), cudaMemcpyHostToDevice); cudaMemcpy(d_fc_B, fc_B.data(), fc_B.size() * sizeof(float), cudaMemcpyHostToDevice);

    std::cout << "Weights loaded. Engine ready.\n\n";
    std::cout << "Commands:\n  go   -> capture 100 samples from SDR and classify\n  quit -> shut down engine\n\n";

    std::ifstream live_feed("test_am.bin", std::ios::binary);
    std::vector<float> host_in(IN_LEN), host_out(NUM_CLASSES);
    std::string command;
    int frame_count = 1;

    // --- THE HARDWARE STREAMING LOOP ---
    while (true) {
        std::cout << "[Capture #" << frame_count << "] Type 'go' : ";
        std::cin >> command;
        if (command == "quit") {
            std::cout << "Engine shut down. " << (frame_count - 1) << " capture(s) completed.\n"; break;
        }
        if (command != "go") continue;

        // BEL HARDWARE SWAP POINT
        if (!live_feed.read(reinterpret_cast<char*>(host_in.data()), IN_LEN * sizeof(float))) {
            std::cout << "Stream ended. At BEL hardware streams continuously.\n"; break;
        }
        std::cout << "Captured 100 samples. Running CNN inference...\n";

        // GPU Execution
        cudaMemcpy(d_in, host_in.data(), IN_LEN * sizeof(float), cudaMemcpyHostToDevice);
        conv1_relu<<<16, 100>>>(d_in, d_c1_W, d_c1_B, d_a1);
        pool1<<<16, 50>>>(d_a1, d_p1);
        conv2_relu<<<32, 50>>>(d_p1, d_c2_W, d_c2_B, d_a2);
        pool2<<<32, 25>>>(d_a2, d_p2);
        conv3_relu<<<64, 25>>>(d_p2, d_c3_W, d_c3_B, d_a3);
        fc_layer<<<1, 5>>>(d_a3, d_fc_W, d_fc_B, d_out);
        cudaMemcpy(host_out.data(), d_out, NUM_CLASSES * sizeof(float), cudaMemcpyDeviceToHost);

        // Softmax & Results
        float max_score = host_out[0], exp_sum = 0.0f;
        for (int c = 1; c < NUM_CLASSES; ++c) if (host_out[c] > max_score) max_score = host_out[c];
        std::vector<float> probs(NUM_CLASSES);
        int best_c = 0; float best_p = -1.0f;
        for (int c = 0; c < NUM_CLASSES; ++c) {
            probs[c] = std::exp(host_out[c] - max_score);
            exp_sum += probs[c];
        }
        for (int c = 0; c < NUM_CLASSES; ++c) {
            probs[c] /= exp_sum;
            if (probs[c] > best_p) { best_p = probs[c]; best_c = c; }
        }

        // ASCII Printing
        std::cout << "\n+-----------------------------------------+\n";
        std::cout << "| Capture # " << frame_count << "  ->  DETECTED: " << std::setw(5) << std::left << CLASS_NAMES[best_c] 
                  << " (" << std::fixed << std::setprecision(1) << std::right << (best_p * 100.0f) << "%) |\n";
        std::cout << "+-----------------------------------------+\n\n";

        for (int c = 0; c < NUM_CLASSES; ++c) {
            std::cout << std::setw(5) << std::right << CLASS_NAMES[c] << " |";
            int bars = (int)(probs[c] * 40.0f);
            for (int i = 0; i < 40; ++i) {
                if (i < bars) std::cout << "#"; else std::cout << " ";
            }
            std::cout << "| " << std::fixed << std::setprecision(1) << std::setw(5) << (probs[c] * 100.0f) << "%\n";
        }
        std::cout << "\n";
        frame_count++;
    }

    return 0;
}
