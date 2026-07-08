%% Regenerate AMC Dataset
clear; clc;

% Configuration
numSamplesPerSignal = 100;
signalsPerClass = 1000; % 1000 signals per class
classes = {'BPSK', 'QPSK', '16QAM', 'PAM4'};
numClasses = length(classes);
N = signalsPerClass * numClasses; % Total 4000 signals
SNR_dB = 15; % Signal-to-Noise Ratio

% Initialize X [100 x 1 x 1 x N] and Y [N x 1]
% Your notebook explicitly calls for a 4D double
X = zeros(numSamplesPerSignal, 1, 1, N, 'double');
labelCells = cell(N, 1);

dataIdx = 1;
fprintf('Generating balanced dataset...\n');

for c = 1:numClasses
    className = classes{c};
    for s = 1:signalsPerClass
        % 1. Generate baseband symbols based on class
        switch className
            case 'BPSK'
                sym = randi([0 1], numSamplesPerSignal, 1);
                modSig = pskmod(sym, 2);
            case 'QPSK'
                sym = randi([0 3], numSamplesPerSignal, 1);
                modSig = pskmod(sym, 4, pi/4);
            case '16QAM'
                sym = randi([0 15], numSamplesPerSignal, 1);
                modSig = qammod(sym, 16);
            case 'PAM4'
                sym = randi([0 3], numSamplesPerSignal, 1);
                modSig = pammod(sym, 4);
        end

        % 2. Add realistic channel noise
        noisySig = awgn(modSig, SNR_dB, 'measured');

        % 3. Format into [100 x 1 x 1] (Taking the real component)
        X(:, 1, 1, dataIdx) = real(noisySig);
        labelCells{dataIdx} = className;

        dataIdx = dataIdx + 1;
    end
end

% 4. Convert text labels into a categorical array for the CNN
Y = categorical(labelCells);

% 5. Save the exact file your training script is looking for
save('segmented-balanced-modulated-dataset.mat', 'X', 'Y');
fprintf('Success! Saved as segmented-balanced-modulated-dataset.mat\n');