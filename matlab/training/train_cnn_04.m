clc;
clear;
close all;

%===========================================================
% BEL Modulation Classification CNN Training (IQ-based)
%===========================================================

classes = {'AM','FM','BPSK','QPSK','16QAM'};
numClasses = numel(classes);

% FIX: I/Q must be CHANNELS (dim 3), not height (dim 1).
% Was: inputSize = [2 100 1];  <- I/Q treated as spatial height
inputSize = [1 100 2];

%% ==========================================================
% Load Training Dataset
%==========================================================

trainImgs = imageDatastore('Dataset/train', ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames', ...
    'FileExtensions', '.mat');

trainImgs.ReadFcn = @loadIQ;

%% ==========================================================
% Load Validation Dataset
%==========================================================

valImgs = imageDatastore('Dataset/validation', ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames', ...
    'FileExtensions', '.mat');

valImgs.ReadFcn = @loadIQ;

%% ==========================================================
% Load Test Dataset
%==========================================================

testImgs = imageDatastore('Dataset/test', ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames', ...
    'FileExtensions', '.mat');

testImgs.ReadFcn = @loadIQ;

%% ==========================================================
% CNN Architecture (COMPATIBLE SYNTAX)
%
% NOTE ON LAYER INDICES (needed by export_weights.m):
%   1  imageInputLayer
%   2  conv1              6  conv2              10 conv3
%   3  batchnorm           7  batchnorm           11 batchnorm
%   4  relu                8  relu                12 relu
%   5  maxpool             9  maxpool
%   13 fullyConnectedLayer(128)   <- fc1
%   14 relu
%   15 dropoutLayer(0.5)          <- NOT a weight layer!
%   16 fullyConnectedLayer(numClasses)  <- fc2
%   17 softmaxLayer
%   18 classificationLayer
%
% If you add/remove/reorder any layer below, you MUST update the
% layer indices used in export_weights.m to match, or the export
% will either error out or silently save the wrong layer.
%==========================================================

layers = [

    imageInputLayer(inputSize, 'Normalization', 'none')

    convolution2dLayer([1 5], 16, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer([1 2], 'Stride', [1 2])

    convolution2dLayer([1 3], 32, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer([1 2], 'Stride', [1 2])

    convolution2dLayer([1 3], 64, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer

    fullyConnectedLayer(128)
    reluLayer
    dropoutLayer(0.5)

    fullyConnectedLayer(numClasses)
    softmaxLayer
    classificationLayer
];

%% ==========================================================
% Training Options (SAFE VERSION)
%==========================================================

options = trainingOptions('adam', ...
    'MaxEpochs', 30, ...
    'MiniBatchSize', 64, ...
    'InitialLearnRate', 1e-3, ...
    'L2Regularization', 1e-4, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', valImgs, ...
    'ValidationFrequency', 20, ...
    'ValidationPatience', 5, ...
    'OutputNetwork', 'best-validation-loss', ...
    'Verbose', true, ...
    'Plots', 'training-progress');

%% ==========================================================
% Train Network
%==========================================================

disp('Training CNN...');

net = trainNetwork(trainImgs, layers, options);

% Sanity check: verify the layer indices export_weights.m relies on
% are actually what we think they are, right after training.
assert(isa(net.Layers(2),  'nnet.cnn.layer.Convolution2DLayer'), 'Layer 2 is not conv1');
assert(isa(net.Layers(6),  'nnet.cnn.layer.Convolution2DLayer'), 'Layer 6 is not conv2');
assert(isa(net.Layers(10), 'nnet.cnn.layer.Convolution2DLayer'), 'Layer 10 is not conv3');
assert(isa(net.Layers(13), 'nnet.cnn.layer.FullyConnectedLayer'), 'Layer 13 is not fc1');
assert(isa(net.Layers(16), 'nnet.cnn.layer.FullyConnectedLayer'), 'Layer 16 is not fc2');

%% ==========================================================
% Save Model
%==========================================================

save('trainedCNN.mat', 'net');

disp('Model saved as trainedCNN.mat');

%% ==========================================================
% Evaluate on Test Set
%==========================================================

disp('Testing network...');

YPred = classify(net, testImgs);
YTrue = testImgs.Labels;

accuracy = mean(YPred == YTrue);

fprintf('\n====================================\n');
fprintf('Test Accuracy = %.2f %%\n', accuracy * 100);
fprintf('====================================\n');

%% ==========================================================
% Confusion Matrix
%==========================================================

figure;
confusionchart(YTrue, YPred);
title(sprintf('Confusion Matrix (Accuracy = %.2f%%)', accuracy * 100));

%% ==========================================================
% Per-Class Accuracy
%==========================================================

disp('Per-Class Accuracy:');

C = confusionmat(YTrue, YPred);
classAccuracy = diag(C) ./ sum(C, 2);

for k = 1:numClasses
    fprintf('%-6s : %6.2f %%\n', classes{k}, 100 * classAccuracy(k));
end

disp('Training complete.');