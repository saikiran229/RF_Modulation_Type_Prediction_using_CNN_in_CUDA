% export_weights_from_matlab.m
% ============================================================
% Run this script in MATLAB to export your trained CNN weights
% to a format Python can load.
%
% STEP 1: Run this script in MATLAB
% STEP 2: Copy the generated 'matlab_weights/' folder to your Python project
% STEP 3: Run python load_matlab_weights.py
% ============================================================

disp('Loading trained network...');
load('trainedModulationCNN.mat');  % loads variable 'net'

% Create output folder
outDir = 'matlab_weights';
if ~exist(outDir, 'dir')
    mkdir(outDir);
end

disp('Extracting layer weights...');

% Get all learnable parameters
params = net.Learnables;
disp('Learnable parameters found:');
disp(params);

% Save each parameter
for i = 1:height(params)
    layerName  = params.Layer{i};
    paramName  = params.Parameter{i};
    paramValue = params.Value{i};
    
    % Create safe filename
    safeName = strrep(layerName, '/', '_');
    safeName = strrep(safeName, ' ', '_');
    filename = fullfile(outDir, sprintf('%s__%s.csv', safeName, paramName));
    
    % Flatten and save as CSV
    data = double(extractdata(paramValue));
    
    % Save shape info separately
    shapeFile = strrep(filename, '.csv', '_shape.txt');
    fid = fopen(shapeFile, 'w');
    fprintf(fid, '%s\n', num2str(size(data)));
    fclose(fid);
    
    % Save flattened data
    writematrix(data(:)', filename);
    fprintf('Saved: %s %s -> %s\n', layerName, paramName, filename);
end

% Also try ONNX export (easier if Deep Learning Toolbox supports it)
disp(' ');
disp('Attempting ONNX export (easier method)...');
try
    exportONNXNetwork(net, fullfile(outDir, 'modulation_cnn.onnx'));
    disp('SUCCESS: ONNX file saved to matlab_weights/modulation_cnn.onnx');
    disp('Use this with: pip install onnxruntime-gpu');
catch e
    disp(['ONNX export not available: ' e.message]);
    disp('Use the CSV weights instead with load_matlab_weights.py');
end

disp(' ');
disp('Done. Copy the matlab_weights/ folder to your Python project.');
