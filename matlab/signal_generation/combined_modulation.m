rng(42);

datasetFiles = {
    'bpsk_dataset.mat', 'BPSK';
    'qpsk_dataset.mat', 'QPSK';
    '2dpsk_dataset.mat', '2DPSK';
    'qam16_dataset.mat', '16QAM';
    'am_dataset.mat', 'AM';
    'fm_dataset.mat', 'FM'
};

segmentLength = 100;
featureCell = {};
labels = {};

disp("Rebuilding and segmenting dataset:...");

for i = 1:size(datasetFiles, 1)
    fileName = datasetFiles{i, 1};
    modType = datasetFiles{i, 2};
    
    if exist(fileName, 'file')
        data = load(fileName);
        if isfield(data, 'modulatedSignal')
            signal = data.modulatedSignal;
        else
            error('%s does not contain a variable named modulatedSignal', fileName);
        end
        
        numSegments = floor(length(signal) / segmentLength);
        
        for j = 1:numSegments
            segment = signal((j-1) * segmentLength + 1 : j * segmentLength);
            segment = reshape(segment, [segmentLength, 1, 1]);
            featureCell{end+1} = segment;
            labels{end+1} = modType;
        end
        
        fprintf('Processed %s : %d segments\n', modType, numSegments);
    else
        % Implicit end for file check in notes
    end
end

% convert to 4D array and categorical labels
features = cat(4, featureCell{:});
labels = categorical(labels);

% Save to .mat file
save('segmented_modulation_dataset.mat', 'features', 'labels');