% combine_dataset.m

rng(42); % Set random seed for reproducibility

% Define the files to load and their corresponding categorical labels
datasetFiles = {
    'bpsk_dataset.mat',  'BPSK';
    'qpsk_dataset.mat',  'QPSK';
    %'2dpsk_dataset.mat', '2DPSK';
    'qam16_dataset.mat', '16QAM';
    'am_dataset.mat',    'AM';
    'fm_dataset.mat',    'FM'
};

segmentLength = 100;
featureCell = {};
labels = {};

fprintf('Rebuilding and segmenting dataset:\n');
fprintf('----------------------------------\n');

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
        
        % Calculate how many full 100-sample segments we can extract
        numSegments = floor(length(signal) / segmentLength);
        
        for j = 1:numSegments
            % Extract the segment
            segment = signal((j-1) * segmentLength + 1 : j * segmentLength);
            
            % Reshape to CNN input requirement: [Height x Width x Channels] -> [100 x 1 x 1]
            segment = reshape(segment, [segmentLength, 1, 1]);
            
            % Append to our dataset
            featureCell{end+1} = segment;
            labels{end+1} = modType;
        end
        
        fprintf('Processed %-5s : %d segments extracted.\n', modType, numSegments);
    else
        fprintf('WARNING: File %s not found. Skipping %s.\n', fileName, modType);
    end
end

% Convert the cell array of 3D segments into a single 4D array [100 x 1 x 1 x TotalSegments]
features = cat(4, featureCell{:});

% Convert string labels into a categorical array for the classification layer
labels = categorical(labels);

% Save the final compiled dataset
save('segmented_modulation_dataset.mat', 'features', 'labels');

fprintf('----------------------------------\n');
fprintf('Dataset compilation complete!\n');
fprintf('Total segments available for training: %d\n', length(labels));