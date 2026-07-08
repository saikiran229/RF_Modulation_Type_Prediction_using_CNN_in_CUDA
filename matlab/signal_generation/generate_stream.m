% 1. Read your known golden test vector (100 samples)
fin = fopen('test_input.bin', 'r');
base_signal = fread(fin, 100, 'single');
fclose(fin);

% 2. Create a 500-sample array to hold the continuous stream
stream = zeros(500, 1, 'single');

% 3. Fill the stream with 5 noisy frames
for i = 1:5
    % Generate standard noise (AWGN approximation)
    noise_power = 0.05; % Adjust this to make it more/less noisy
    noise = noise_power * randn(100, 1, 'single');
    
    % Add noise to the base signal
    noisy_signal = base_signal + noise;
    
    % Insert into the continuous stream
    start_idx = (i - 1) * 100 + 1;
    end_idx = i * 100;
    stream(start_idx:end_idx) = noisy_signal;
end

% 4. Save the continuous stream as a binary file
fout = fopen('live_stream.bin', 'w');
fwrite(fout, stream(:), 'single');
fclose(fout);

disp('Continuous noisy stream generated: live_stream.bin (500 samples)');