% generate_custom_tests.m
% Generates 3 specific test files using exact BEL training parameters

Fs = 10000;   % Sampling frequency (Hz)
fc = 1000;    % Carrier frequency (Hz)
fm = 100;     % Message frequency (Hz)

SNR_NORMAL = 15;     % Good SNR for normal predictions
SNR_DISTORTED = -5;  % Terrible SNR to intentionally confuse the CNN

%% 1. 500 Samples of AM
t_am = (0:499)' / Fs;
m = 0.8; 
am_sig = single((1 + m*cos(2*pi*fm*t_am)) .* cos(2*pi*fc*t_am));
am_sig = am_sig + single(awgn_noise(am_sig, SNR_NORMAL));

fout = fopen('test_am.bin', 'w');
fwrite(fout, am_sig, 'single');
fclose(fout);
fprintf('Generated test_am.bin (5 Frames of AM)\n');

%% 2. 200 Samples BPSK + 300 Samples FM
% 200 Samples of BPSK
t_bpsk = (0:199)' / Fs;
% First 100 samples b=1, next 100 samples b=-1
b_seq = [ones(100,1); -ones(100,1)]; 
bpsk_sig = single(b_seq .* cos(2*pi*fc*t_bpsk));

% 300 Samples of FM
t_fm = (200:499)' / Fs;
freq_dev = 200; 
beta = freq_dev/fm;
fm_sig = single(cos(2*pi*fc*t_fm + beta*sin(2*pi*fm*t_fm)));

% Combine and add noise
mixed_sig = [bpsk_sig; fm_sig];
mixed_sig = mixed_sig + single(awgn_noise(mixed_sig, SNR_NORMAL));

fout = fopen('test_mixed.bin', 'w');
fwrite(fout, mixed_sig, 'single');
fclose(fout);
fprintf('Generated test_mixed.bin (2 Frames BPSK, 3 Frames FM)\n');

%% 3. Highly Distorted 16QAM (500 samples)
t_qam = (0:499)' / Fs;
I = 3;  Q = 1; % Outer constellation point
qam_sig = single(I*cos(2*pi*fc*t_qam) - Q*sin(2*pi*fc*t_qam));

% Inject massive noise (-5 dB) to break predictions
qam_sig = qam_sig + single(awgn_noise(qam_sig, SNR_DISTORTED));

fout = fopen('test_distorted.bin', 'w');
fwrite(fout, qam_sig, 'single');
fclose(fout);
fprintf('Generated test_distorted.bin (5 Frames 16QAM with MASSIVE Noise)\n');

%% Helper Function
function noise = awgn_noise(signal, snr_db)
    signal_power = mean(double(signal).^2);
    noise_power  = signal_power / (10^(snr_db/10));
    noise        = sqrt(noise_power) * randn(size(signal));
end