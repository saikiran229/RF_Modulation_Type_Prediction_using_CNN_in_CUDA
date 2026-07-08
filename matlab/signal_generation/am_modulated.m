% am_modulated.m

Fs = 10000;
fc = 1000; % Carrier frequency (1 kHz)
fm = 100;  % Message (information) frequency (100 Hz)
m = 0.8;   % Modulation index (80% modulation)

% We will generate 0.1 seconds of data (1000 samples)
% This perfectly matches the 1000-sample length of the BPSK/QPSK signals
t_total = 0 : 1/Fs : (100 - 1/Fs);

% AM MODULATION
% s(t) = [1 + m * cos(2*pi*fm*t)] * cos(2*pi*fc*t)
message_signal = cos(2 * pi * fm * t_total);
am_signal = (1 + m .* message_signal) .* cos(2 * pi * fc * t_total);

% Plot AM modulated signal
figure;
plot(t_total, am_signal);
xlabel('Time (s)');
ylabel('Amplitude');
title('AM Modulated Waveform');

% Frequency spectrum using FFT
L = length(am_signal);
Y = fft(am_signal);
P2 = abs(Y/L);
P1 = P2(1 : floor(L/2)+1);
P1(2:end-1) = 2 * P1(2:end-1);
f_axis = Fs * (0 : floor(L/2)) / L;

% Plot frequency spectrum
figure;
plot(f_axis, P1);
xlabel('Frequency (Hz)');
ylabel('Magnitude');
title('Frequency Spectrum of AM');

% Save data for CNN dataset
% Note: There is no 'bit_seq' for analog AM, so we only save the signal and Fs
modulatedSignal = am_signal;

% --- ADD REAL-WORLD RF NOISE (AWGN) ---
SNR_dB = 15; % Signal-to-Noise Ratio (15 dB is realistic. Lower = noisier)

% Calculate signal power and required noise power
signal_power = mean(modulatedSignal.^2);
noise_power = signal_power / (10^(SNR_dB / 10));

% Generate Gaussian noise and add it to the clean signal
noise = sqrt(noise_power) * randn(size(modulatedSignal));
modulatedSignal = modulatedSignal + noise;

save('am_dataset.mat', 'modulatedSignal', 'Fs');

% --- EXPORT TO AUDIO FOR OVER-THE-AIR TESTING ---
audio_out = modulatedSignal / max(abs(modulatedSignal));
if isrow(audio_out)
    audio_out = audio_out';
end
audiowrite('AM_test.wav', audio_out, Fs);
fprintf('Successfully generated AM dataset and exported audio file.\n');