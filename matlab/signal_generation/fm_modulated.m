% fm_modulated.m

Fs = 10000;
fc = 1000;      % Carrier frequency (1 kHz)
fm = 100;       % Message frequency (100 Hz)
freq_dev = 200; % Frequency deviation (How much the frequency shifts)
beta = freq_dev / fm; % Modulation index

% We will generate 0.1 seconds of data (1000 samples)
% Matches the 1000-sample length of the other signals
t_total = 0 : 1/Fs : (100 - 1/Fs);

% FM MODULATION
% The instantaneous phase changes based on the integral of the message signal
fm_signal = cos(2 * pi * fc * t_total + beta * sin(2 * pi * fm * t_total));

% Plot FM modulated signal
figure;
plot(t_total, fm_signal);
xlabel('Time (s)');
ylabel('Amplitude');
title('FM Modulated Waveform');

% Frequency spectrum using FFT
L = length(fm_signal);
Y = fft(fm_signal);
P2 = abs(Y/L);
P1 = P2(1 : floor(L/2)+1);
P1(2:end-1) = 2 * P1(2:end-1);
f_axis = Fs * (0 : floor(L/2)) / L;

% Plot frequency spectrum
figure;
plot(f_axis, P1);
xlabel('Frequency (Hz)');
ylabel('Magnitude');
title('Frequency Spectrum of FM');

% Save data for CNN dataset
% Note: No 'bit_seq' for analog FM, just the signal and Fs
modulatedSignal = fm_signal;

% --- ADD REAL-WORLD RF NOISE (AWGN) ---
SNR_dB = 15; % Signal-to-Noise Ratio (15 dB is realistic. Lower = noisier)

% Calculate signal power and required noise power
signal_power = mean(modulatedSignal.^2);
noise_power = signal_power / (10^(SNR_dB / 10));

% Generate Gaussian noise and add it to the clean signal
noise = sqrt(noise_power) * randn(size(modulatedSignal));
modulatedSignal = modulatedSignal + noise;

save('fm_dataset.mat', 'modulatedSignal', 'Fs');

% --- EXPORT TO AUDIO FOR OVER-THE-AIR TESTING ---
audio_out = modulatedSignal / max(abs(modulatedSignal));
if isrow(audio_out)
    audio_out = audio_out';
end
audiowrite('FM_test.wav', audio_out, Fs);
fprintf('Successfully generated FM dataset and exported audio file.\n');