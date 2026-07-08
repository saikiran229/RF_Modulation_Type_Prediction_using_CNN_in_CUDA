% bpsk_modulated.m

Fs = 10000;
bitrate = 1000;
Tb = 1/bitrate;
N = 100000;
bit_seq = randi([0 1], 1, N);
t = 0 : 1/Fs : Tb - 1/Fs;

% BPSK MODULATION
fc = 1000;
bpsk_signal = [];

for i = 1:N
    if bit_seq(i) == 0
        mod_bit = -1 * cos(2 * pi * fc * t);
    else
        mod_bit = 1 * cos(2 * pi * fc * t);
    end
    bpsk_signal = [bpsk_signal mod_bit];
end

% Time axis for full signal
t_total = 0 : 1/Fs : (N * Tb - 1/Fs);

% Plot BPSK modulated signal
figure;
plot(t_total, bpsk_signal);
xlabel('Time (s)');
ylabel('Amplitude');
title('BPSK Modulated');

% Frequency spectrum using FFT
L = length(bpsk_signal);
Y = fft(bpsk_signal);
P2 = abs(Y/L);
P1 = P2(1 : floor(L/2)+1);
P1(2:end-1) = 2 * P1(2:end-1);
f_axis = Fs * (0 : floor(L/2)) / L;

% Plot frequency spectrum
figure;
plot(f_axis, P1);
xlabel('Frequency (Hz)');
ylabel('Magnitude');
title('Frequency Spectrum of BPSK');

% Constellation Diagram
bpsk_symbols = 2 * bit_seq - 1;

figure;
plot(real(bpsk_symbols), imag(bpsk_symbols), 'o');
grid on;
xlabel('In-phase');
ylabel('Quadrature');
title('Constellation Diagram of BPSK');
xlim([-1.5 1.5]);
ylim([-1.5 1.5]);

% Save data for CNN dataset
modulatedSignal = bpsk_signal;

% --- ADD REAL-WORLD RF NOISE (AWGN) ---
SNR_dB = 15; % Signal-to-Noise Ratio (15 dB is realistic. Lower = noisier)

% Calculate signal power and required noise power
signal_power = mean(modulatedSignal.^2);
noise_power = signal_power / (10^(SNR_dB / 10));

% Generate Gaussian noise and add it to the clean signal
noise = sqrt(noise_power) * randn(size(modulatedSignal));
modulatedSignal = modulatedSignal + noise;

save('bpsk_dataset.mat', 'modulatedSignal', 'Fs', 'bit_seq');

% --- EXPORT TO AUDIO FOR OVER-THE-AIR TESTING ---
audio_out = modulatedSignal / max(abs(modulatedSignal));
if isrow(audio_out)
    audio_out = audio_out';
end
audiowrite('BPSK_test.wav', audio_out, Fs);
fprintf('Successfully generated BPSK dataset and exported audio file.\n');