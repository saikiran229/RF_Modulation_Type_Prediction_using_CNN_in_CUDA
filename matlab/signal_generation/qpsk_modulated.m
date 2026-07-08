% qpsk_modulated.m

Fs = 10000;
symbol_rate = 1000;
Ts = 1/symbol_rate;
N = 100000; % Number of symbols
bit_seq = randi([0 1], 1, 2*N); % QPSK uses 2 bits per symbol
t = 0 : 1/Fs : Ts - 1/Fs;

% QPSK MODULATION
fc = 1000;
qpsk_signal = [];
qpsk_symbols = zeros(1, N);

for i = 1:N
    % Extract 2 bits for the current symbol
    b0 = bit_seq(2*i - 1);
    b1 = bit_seq(2*i);
    
    % Map bits to Non-Return-to-Zero (NRZ) values: 0 -> -1, 1 -> 1
    I = 2*b0 - 1;
    Q = 2*b1 - 1;
    
    % Store the complex symbol for the constellation diagram
    qpsk_symbols(i) = I + 1j*Q;
    
    % Generate the modulated analog waveform for this symbol
    mod_symbol = I * cos(2 * pi * fc * t) - Q * sin(2 * pi * fc * t);
    qpsk_signal = [qpsk_signal mod_symbol];
end

% Time axis for full signal
t_total = 0 : 1/Fs : (N * Ts - 1/Fs);

% Plot QPSK modulated signal
figure;
plot(t_total, qpsk_signal);
xlabel('Time (s)');
ylabel('Amplitude');
title('QPSK Modulated Waveform');

% Frequency spectrum using FFT
L = length(qpsk_signal);
Y = fft(qpsk_signal);
P2 = abs(Y/L);
P1 = P2(1 : floor(L/2)+1);
P1(2:end-1) = 2 * P1(2:end-1);
f_axis = Fs * (0 : floor(L/2)) / L;

% Plot frequency spectrum
figure;
plot(f_axis, P1);
xlabel('Frequency (Hz)');
ylabel('Magnitude');
title('Frequency Spectrum of QPSK');

% Constellation Diagram
figure;
plot(real(qpsk_symbols), imag(qpsk_symbols), 'o', 'LineWidth', 2, 'MarkerSize', 8);
grid on;
xlabel('In-phase');
ylabel('Quadrature');
title('Constellation Diagram of QPSK');
xlim([-2 2]);
ylim([-2 2]);

% Save data for CNN dataset
modulatedSignal = qpsk_signal;

% --- ADD REAL-WORLD RF NOISE (AWGN) ---
SNR_dB = 15; % Signal-to-Noise Ratio (15 dB is realistic. Lower = noisier)

% Calculate signal power and required noise power
signal_power = mean(modulatedSignal.^2);
noise_power = signal_power / (10^(SNR_dB / 10));

% Generate Gaussian noise and add it to the clean signal
noise = sqrt(noise_power) * randn(size(modulatedSignal));
modulatedSignal = modulatedSignal + noise;

save('qpsk_dataset.mat', 'modulatedSignal', 'Fs', 'bit_seq');

% --- EXPORT TO AUDIO FOR OVER-THE-AIR TESTING ---
audio_out = modulatedSignal / max(abs(modulatedSignal));
if isrow(audio_out)
    audio_out = audio_out';
end
audiowrite('QPSK_test.wav', audio_out, Fs);
fprintf('Successfully generated QPSK dataset and exported audio file.\n');