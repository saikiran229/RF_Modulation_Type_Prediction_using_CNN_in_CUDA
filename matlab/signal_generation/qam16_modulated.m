% qam16_modulated.m

Fs = 10000;
symbol_rate = 1000;
Ts = 1/symbol_rate;
N = 100000; % Number of symbols
bit_seq = randi([0 1], 1, 4*N); % 16-QAM uses 4 bits per symbol
t = 0 : 1/Fs : Ts - 1/Fs;

% 16-QAM MODULATION
fc = 1000;
qam16_signal = [];
qam16_symbols = zeros(1, N);

for i = 1:N
    % Extract 4 bits for the current symbol
    b0 = bit_seq(4*i - 3);
    b1 = bit_seq(4*i - 2);
    b2 = bit_seq(4*i - 1);
    b3 = bit_seq(4*i);
    
    % Gray-coded mapping for I-channel (In-phase)
    if b0 == 0 && b1 == 0; I = -3;
    elseif b0 == 0 && b1 == 1; I = -1;
    elseif b0 == 1 && b1 == 1; I = 1;
    elseif b0 == 1 && b1 == 0; I = 3;
    end
    
    % Gray-coded mapping for Q-channel (Quadrature)
    if b2 == 0 && b3 == 0; Q = -3;
    elseif b2 == 0 && b3 == 1; Q = -1;
    elseif b2 == 1 && b3 == 1; Q = 1;
    elseif b2 == 1 && b3 == 0; Q = 3;
    end
    
    % Store the complex symbol for the constellation diagram
    qam16_symbols(i) = I + 1j*Q;
    
    % Generate the modulated analog waveform for this symbol
    mod_symbol = I * cos(2 * pi * fc * t) - Q * sin(2 * pi * fc * t);
    qam16_signal = [qam16_signal mod_symbol];
end

% Time axis for full signal
t_total = 0 : 1/Fs : (N * Ts - 1/Fs);

% Plot 16-QAM modulated signal
figure;
plot(t_total, qam16_signal);
xlabel('Time (s)');
ylabel('Amplitude');
title('16-QAM Modulated Waveform');

% Frequency spectrum using FFT
L = length(qam16_signal);
Y = fft(qam16_signal);
P2 = abs(Y/L);
P1 = P2(1 : floor(L/2)+1);
P1(2:end-1) = 2 * P1(2:end-1);
f_axis = Fs * (0 : floor(L/2)) / L;

% Plot frequency spectrum
figure;
plot(f_axis, P1);
xlabel('Frequency (Hz)');
ylabel('Magnitude');
title('Frequency Spectrum of 16-QAM');

% Constellation Diagram
figure;
plot(real(qam16_symbols), imag(qam16_symbols), 'o', 'LineWidth', 2, 'MarkerSize', 8);
grid on;
xlabel('In-phase');
ylabel('Quadrature');
title('Constellation Diagram of 16-QAM');
xlim([-4 4]);
ylim([-4 4]);

% Save data for CNN dataset
modulatedSignal = qam16_signal;

% --- ADD REAL-WORLD RF NOISE (AWGN) ---
SNR_dB = 15; % Signal-to-Noise Ratio (15 dB is realistic. Lower = noisier)

% Calculate signal power and required noise power
signal_power = mean(modulatedSignal.^2);
noise_power = signal_power / (10^(SNR_dB / 10));

% Generate Gaussian noise and add it to the clean signal
noise = sqrt(noise_power) * randn(size(modulatedSignal));
modulatedSignal = modulatedSignal + noise;

save('qam16_dataset.mat', 'modulatedSignal', 'Fs', 'bit_seq');

% --- EXPORT TO AUDIO FOR OVER-THE-AIR TESTING ---
audio_out = modulatedSignal / max(abs(modulatedSignal));
if isrow(audio_out)
    audio_out = audio_out';
end
audiowrite('16QAM_test.wav', audio_out, Fs);
fprintf('Successfully generated 16-QAM dataset and exported audio file.\n');