% dpsk2_modulated.m

Fs = 10000;
bitrate = 1000;
Tb = 1/bitrate;
N = 100000;
bit_seq = randi([0 1], 1, N);
t = 0 : 1/Fs : Tb - 1/Fs;

% 2-DPSK MODULATION
fc = 1000;
dpsk2_signal = [];
current_phase = 0; % Initial reference phase
dpsk_symbols = zeros(1, N);

for i = 1:N
    % In differential PSK, a '1' changes the phase by 180 degrees (pi)
    % A '0' means the phase stays the same as the previous symbol
    if bit_seq(i) == 1
        current_phase = current_phase + pi;
    end
    
    % Keep phase wrapped between 0 and 2*pi
    current_phase = mod(current_phase, 2*pi);
    
    % Store the complex symbol for the constellation diagram
    dpsk_symbols(i) = exp(1j * current_phase);
    
    % Generate the modulated analog waveform
    mod_bit = cos(2 * pi * fc * t + current_phase);
    dpsk2_signal = [dpsk2_signal mod_bit];
end

% Time axis for full signal
t_total = 0 : 1/Fs : (N * Tb - 1/Fs);

% Plot 2-DPSK modulated signal
figure;
plot(t_total, dpsk2_signal);
xlabel('Time (s)');
ylabel('Amplitude');
title('2-DPSK Modulated');

% Frequency spectrum using FFT
L = length(dpsk2_signal);
Y = fft(dpsk2_signal);
P2 = abs(Y/L);
P1 = P2(1 : floor(L/2)+1);
P1(2:end-1) = 2 * P1(2:end-1);
f_axis = Fs * (0 : floor(L/2)) / L;

% Plot frequency spectrum
figure;
plot(f_axis, P1);
xlabel('Frequency (Hz)');
ylabel('Magnitude');
title('Frequency Spectrum of 2-DPSK');

% Constellation Diagram
figure;
plot(real(dpsk_symbols), imag(dpsk_symbols), 'o', 'LineWidth', 2, 'MarkerSize', 8);
grid on;
xlabel('In-phase');
ylabel('Quadrature');
title('Constellation Diagram of 2-DPSK');
xlim([-1.5 1.5]);
ylim([-1.5 1.5]);

% Save data for CNN dataset
modulatedSignal = dpsk2_signal;

% --- ADD REAL-WORLD RF NOISE (AWGN) ---
SNR_dB = 15; % Signal-to-Noise Ratio (15 dB is realistic. Lower = noisier)

% Calculate signal power and required noise power
signal_power = mean(modulatedSignal.^2);
noise_power = signal_power / (10^(SNR_dB / 10));

% Generate Gaussian noise and add it to the clean signal
noise = sqrt(noise_power) * randn(size(modulatedSignal));
modulatedSignal = modulatedSignal + noise;

save('2dpsk_dataset.mat', 'modulatedSignal', 'Fs', 'bit_seq');

% --- EXPORT TO AUDIO FOR OVER-THE-AIR TESTING ---
audio_out = modulatedSignal / max(abs(modulatedSignal));
if isrow(audio_out)
    audio_out = audio_out';
end
audiowrite('2DPSK_test.wav', audio_out, Fs);
fprintf('Successfully generated 2-DPSK dataset and exported audio file.\n');