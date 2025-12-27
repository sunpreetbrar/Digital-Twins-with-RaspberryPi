import scipy.io
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
import os

# Sampling frequency
fs = 97656
folder_path = r'C:\Users\Tejas Raval\PyCharmMiscProject\MATLAB data'

# Bandpass filter to clean signal
def bandpass_filter(data, fs, lowcut=500, highcut=10000, order=4):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data)

# Helper function to process and FFT
def process_fft(day):
    file_path = os.path.join(folder_path, f'{day}.mat')
    mat_data = scipy.io.loadmat(file_path)
    vibration = mat_data['vibration'].flatten()
    vibration = vibration - np.mean(vibration)
    filtered = bandpass_filter(vibration, fs)

    N = len(filtered)
    fft_vals = np.fft.fft(filtered)
    fft_freqs = np.fft.fftfreq(N, 1/fs)

    pos_mask = fft_freqs > 0
    return fft_freqs[pos_mask], np.abs(fft_vals[pos_mask])

# Get FFT data for Day 1, 26, 50
freqs_1, fft_1 = process_fft(1)
freqs_26, fft_26 = process_fft(26)
freqs_50, fft_50 = process_fft(50)

# Plot
plt.figure(figsize=(12, 5))
plt.plot(freqs_1, fft_1, label='Day 1 (Healthy)', color='green')
plt.plot(freqs_26, fft_26, label='Day 26 (Mid)', color='gold')
plt.plot(freqs_50, fft_50, label='Day 50 (Faulty)', color='red')
plt.title("FFT Comparison: Day 1 vs Day 26 vs Day 50")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")
plt.xlim(0, 5000)  # Focus on relevant frequency range
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
