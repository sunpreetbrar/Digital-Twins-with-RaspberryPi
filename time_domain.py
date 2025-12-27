import scipy.io
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, medfilt
from scipy.stats import kurtosis, spearmanr
import os


# Parameters
fs = 97656  # Hz
folder_path = r'C:\Users\Tejas Raval\PyCharmMiscProject\MATLAB data'

# Signal cleaning
def bandpass_filter(data, fs, lowcut=500, highcut=10000, order=4):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data)

# Moving average
def moving_average(x, w=3):
    return np.convolve(x, np.ones(w)/w, mode='same')

# Feature storage
rms_values = []
kurtosis_values = []
crest_factors = []

# Loop over all 50 days
for day in range(1, 51):
    file_path = os.path.join(folder_path, f'{day}.mat')
    try:
        mat_data = scipy.io.loadmat(file_path)
        vibration = mat_data['vibration'].flatten()

        # Preprocess
        vibration = vibration - np.mean(vibration)
        filtered = bandpass_filter(vibration, fs)

        # RMS
        rms = np.sqrt(np.mean(filtered**2))
        rms_values.append(rms)

        # Kurtosis
        k = kurtosis(filtered)
        kurtosis_values.append(k)

        # Crest Factor
        peak = np.max(np.abs(filtered))
        cf = peak / rms
        crest_factors.append(cf)

    except Exception as e:
        print(f"Error on Day {day}: {e}")
        rms_values.append(np.nan)
        kurtosis_values.append(np.nan)
        crest_factors.append(np.nan)

# Convert to arrays
rms_array = np.array(rms_values)
kurt_array = np.array(kurtosis_values)
crest_array = np.array(crest_factors)

# Smooth RMS using median + moving average
rms_median = medfilt(rms_array, kernel_size=3)
rms_smoothed = moving_average(rms_median, w=3)

# Smooth Crest Factor using moving average only
crest_smoothed = moving_average(crest_array, w=3)

# Plot all features
plt.figure(figsize=(12, 6))
plt.plot(range(1, 51), rms_smoothed, label='RMS (Smoothed)', color='blue', marker='o')
plt.plot(range(1, 51), kurt_array, label='Kurtosis (Raw)', color='purple', marker='s')
plt.plot(range(1, 51), crest_smoothed, label='Crest Factor (Smoothed)', color='green', marker='^')
plt.title("Combined Feature Trend Over 50 Days")
plt.xlabel("Day")
plt.ylabel("Feature Value")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
