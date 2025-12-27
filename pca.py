import scipy.io
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, medfilt
from scipy.fft import fft
from scipy.stats import kurtosis, skew, spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import os

# ========================
# 1. PARAMETERS & SETUP
# ========================
fs = 97656  # Sampling frequency
folder_path = r'C:\Users\Tejas Raval\PyCharmMiscProject\MATLAB data'

plt.style.use('seaborn-v0_8')
plt.rcParams.update({
    'font.size': 12,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'lines.markersize': 8,
    'lines.linewidth': 2,
    'axes.titlesize': 14,
    'axes.titlepad': 15
})


# ========================
# 2. SIGNAL PROCESSING
# ========================
def bandpass_filter(data, fs, lowcut=500, highcut=10000, order=4):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data)


def clean_signal(signal, fs):
    signal = signal - np.mean(signal)
    filtered = bandpass_filter(signal, fs)
    return filtered


def moving_average(x, w=3):
    return np.convolve(x, np.ones(w) / w, mode='same')


# ========================
# 3. FEATURE EXTRACTION
# ========================
def extract_features(signal, fs):
    n = len(signal)
    features = {
        'rms': np.sqrt(np.mean(signal ** 2)),
        'kurtosis': kurtosis(signal),
        'crest_factor': np.max(np.abs(signal)) / np.sqrt(np.mean(signal ** 2)),
        'skewness': skew(signal),
        'peak_to_peak': np.ptp(signal),
        'shape_factor': np.sqrt(np.mean(signal ** 2)) / np.mean(np.abs(signal)),
        'impulse_factor': np.max(np.abs(signal)) / np.mean(np.abs(signal))
    }
    return features


# ========================
# 4. MAIN PROCESSING LOOP
# ========================
all_features = []
valid_days = []
filtered_feature_names = None

for day in range(1, 51):
    try:
        file_path = os.path.join(folder_path, f'{day}.mat')
        mat_data = scipy.io.loadmat(file_path)
        vibration = mat_data['vibration'].flatten()
        cleaned = clean_signal(vibration, fs)

        feats = extract_features(cleaned, fs)
        all_features.append(feats)
        valid_days.append(day)

        if filtered_feature_names is None:
            filtered_feature_names = list(feats.keys())

    except Exception as e:
        print(f"Skipping Day {day}: {e}")
        continue

# Convert to feature matrix
X = np.array([[feat[f] for f in filtered_feature_names] for feat in all_features])


# ========================
# 5. EDGE-PRESERVING SMOOTHING
# ========================
def smooth_preserve_edges(data):
    """Smooths data while keeping first/last points raw"""
    smoothed = moving_average(medfilt(data, kernel_size=3), w=3)
    smoothed[0] = data[0]  # Preserve Day 1
    smoothed[-1] = data[-1]  # Preserve Day 50
    return smoothed


# Apply to RMS and Crest Factor
rms_idx = filtered_feature_names.index('rms')
crest_idx = filtered_feature_names.index('crest_factor')

X[:, rms_idx] = smooth_preserve_edges(X[:, rms_idx])
X[:, crest_idx] = smooth_preserve_edges(X[:, crest_idx])

# ========================
# 6. PCA HEALTH INDEX
# ========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=0.95)
principal_components = pca.fit_transform(X_scaled)
health_index = principal_components[:, 0]

# Enforce monotonic increase
if spearmanr(health_index, valid_days)[0] < 0:
    health_index *= -1

# Normalize to 0-100%
health_index = (health_index - health_index.min()) / (health_index.max() - health_index.min()) * 100

# ========================
# 7. VISUALIZATION
# ========================
plt.figure(figsize=(12, 6))

# Plot full health index
plt.plot(valid_days, health_index, 'r-*', linewidth=2, markersize=8, label='Health Index')
plt.fill_between(valid_days, health_index, alpha=0.2, color='r')

# Threshold lines
plt.axhline(50, color='orange', linestyle='--', label='Warning Threshold (50%)')
plt.axhline(95, color='red', linestyle='--', label='Critical Threshold (95%)')

# Formatting
plt.title("Bearing Health Index")
plt.xlabel("Day")
plt.ylabel("Degradation %")
plt.ylim(0, 105)
plt.xticks(np.arange(0, 51, 5))
plt.grid(True, alpha=0.3)
plt.legend(loc='lower right')
plt.tight_layout()
plt.show()

# ========================
# 8. VALIDATION METRICS
# ========================
print("\nValidation Metrics:")
print(f"Spearman's ρ: {spearmanr(health_index, valid_days)[0]:.3f}")
print(f"Day 1 Health: {health_index[0]:.1f}%")
print(f"Day 50 Health: {health_index[-1]:.1f}%")
print(f"Maximum Health: {health_index.max():.1f}%")

# ========================
# 9. FEATURE IMPORTANCE
# ========================
# ========================
# 9. FEATURE IMPORTANCE (TOP 7 FEATURES)
# ========================
plt.figure(figsize=(10, 6))
sorted_idx = np.argsort(np.abs(pca.components_[0]))[::-1]
plt.barh(np.array(filtered_feature_names)[sorted_idx[:7]], 
         pca.components_[0][sorted_idx[:7]],
         color='royalblue')
plt.title("Top 7 Contributing Features")  
plt.xlabel("PCA Component Weight")
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.show()