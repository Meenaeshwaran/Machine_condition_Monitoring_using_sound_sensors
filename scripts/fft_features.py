import os
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.stats import gmean

# Define directories
RAW_DIR = "../data/raw_normal"
PROCESSED_CSV = "../data/processed/processed_audio.csv"

# Ensure output directory exists
os.makedirs(os.path.dirname(PROCESSED_CSV), exist_ok=True)

# Helper to compute FFT-based features
def extract_fft_features(file_path):
    try:
        sample_rate, data = wavfile.read(file_path)
        if data.ndim > 1:
            data = data.mean(axis=1)  # Convert to mono

        duration_sec = len(data) / sample_rate

        # FFT
        N = len(data)
        fft_values = np.fft.fft(data)
        fft_magnitude = np.abs(fft_values[:N // 2])
        freqs = np.fft.fftfreq(N, d=1/sample_rate)[:N // 2]

        # Avoid zeros for geometric mean
        safe_magnitude = np.where(fft_magnitude == 0, 1e-10, fft_magnitude)

        total_energy = np.sum(fft_magnitude ** 2)
        peak_freq = freqs[np.argmax(fft_magnitude)]
        mean_freq = np.sum(freqs * fft_magnitude) / np.sum(fft_magnitude)
        bandwidth = np.sqrt(np.sum(((freqs - mean_freq) ** 2) * fft_magnitude) / np.sum(fft_magnitude))
        cumulative_energy = np.cumsum(fft_magnitude ** 2)
        median_freq = freqs[np.searchsorted(cumulative_energy, cumulative_energy[-1] / 2)]
        rolloff_freq = freqs[np.searchsorted(cumulative_energy, 0.85 * cumulative_energy[-1])]
        spectral_flatness = gmean(safe_magnitude) / np.mean(safe_magnitude)

        return {
            "filename": os.path.basename(file_path),
            "duration_sec": duration_sec,
            "sample_rate": sample_rate,
            "peak_freq": peak_freq,
            "mean_freq": mean_freq,
            "bandwidth": bandwidth,
            "median_freq": median_freq,
            "rolloff_freq": rolloff_freq,
            "total_energy": total_energy,
            "spectral_flatness": spectral_flatness
        }
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

# Process all .wav files in raw directory
features_list = []
for fname in os.listdir(RAW_DIR):
    if fname.endswith(".wav"):
        full_path = os.path.join(RAW_DIR, fname)
        features = extract_fft_features(full_path)
        if features:
            features_list.append(features)

# Create DataFrame and save
df = pd.DataFrame(features_list)
df.to_csv(PROCESSED_CSV, index=False)
df.head()
