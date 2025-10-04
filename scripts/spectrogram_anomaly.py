import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import tkinter as tk
from tkinter import ttk
import glob
from scipy import signal
from scipy.io import wavfile
import warnings
warnings.filterwarnings('ignore')

class MachineMonitoringGUI:
    def __init__(self, master):
        self.master = master
        self.master.title("Machine Condition Monitoring")
        self.master.configure(bg='#2E3440')  # Dark theme
        
        # Set to full screen by default
        self.fullscreen = True
        self.toggle_fullscreen()
        
        # Key bindings for exiting fullscreen with Escape
        self.master.bind("<Escape>", self.end_fullscreen)
        self.master.bind("<F11>", self.toggle_fullscreen)
        
        # Set style with increased font sizes
        style = ttk.Style()
        style.theme_use('clam')
        style.configure("TFrame", background='#2E3440')
        style.configure("TLabel", background='#2E3440', foreground='#ECEFF4', font=('Arial', 12))  # Increased font size
        style.configure("Alert.TLabel", background='#2E3440', foreground='#BF616A', font=('Arial', 13, 'bold'))  # Increased font size
        style.configure("Normal.TLabel", background='#2E3440', foreground='#A3BE8C', font=('Arial', 13, 'bold'))  # Increased font size
        style.configure("Header.TLabel", background='#2E3440', foreground='#88C0D0', font=('Arial', 16, 'bold'))  # Increased font size
        style.configure("Status.TLabel", background='#2E3440', foreground='#D8DEE9', font=('Arial', 11))
        style.configure("Insight.TLabel", background='#2E3440', foreground='#EBCB8B', font=('Arial', 13))  # New style for insights
        
        # Paths
        self.raw_audio_dir = "../data/raw_anomaly"
        self.baseline_dir = "../data/base"
        
        # Load audio files
        self.raw_files = glob.glob(os.path.join(self.raw_audio_dir, "*.wav"))
        self.baseline_files = glob.glob(os.path.join(self.baseline_dir, "*.wav"))
        
        if not self.raw_files or not self.baseline_files:
            error_frame = ttk.Frame(self.master)
            error_frame.pack(fill=tk.BOTH, expand=True)
            ttk.Label(error_frame, text="Error: No audio files found in the specified directories", style="Alert.TLabel").pack(pady=20)
            return
            
        # Load first files
        self.current_raw_index = 0
        self.current_baseline_index = 0
        self.current_raw = self.raw_files[self.current_raw_index]
        self.current_baseline = self.baseline_files[self.current_baseline_index]
        
        # Auto-rotation variables
        self.auto_rotation = True
        self.rotation_delay = 5000  # 5 seconds in milliseconds
        
        # Create main frame
        self.main_frame = ttk.Frame(self.master)
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)  # Increased padding
        
        # Create figure for spectrograms
        self.fig = Figure(figsize=(12, 6), dpi=100, facecolor='#2E3440')
        
        # Setup spectrogram area
        self.setup_spectrograms()
        
        # Status bar
        self.status_frame = ttk.Frame(self.main_frame)
        self.status_frame.pack(fill=tk.X, pady=(10, 5))  # Increased padding
        
        self.file_status_label = ttk.Label(self.status_frame, text="", style="Status.TLabel")
        self.file_status_label.pack(side=tk.LEFT)
        
        self.auto_rotation_label = ttk.Label(self.status_frame, text="Auto-rotation: ON", style="Status.TLabel")
        self.auto_rotation_label.pack(side=tk.RIGHT)
        
        # Analysis panel
        self.analysis_frame = ttk.Frame(self.main_frame)
        self.analysis_frame.pack(fill=tk.X, pady=15)  # Increased vertical padding
        
        # Setup analysis panel
        self.setup_analysis_panel()
        
        # Create references for colorbars
        self.spec_colorbar = None
        self.diff_colorbar = None
        
        # Perform initial analysis
        self.analyze_audio()
        
        # Start auto-rotation
        if self.auto_rotation:
            self.master.after(self.rotation_delay, self.rotate_files)
    
    def toggle_fullscreen(self, event=None):
        self.fullscreen = not self.fullscreen
        self.master.attributes("-fullscreen", self.fullscreen)
        return "break"  # Prevent further handling of the event
        
    def end_fullscreen(self, event=None):
        self.fullscreen = False
        self.master.attributes("-fullscreen", False)
        return "break"  # Prevent further handling of the event
        
    def setup_spectrograms(self):
        # Create a frame for the spectrograms
        spec_frame = ttk.Frame(self.main_frame)
        spec_frame.pack(fill=tk.BOTH, expand=True)
        
        # Create canvas for matplotlib figure
        self.canvas = FigureCanvasTkAgg(self.fig, master=spec_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Setup subplots
        gs = self.fig.add_gridspec(2, 2, width_ratios=[1, 1], height_ratios=[4, 1])
        
        # Baseline spectrogram
        self.ax1 = self.fig.add_subplot(gs[0, 0])
        self.ax1.set_title("Baseline Spectrogram", color='white', fontweight='bold', fontsize=16)  # Increased font size
        self.ax1.set_ylabel("Frequency (Hz)", color='white', fontweight='bold', fontsize=14)  # Increased font size
        self.ax1.tick_params(colors='white', labelsize=12)  # Increased tick label size
        
        # Raw audio spectrogram
        self.ax2 = self.fig.add_subplot(gs[0, 1])
        self.ax2.set_title("Current Audio Spectrogram", color='white', fontweight='bold', fontsize=16)  # Increased font size
        self.ax2.tick_params(colors='white', labelsize=12)  # Increased tick label size
        
        # Difference spectrogram
        self.ax3 = self.fig.add_subplot(gs[1, :])
        self.ax3.set_title("Spectrogram Difference", color='white', fontweight='bold', fontsize=16)  # Increased font size
        self.ax3.set_xlabel("Time (s)", color='white', fontweight='bold', fontsize=14)  # Increased font size
        self.ax3.set_ylabel("Frequency (Hz)", color='white', fontweight='bold', fontsize=14)  # Increased font size
        self.ax3.tick_params(colors='white', labelsize=12)  # Increased tick label size
        
        # Tight layout
        self.fig.tight_layout()
        
    def setup_analysis_panel(self):
        # Create frames for analysis results with better layout
        results_frame = ttk.Frame(self.analysis_frame)
        results_frame.pack(fill=tk.X, pady=10)
        
        # Create columns with better spacing
        left_frame = ttk.Frame(results_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        right_frame = ttk.Frame(results_frame)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(10, 0))
        
        # Feature metrics
        ttk.Label(left_frame, text="AUDIO FEATURES", style="Header.TLabel").pack(anchor='w', pady=(0, 10))
        
        # Create a sub-frame for features to align them better
        features_frame = ttk.Frame(left_frame)
        features_frame.pack(fill=tk.X, pady=5)
        
        self.spectral_centroid_label = ttk.Label(features_frame, text="Spectral Centroid: ", style="TLabel")
        self.spectral_centroid_label.pack(anchor='w', pady=3)
        
        self.spectral_bandwidth_label = ttk.Label(features_frame, text="Spectral Bandwidth: ", style="TLabel")
        self.spectral_bandwidth_label.pack(anchor='w', pady=3)
        
        self.low_energy_label = ttk.Label(features_frame, text="Low Frequency Energy: ", style="TLabel")
        self.low_energy_label.pack(anchor='w', pady=3)
        
        self.high_energy_label = ttk.Label(features_frame, text="High Frequency Energy: ", style="TLabel")
        self.high_energy_label.pack(anchor='w', pady=3)
        
        # Insights panel with highlight style
        self.insights_frame = ttk.Frame(left_frame)
        self.insights_frame.pack(anchor='w', fill=tk.X, pady=(15, 5))
        
        ttk.Label(self.insights_frame, text="KEY INSIGHTS", style="Header.TLabel").pack(anchor='w', pady=(0, 10))
        
        self.spectrogram_insight_label = ttk.Label(self.insights_frame, text="", style="Insight.TLabel", wraplength=580)
        self.spectrogram_insight_label.pack(anchor='w', pady=5, fill=tk.X)
        
        # Comparisons and alerts
        ttk.Label(right_frame, text="CONDITION MONITORING", style="Header.TLabel").pack(anchor='w', pady=(0, 10))
        
        # Create a sub-frame for monitoring results to align them better
        monitoring_frame = ttk.Frame(right_frame)
        monitoring_frame.pack(fill=tk.X, pady=5)
        
        self.freq_shift_label = ttk.Label(monitoring_frame, text="Unexpected Frequency Shift: ", style="TLabel")
        self.freq_shift_label.pack(anchor='w', pady=3)
        
        self.harmonic_label = ttk.Label(monitoring_frame, text="New Harmonic Components: ", style="TLabel")
        self.harmonic_label.pack(anchor='w', pady=3)
        
        self.energy_label = ttk.Label(monitoring_frame, text="Energy Distribution Change: ", style="TLabel")
        self.energy_label.pack(anchor='w', pady=3)
        
        self.anomaly_score_label = ttk.Label(monitoring_frame, text="Overall Anomaly Score: ", style="TLabel")
        self.anomaly_score_label.pack(anchor='w', pady=3)
        
        # Anomaly explanation with better styling and prominence
        anomaly_frame = ttk.Frame(right_frame)
        anomaly_frame.pack(anchor='w', fill=tk.X, pady=(15, 5))
        
        self.anomaly_explanation_label = ttk.Label(anomaly_frame, text="", style="TLabel", wraplength=580)
        self.anomaly_explanation_label.pack(anchor='w', pady=5, fill=tk.X)

    def compute_spectral_centroid(self, y, sr):
        """Calculate spectral centroid using NumPy"""
        magnitudes = np.abs(np.fft.rfft(y))
        freqs = np.fft.rfftfreq(len(y), 1.0/sr)
        return np.sum(magnitudes * freqs) / np.sum(magnitudes)
    
    def compute_spectral_bandwidth(self, y, sr):
        """Calculate spectral bandwidth using NumPy"""
        magnitudes = np.abs(np.fft.rfft(y))
        freqs = np.fft.rfftfreq(len(y), 1.0/sr)
        centroid = np.sum(magnitudes * freqs) / np.sum(magnitudes)
        return np.sqrt(np.sum(magnitudes * ((freqs - centroid) ** 2)) / np.sum(magnitudes))

    def compute_band_energy(self, spectrogram, freq_array, low_cutoff, high_cutoff):
        """Calculate energy in a specific frequency band"""
        band_indices = np.where((freq_array >= low_cutoff) & (freq_array <= high_cutoff))[0]
        if len(band_indices) > 0:
            return np.mean(np.mean(spectrogram[band_indices, :]))
        return 0
    def analyze_audio(self):
        # Update file status
        raw_filename = os.path.basename(self.current_raw)
        baseline_filename = os.path.basename(self.current_baseline)
        self.file_status_label.config(text=f"Analyzing: {raw_filename} vs {baseline_filename}")
        
        # Load audio files
        sr_baseline, y_baseline = wavfile.read(self.current_baseline)
        sr_raw, y_raw = wavfile.read(self.current_raw)
        
        # Normalize to -1.0 to 1.0 range
        if y_baseline.dtype != np.float32:
            y_baseline = y_baseline.astype(np.float32) / np.max(np.abs(y_baseline))
        if y_raw.dtype != np.float32:
            y_raw = y_raw.astype(np.float32) / np.max(np.abs(y_raw))
        
        # Make mono if stereo
        if len(y_baseline.shape) > 1:
            y_baseline = np.mean(y_baseline, axis=1)
        if len(y_raw.shape) > 1:
            y_raw = np.mean(y_raw, axis=1)
        
        # Generate spectrograms with better resolution
        nperseg = 2048  # Window size for better frequency resolution
        noverlap = nperseg // 2  # 50% overlap for smoother spectrograms
        
        f_baseline, t_baseline, Sxx_baseline = signal.spectrogram(
            y_baseline, sr_baseline, nperseg=nperseg, noverlap=noverlap)
        f_raw, t_raw, Sxx_raw = signal.spectrogram(
            y_raw, sr_raw, nperseg=nperseg, noverlap=noverlap)
        
        # Convert to dB scale
        Sxx_baseline_db = 10 * np.log10(Sxx_baseline + 1e-12)
        Sxx_raw_db = 10 * np.log10(Sxx_raw + 1e-12)
        
        # Calculate difference
        # Ensure both spectrograms have the same shape for comparison
        min_freq = min(len(f_baseline), len(f_raw))
        min_time = min(len(t_baseline), len(t_raw))
        
        f_common = f_baseline[:min_freq]
        t_common = t_baseline[:min_time]
        
        Sxx_baseline_db_common = Sxx_baseline_db[:min_freq, :min_time]
        Sxx_raw_db_common = Sxx_raw_db[:min_freq, :min_time]
        
        Sxx_diff_db = Sxx_raw_db_common - Sxx_baseline_db_common
        
        # Define frequency bands for analysis
        low_band = (20, 500)    # Low frequency band (Hz)
        mid_band = (500, 2000)  # Mid frequency band (Hz)
        high_band = (2000, 8000)  # High frequency band (Hz)
        
        # Extract features
        spectral_centroid_baseline = self.compute_spectral_centroid(y_baseline, sr_baseline)
        spectral_centroid_raw = self.compute_spectral_centroid(y_raw, sr_raw)
        
        spectral_bandwidth_baseline = self.compute_spectral_bandwidth(y_baseline, sr_baseline)
        spectral_bandwidth_raw = self.compute_spectral_bandwidth(y_raw, sr_raw)
        
        # Calculate band energies
        low_energy_baseline = self.compute_band_energy(Sxx_baseline_db, f_baseline, low_band[0], low_band[1])
        low_energy_raw = self.compute_band_energy(Sxx_raw_db, f_raw, low_band[0], low_band[1])
        
        high_energy_baseline = self.compute_band_energy(Sxx_baseline_db, f_baseline, high_band[0], high_band[1])
        high_energy_raw = self.compute_band_energy(Sxx_raw_db, f_raw, high_band[0], high_band[1])
        
        # Calculate energy ratios
        energy_ratio_baseline = high_energy_baseline / (low_energy_baseline + 1e-12)
        energy_ratio_raw = high_energy_raw / (low_energy_raw + 1e-12)
        
        # Clear previous plots
        self.ax1.clear()
        self.ax2.clear()
        self.ax3.clear()
        
        # Remove any existing colorbars to avoid overlapping
        if self.spec_colorbar is not None:
            self.spec_colorbar.remove()
        if self.diff_colorbar is not None:
            self.diff_colorbar.remove()
        
        # Improved color map for better human interpretability
        spec_cmap = 'viridis'  # More visually intuitive colormap for humans
        diff_cmap = 'coolwarm'  # Improved difference colormap (blue=negative, red=positive)
        
        # Plot spectrograms with enhanced visualization
        # First spectrogram - Baseline
        im1 = self.ax1.pcolormesh(t_baseline, f_baseline, Sxx_baseline_db, 
                                  cmap=spec_cmap, shading='gouraud', vmin=-80, vmax=0)
        self.ax1.set_title("Baseline Spectrogram", color='white', fontweight='bold', fontsize=16)
        self.ax1.set_ylabel("Frequency (Hz)", color='white', fontweight='bold', fontsize=14)
        self.ax1.tick_params(colors='white', labelsize=12)
        self.ax1.set_ylim(0, 8000)  # Limit to human hearing range
        
        # Add frequency band labels with readable text
        self.ax1.axhline(y=low_band[1], color='#ECEFF4', alpha=0.7, linestyle='--', linewidth=1.5)
        self.ax1.axhline(y=high_band[0], color='#ECEFF4', alpha=0.7, linestyle='--', linewidth=1.5)
        self.ax1.text(t_baseline[-1]*1.02, low_band[1]/2, "Low Freq", color='#ECEFF4', fontsize=12, ha='left', va='center')
        self.ax1.text(t_baseline[-1]*1.02, (mid_band[0]+mid_band[1])/2, "Mid Freq", color='#ECEFF4', fontsize=12, ha='left', va='center')
        self.ax1.text(t_baseline[-1]*1.02, (high_band[0]+high_band[1])/2, "High Freq", color='#ECEFF4', fontsize=12, ha='left', va='center')
        
        # Second spectrogram - Current Audio
        im2 = self.ax2.pcolormesh(t_raw, f_raw, Sxx_raw_db, 
                                  cmap=spec_cmap, shading='gouraud', vmin=-80, vmax=0)
        self.ax2.set_title("Current Audio Spectrogram", color='white', fontweight='bold', fontsize=16)
        self.ax2.tick_params(colors='white', labelsize=12)
        self.ax2.set_ylim(0, 8000)  # Limit to human hearing range
        
        # Add frequency band markers to second plot as well
        self.ax2.axhline(y=low_band[1], color='#ECEFF4', alpha=0.7, linestyle='--', linewidth=1.5)
        self.ax2.axhline(y=high_band[0], color='#ECEFF4', alpha=0.7, linestyle='--', linewidth=1.5)
        
        # Add colorbar for the spectrograms with better labeling
        # Store reference to the colorbar to be able to remove it later
        self.spec_colorbar = self.fig.colorbar(im2, ax=[self.ax1, self.ax2], orientation='vertical', pad=0.1, aspect=30)
        self.spec_colorbar.ax.tick_params(colors='white', labelsize=11)
        self.spec_colorbar.set_label('Power (dB)', color='white', fontsize=12, rotation=270, labelpad=15)
        
        # Difference spectrogram with improved color scale for better interpretability
        im3 = self.ax3.pcolormesh(t_common, f_common, Sxx_diff_db, 
                                  cmap=diff_cmap, shading='gouraud', vmin=-15, vmax=15)
        self.ax3.set_title("Spectrogram Difference", color='white', fontweight='bold', fontsize=16)
        self.ax3.set_xlabel("Time (s)", color='white', fontweight='bold', fontsize=14)
        self.ax3.set_ylabel("Frequency (Hz)", color='white', fontweight='bold', fontsize=14)
        self.ax3.tick_params(colors='white', labelsize=12)
        self.ax3.set_ylim(0, 8000)  # Limit to human hearing range
        
        # Add frequency band markers to difference plot
        self.ax3.axhline(y=low_band[1], color='#ECEFF4', alpha=0.7, linestyle='--', linewidth=1.5)
        self.ax3.axhline(y=high_band[0], color='#ECEFF4', alpha=0.7, linestyle='--', linewidth=1.5)
        
        # Add colorbar for the difference spectrogram with better labeling
        # Store reference to the colorbar to be able to remove it later
        self.diff_colorbar = self.fig.colorbar(im3, ax=self.ax3, orientation='vertical', pad=0.1, aspect=30)
        self.diff_colorbar.ax.tick_params(colors='white', labelsize=11)
        self.diff_colorbar.set_label('Difference (dB)', color='white', fontsize=12, rotation=270, labelpad=15)
        
        # Add annotations to highlight significant differences
        # Find regions with significant differences
        threshold = 10  # dB threshold for significant differences
        sig_diffs = np.where(np.abs(Sxx_diff_db) > threshold)
        
        # If there are significant differences, highlight the most extreme ones
        significant_points = []
        if len(sig_diffs[0]) > 0:
            # Find indices of the top 3 maximum absolute differences
            abs_diffs = np.abs(Sxx_diff_db[sig_diffs])
            if len(abs_diffs) > 3:
                top_indices = np.argsort(abs_diffs)[-3:]
            else:
                top_indices = np.argsort(abs_diffs)[-len(abs_diffs):]
            
            for idx in top_indices:
                freq_idx = sig_diffs[0][idx]
                time_idx = sig_diffs[1][idx]
                
                # Add marker to the difference plot
                self.ax3.plot(t_common[time_idx], f_common[freq_idx], 
                             'o', markersize=9, markeredgecolor='white', markerfacecolor='none')
                
                # Add text annotation
                diff_value = Sxx_diff_db[freq_idx, time_idx]
                direction = "higher" if diff_value > 0 else "lower"
                self.ax3.annotate(f"{abs(diff_value):.1f} dB {direction}", 
                                 (t_common[time_idx], f_common[freq_idx]),
                                 xytext=(10, 10), textcoords='offset points',
                                 color='white', fontsize=12, fontweight='bold',
                                 arrowprops=dict(arrowstyle='->', color='white'))
                
                # Store for insights
                significant_points.append((f_common[freq_idx], t_common[time_idx], diff_value))
        
        # Apply tight layout with more padding for better full-screen view and to avoid colorbar overlap
        self.fig.tight_layout(pad=2.0)
        # Draw the figure to make sure the layout adjusts properly
        self.canvas.draw()
        
        # Calculate comparison metrics
        centroid_diff_pct = abs(spectral_centroid_raw - spectral_centroid_baseline) / (spectral_centroid_baseline + 1e-10) * 100
        bandwidth_diff_pct = abs(spectral_bandwidth_raw - spectral_bandwidth_baseline) / (spectral_bandwidth_baseline + 1e-10) * 100
        energy_ratio_diff = abs(energy_ratio_raw - energy_ratio_baseline)
        
        # Update feature labels with larger font
        self.spectral_centroid_label.config(
            text=f"Spectral Centroid: {spectral_centroid_raw:.1f} Hz (Baseline: {spectral_centroid_baseline:.1f} Hz)")
        self.spectral_bandwidth_label.config(
            text=f"Spectral Bandwidth: {spectral_bandwidth_raw:.1f} Hz (Baseline: {spectral_bandwidth_baseline:.1f} Hz)")
        self.low_energy_label.config(
            text=f"Low Freq. Energy (20-500 Hz): {low_energy_raw:.1f} dB (Baseline: {low_energy_baseline:.1f} dB)")
        self.high_energy_label.config(
            text=f"High Freq. Energy (2-8 kHz): {high_energy_raw:.1f} dB (Baseline: {high_energy_baseline:.1f} dB)")
        
        # Define thresholds for anomaly detection
        centroid_threshold = 10  # % change in spectral centroid
        bandwidth_threshold = 15  # % change in spectral bandwidth
        energy_diff_threshold = 5  # dB difference in energy
        
        # Check for anomalies and update status
        freq_shift = "YES" if centroid_diff_pct > centroid_threshold else "NO"
        freq_shift_pct = centroid_diff_pct
        new_harmonics = "YES" if bandwidth_diff_pct > bandwidth_threshold else "NO"
        energy_change = "YES" if abs(low_energy_raw - low_energy_baseline) > energy_diff_threshold or \
                                abs(high_energy_raw - high_energy_baseline) > energy_diff_threshold else "NO"
        
        # Calculate overall anomaly score (0-100)
        # Calculate overall anomaly score (0-100) - Completely Revised Version

# First, get normalized metrics (how many times over threshold)
        anomaly_contributors = [
            min(centroid_diff_pct / centroid_threshold, 3),  # Cap at 3x threshold
            min(bandwidth_diff_pct / bandwidth_threshold, 3),
            min(abs(low_energy_raw - low_energy_baseline) / energy_diff_threshold, 3),
            min(abs(high_energy_raw - high_energy_baseline) / energy_diff_threshold, 3)
        ]

        # Apply a baseline subtraction - values below 70% of threshold don't contribute
        # This ensures normal operation stays in the low range (0-15%)
        adjusted_contributors = [(max(c - 0.7, 0) / 0.3) * 0.5 for c in anomaly_contributors]
        alerts_triggered = sum(1 for c in anomaly_contributors if c >= 1.0)

        # Calculate the score with a powerful exponential component
        # This creates clearer separation between normal and anomalous states
        max_contributor = max(anomaly_contributors)
        if max_contributor < 0.7:  # Normal operation (below 70% of threshold)
            anomaly_score = max(0, max_contributor - 0.5) * 20  # 0-10% range
        elif max_contributor < 1.0:  # Approaching threshold
            anomaly_score = 10 + (max_contributor - 0.7) * 100  # 10-40% range
        else:  # Exceeding threshold
            # Base score for exceeding threshold
            base_score = 40
            # Add more based on how much threshold is exceeded
            severity_factor = (max_contributor - 1.0) * 20
            # Add more if multiple metrics are affected
            breadth_factor = (alerts_triggered - 1) * 10
            anomaly_score = min(base_score + severity_factor + breadth_factor, 100)

        
        # Update comparison labels
        if freq_shift == "YES":
            self.freq_shift_label.config(text=f"Unexpected Frequency Shift: {freq_shift} ({freq_shift_pct:.1f}%)", style="Alert.TLabel")
        else:
            self.freq_shift_label.config(text=f"Unexpected Frequency Shift: {freq_shift}", style="Normal.TLabel")
        
        if new_harmonics == "YES":
            self.harmonic_label.config(text=f"New Harmonic Components: {new_harmonics} ({bandwidth_diff_pct:.1f}%)", style="Alert.TLabel")
        else:
            self.harmonic_label.config(text=f"New Harmonic Components: {new_harmonics}", style="Normal.TLabel")
            
        if energy_change == "YES":
            low_energy_diff = abs(low_energy_raw - low_energy_baseline)
            high_energy_diff = abs(high_energy_raw - high_energy_baseline)
            max_energy_diff = max(low_energy_diff, high_energy_diff)
            self.energy_label.config(text=f"Energy Distribution Change: {energy_change} ({max_energy_diff:.1f} dB)", style="Alert.TLabel")
        else:
            self.energy_label.config(text=f"Energy Distribution Change: {energy_change}", style="Normal.TLabel")
            
        # Update anomaly score with appropriate styling
        if anomaly_score > 50:
            self.anomaly_score_label.config(text=f"Overall Anomaly Score: {anomaly_score:.1f}%", style="Alert.TLabel")
        else:
            self.anomaly_score_label.config(text=f"Overall Anomaly Score: {anomaly_score:.1f}%", style="Normal.TLabel")
        
        # Generate spectrogram-specific insights - with more focus and shorter, clearer text
        insight_text = self.generate_spectrogram_insights(
            significant_points, 
            spectral_centroid_baseline, spectral_centroid_raw,
            low_energy_baseline, low_energy_raw,
            high_energy_baseline, high_energy_raw
        )
        self.spectrogram_insight_label.config(text=insight_text)
        
        # Generate anomaly explanation if needed - with more concise text
        if anomaly_score > 30:
            anomaly_explanation = self.generate_anomaly_explanation(
                freq_shift, freq_shift_pct,
                new_harmonics, bandwidth_diff_pct,
                energy_change, low_energy_raw - low_energy_baseline, high_energy_raw - high_energy_baseline
            )
            self.anomaly_explanation_label.config(text=anomaly_explanation, style="Alert.TLabel")
        else:
            self.anomaly_explanation_label.config(text="No significant anomalies detected in the audio.", style="Normal.TLabel")
    
    def generate_spectrogram_insights(self, significant_points, centroid_base, centroid_raw, 
                                     low_energy_base, low_energy_raw, high_energy_base, high_energy_raw):
        """Generate concise, human-readable insights about the spectrograms"""
        insights = []
        
        # Centroid shift interpretation - more concise
        centroid_diff = centroid_raw - centroid_base
        if abs(centroid_diff) > 50:
            if centroid_diff > 0:
                insights.append(f"🔼 FREQUENCY SHIFT: Higher frequencies (+{abs(centroid_diff):.1f} Hz). Potential bearing wear or friction increase.")
            else:
                insights.append(f"🔽 FREQUENCY SHIFT: Lower frequencies (-{abs(centroid_diff):.1f} Hz). Possible component loosening or speed reduction.")
        
        # Energy distribution interpretation - more focused
        low_energy_diff = low_energy_raw - low_energy_base
        high_energy_diff = high_energy_raw - high_energy_base
        
        if abs(low_energy_diff) > 3:
            direction = "increased" if low_energy_diff > 0 else "decreased"
            insights.append(f"🔊 LOW FREQUENCY: {direction} by {abs(low_energy_diff):.1f} dB. Indicates potential structural vibrations.")
            
        if abs(high_energy_diff) > 3:
            direction = "increased" if high_energy_diff > 0 else "decreased"
            insights.append(f"📡 HIGH FREQUENCY: {direction} by {abs(high_energy_diff):.1f} dB. Suggests bearing or gear mesh changes.")
        
        # Significant points interpretation - more concise
        if significant_points:
            # Get the most significant point
            most_sig = max(significant_points, key=lambda x: abs(x[2]))
            freq, time, diff = most_sig
            
            if freq < 500:
                band = "Low Freq"
                possible_causes = "structural vibration"
            elif freq < 2000:
                band = "Mid Freq"
                possible_causes = "alignment issues"
            else:
                band = "High Freq"
                possible_causes = "bearing/gear problems"
            
            direction = "Increase" if diff > 0 else "Decrease"
            insights.append(f"🚨 CRITICAL CHANGE: {direction} of {abs(diff):.1f} dB in {band} band. Potential {possible_causes}.")
        
        # Fallback insight
        if not insights:
            insights.append("🔵 Normal Operation: No significant spectral changes detected.")
            
        return "\n".join(insights)
    
    def generate_anomaly_explanation(self, freq_shift, freq_shift_pct, new_harmonics, 
                                    bandwidth_diff_pct, energy_change, low_energy_diff, high_energy_diff):
        """Generate a concise, human-readable explanation of detected anomalies"""
        explanations = []
        
        if freq_shift == "YES":
            explanations.append(f"📈 Frequency Signature Change: {freq_shift_pct:.1f}% shift suggests potential mechanical alterations.")
            
        if new_harmonics == "YES":
            explanations.append(f"🎵 New Harmonic Components: {bandwidth_diff_pct:.1f}% variation indicates developing mechanical stress.")
            
        if energy_change == "YES":
            if low_energy_diff > 5:
                explanations.append(f"📉 Low Frequency Surge: +{low_energy_diff:.1f} dB suggests possible structural looseness.")
            elif low_energy_diff < -5:
                explanations.append(f"📉 Low Frequency Drop: {low_energy_diff:.1f} dB indicates changing load conditions.")
                
            if high_energy_diff > 5:
                explanations.append(f"📊 High Frequency Increase: +{high_energy_diff:.1f} dB signals potential bearing wear.")
            elif high_energy_diff < -5:
                explanations.append(f"📉 High Frequency Decrease {high_energy_diff:.1f} dB suggests operational changes.")
        
        # Summarize anomalies
        if explanations:
            return "🚨 ANOMALY ALERT: " + " ".join(explanations)
        else:
            return "✅ No Significant Anomalies Detected"
    
    def rotate_files(self):
        """Rotate to the next file in the sequence and update analysis"""
        # Move to next raw file
        self.current_raw_index = (self.current_raw_index + 1) % len(self.raw_files)
        self.current_raw = self.raw_files[self.current_raw_index]
        
        # Re-analyze with new files
        self.analyze_audio()
        
        # Schedule next rotation if auto-rotation is still on
        if self.auto_rotation:
            self.master.after(self.rotation_delay, self.rotate_files)
    
    def toggle_auto_rotation(self):
        """Toggle the auto-rotation feature"""
        self.auto_rotation = not self.auto_rotation
        if self.auto_rotation:
            self.auto_rotation_label.config(text="Auto-rotation: ON")
            self.master.after(self.rotation_delay, self.rotate_files)
        else:
            self.auto_rotation_label.config(text="Auto-rotation: OFF")

# Main application launcher
if __name__ == "__main__":
    root = tk.Tk()
    app = MachineMonitoringGUI(root)
    root.mainloop()


