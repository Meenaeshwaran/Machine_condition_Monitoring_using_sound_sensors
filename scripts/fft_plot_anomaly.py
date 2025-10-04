import os
import sys
import time
import numpy as np
import scipy.io.wavfile as wav
import scipy.signal as signal
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
import glob
from datetime import datetime
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QLabel, QFrame, QGridLayout, QSplitter)
from PyQt5.QtCore import QTimer, Qt, pyqtSignal, QThread
from PyQt5.QtGui import QFont, QColor, QPalette


class FFTAnalyzer:
    """Class to handle FFT analysis of audio files"""

    def __init__(self, baseline_dir):
        self.baseline_files = glob.glob(os.path.join(baseline_dir, "*.wav"))
        if not self.baseline_files:
            raise FileNotFoundError(
                f"No baseline WAV files found in {baseline_dir}")

        # Load baseline data
        self.baseline_data = {}
        for file in self.baseline_files:
            self._load_baseline(file)

    def _load_baseline(self, file_path):
        """Load baseline WAV file and compute its FFT"""
        try:
            sample_rate, data = wav.read(file_path)

            # Convert to mono if stereo
            if len(data.shape) > 1:
                data = np.mean(data, axis=1)

            # Normalize data to float between -1 and 1
            data = data.astype(np.float32)
            if np.max(np.abs(data)) > 0:
                data /= np.max(np.abs(data))

            # Calculate FFT
            freq, fft_data = self._calculate_fft(data, sample_rate)

            # Store the baseline
            baseline_name = os.path.basename(file_path)
            self.baseline_data[baseline_name] = {
                'sample_rate': sample_rate,
                'data': data,
                'freq': freq,
                'fft': fft_data,
                'dominant_freq': freq[np.argmax(fft_data)],
                'max_amplitude': np.max(fft_data)
            }

        except Exception as e:
            print(f"Error loading baseline file {file_path}: {e}")
            raise

    def _calculate_fft(self, data, sample_rate):
        # Use a more robust windowing and FFT normalization
        windowed_data = data * signal.windows.blackman(len(data))
        fft_data = np.abs(np.fft.rfft(windowed_data))

    # Normalize FFT data
        fft_data = fft_data / np.max(fft_data)

    # Use log scale with offset to prevent log(0)
        fft_data = 20 * np.log10(fft_data + 1e-6)

        freq = np.fft.rfftfreq(len(data), d=1/sample_rate)
        return freq, fft_data

    def analyze_file(self, file_path):
        """Analyze a WAV file and compare to baseline with improved robustness"""
        try:
            sample_rate, data = wav.read(file_path)
        
        # Convert to mono if stereo
            if len(data.shape) > 1:
                data = np.mean(data, axis=1)
        
        # Normalize data consistently - only time domain normalization
            data = data.astype(np.float32)
            if np.max(np.abs(data)) > 0:
                data /= np.max(np.abs(data))
        
        # Calculate FFT
            freq, fft_data = self._calculate_fft(data, sample_rate)
        
        # Find closest baseline to compare with
        # In a more sophisticated system, this would select the most appropriate baseline
            baseline_key = list(self.baseline_data.keys())[0]
            baseline = self.baseline_data[baseline_key]
        
        # Handle sample rate mismatch more carefully
            if sample_rate != baseline['sample_rate']:
                print(f"Warning: Sample rate mismatch. File: {sample_rate}Hz, Baseline: {baseline['sample_rate']}Hz")
            # Resample if needed using a higher quality resampler
                if len(data) > 0:
                    data = signal.resample_poly(
                        data, 
                        baseline['sample_rate'], 
                        sample_rate
                    )
                    freq, fft_data = self._calculate_fft(data, baseline['sample_rate'])
        
        # Find dominant frequency more robustly - use smoothing to avoid noise spikes
        # Apply a simple smoothing to reduce impact of noise
            smoothed_fft = signal.savgol_filter(fft_data, 5, 2) if len(fft_data) > 5 else fft_data
            dominant_freq = freq[np.argmax(smoothed_fft)]
        
        # Get metrics with improved calculation method
            metrics = self._calculate_metrics(freq, fft_data, baseline)
        
            return {
                'file_name': os.path.basename(file_path),
                'sample_rate': sample_rate,
                'data': data,
                'freq': freq,
                'fft': fft_data,
                'dominant_freq': dominant_freq,
                'baseline_name': baseline_key,
                'metrics': metrics
            }
        
        except Exception as e:
            print(f"Error analyzing file {file_path}: {e}")
            return None

    def _calculate_metrics(self, freq, fft_data, baseline):
        """Calculate metrics comparing current FFT to baseline with improved tolerance"""
        # Match frequency bins in case they're different lengths
        min_len = min(len(freq), len(baseline['freq']))
    
        # Interpolate FFT data to match baseline frequencies if needed
        if not np.array_equal(freq[:min_len], baseline['freq'][:min_len]):
            from scipy.interpolate import interp1d
        
            # Use a more robust interpolation approach with 'extrapolate' instead of zero filling
            f = interp1d(freq, fft_data, bounds_error=False, fill_value='extrapolate')
            fft_data_matched = f(baseline['freq'][:min_len])
            freq_matched = baseline['freq'][:min_len]
        else:
            fft_data_matched = fft_data[:min_len]
            freq_matched = freq[:min_len]
    
        baseline_fft_matched = baseline['fft'][:min_len]
    
     # Apply smoothing to reduce noise impact
        window_size = 5
        if len(fft_data_matched) > window_size:
            fft_data_smoothed = signal.savgol_filter(fft_data_matched, window_size, 2)
            baseline_fft_smoothed = signal.savgol_filter(baseline_fft_matched, window_size, 2)
        else:
            fft_data_smoothed = fft_data_matched
            baseline_fft_smoothed = baseline_fft_matched
    
    # Calculate frequency shift from dominant peaks with more tolerance
    # Focus on the top 3 peaks for more robust identification
        current_peaks, _ = signal.find_peaks(fft_data_smoothed, height=np.max(fft_data_smoothed)-10)
        baseline_peaks, _ = signal.find_peaks(baseline_fft_smoothed, height=np.max(baseline_fft_smoothed)-10)
    
    # Ensure we have at least one peak
        if len(current_peaks) == 0:
            current_peaks = [np.argmax(fft_data_smoothed)]
        if len(baseline_peaks) == 0:
            baseline_peaks = [np.argmax(baseline_fft_smoothed)]
    
    # Calculate frequency shift based on primary peaks
        current_dominant_idx = current_peaks[0]
        baseline_dominant_idx = baseline_peaks[0]
        freq_shift = freq_matched[current_dominant_idx] - freq_matched[baseline_dominant_idx]
    
    # Calculate weighted mean difference across spectrum
    # Use a weighted approach to focus more on significant parts of the spectrum
        weights = np.exp(baseline_fft_matched / 20)  # Higher weight to louder parts
        weights = weights / np.sum(weights)  # Normalize weights
    
    # Calculate weighted difference
        diff = np.abs(fft_data_matched - baseline_fft_matched)
        mean_diff = np.sum(diff * weights)
    
    # Calculate SNR more robustly
    # Use the 90th percentile as signal and 10th percentile as noise floor
        p90 = np.percentile(fft_data_matched, 90)
        p10 = np.percentile(fft_data_matched, 10)
        signal_power = p90
        noise_power = p10
        snr = signal_power - noise_power
    
    # Calculate maximum amplitude difference with reduced sensitivity to spikes
    # Take the 95th percentile instead of the absolute maximum
        current_max = np.percentile(fft_data_matched, 95)
        baseline_max = np.percentile(baseline_fft_matched, 95)
        max_amp_diff = current_max - baseline_max
    
    # Create frequency bands and analyze differences in each band with tolerance
        bands = [
            (0, 500),       # Low frequency
            (500, 2000),    # Mid-low frequency
            (2000, 5000),   # Mid-high frequency
            (5000, 8000)    # High frequency
        ]   
    
        band_diffs = {}
        for i, (low, high) in enumerate(bands):
        # Get indices for this frequency band
            indices = np.where((freq_matched >= low) & (freq_matched <= high))[0]
            if len(indices) > 0:
            # Calculate mean difference in this band with a tolerance factor
            # Add a tolerance of 3dB to account for normal variation
                band_diff = max(0, np.mean(np.abs(fft_data_matched[indices] - baseline_fft_matched[indices])) - 3)
                band_diffs[f"band_{i+1}"] = {
                    'range': (low, high),
                    'diff': band_diff
                }
    
    # Prepare metrics object
        metrics = {
            'freq_shift': freq_shift,
            'mean_diff': mean_diff,
            'snr': snr,
            'max_amplitude_diff': max_amp_diff,
            'band_differences': band_diffs
        }
    
        return metrics

class AnalysisThread(QThread):
    """Thread for running analysis in background"""
    analysis_complete = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)

    def __init__(self, analyzer, data_dir):
        super().__init__()
        self.analyzer = analyzer
        self.data_dir = data_dir
        self.running = True
        self.processed_files = set()

    def run(self):
        """Main thread loop"""
        while self.running:
            try:
                # Get all wav files
                wav_files = sorted(
                    glob.glob(os.path.join(self.data_dir, "*.wav")))

                if not wav_files:
                    self.error_occurred.emit(
                        "No WAV files found in data directory")
                    time.sleep(5)  # Wait before checking again
                    continue

                # Process any files we haven't processed yet
                for file_path in wav_files:
                    if file_path not in self.processed_files:
                        result = self.analyzer.analyze_file(file_path)
                        if result:
                            self.analysis_complete.emit(result)
                            self.processed_files.add(file_path)
                        # Wait between processing files
                        time.sleep(5)

                # If we've processed all files, reset and start over
                if len(self.processed_files) >= len(wav_files):
                    self.processed_files = set()

            except Exception as e:
                self.error_occurred.emit(f"Analysis error: {str(e)}")
                time.sleep(5)  # Wait before trying again

    def stop(self):
        """Stop the thread"""
        self.running = False
        self.wait()


class FFTCanvas(FigureCanvasQTAgg):
    """Canvas for FFT visualization"""

    def __init__(self, width=10, height=6, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.fig.tight_layout()

    def plot_fft(self, result, baseline_data):
        """Plot FFT of current audio and baseline"""
        self.axes.clear()

        if result and 'freq' in result and 'fft' in result:
            # Plot baseline FFT
            baseline_key = result['baseline_name']
            baseline = baseline_data[baseline_key]

            # Make sure we're comparing the same frequency range
            max_freq = min(max(result['freq']), max(baseline['freq']))

            # Plot up to 8000 Hz (or less if data doesn't go that far)
            max_plot_freq = min(8000, max_freq)

            # Get indices for baseline
            baseline_indices = np.where(baseline['freq'] <= max_plot_freq)[0]
            if len(baseline_indices) > 0:
                self.axes.plot(
                    baseline['freq'][baseline_indices],
                    baseline['fft'][baseline_indices],
                    'b-', alpha=0.5, linewidth=1, label='Baseline'
                )

            # Get indices for current data
            current_indices = np.where(result['freq'] <= max_plot_freq)[0]
            if len(current_indices) > 0:
                self.axes.plot(
                    result['freq'][current_indices],
                    result['fft'][current_indices],
                    'r-', alpha=0.7, linewidth=1.5, label='Current'
                )

                # Highlight areas with significant differences
                if len(baseline_indices) > 0 and len(current_indices) > 0:
                    # Interpolate if needed
                    if not np.array_equal(baseline['freq'][baseline_indices], result['freq'][current_indices]):
                        # Use the minimum length
                        min_len = min(len(baseline_indices),
                                      len(current_indices))
                        x = np.linspace(0, max_plot_freq, min_len)

                        from scipy.interpolate import interp1d
                        f_baseline = interp1d(
                            baseline['freq'][baseline_indices],
                            baseline['fft'][baseline_indices],
                            bounds_error=False, fill_value=0
                        )
                        f_current = interp1d(
                            result['freq'][current_indices],
                            result['fft'][current_indices],
                            bounds_error=False, fill_value=0
                        )

                        baseline_values = f_baseline(x)
                        current_values = f_current(x)

                        # Find areas with significant differences (more than 6dB)
                        diff = np.abs(current_values - baseline_values)
                        significant_diff = diff > 6

                        if np.any(significant_diff):
                            self.axes.fill_between(
                                x, baseline_values, current_values,
                                where=significant_diff,
                                color='yellow', alpha=0.3,
                                label='Significant Difference'
                            )

            # Set labels and title
            self.axes.set_xlabel('Frequency (Hz)')
            self.axes.set_ylabel('Magnitude (dB)')
            self.axes.set_title(
                f'FFT Analysis - {os.path.basename(result["file_name"])}')
            self.axes.grid(True, linestyle='--', alpha=0.7)
            self.axes.legend(loc='upper right')

            # Scientific notation for y-axis
            self.axes.ticklabel_format(
                axis='y', style='sci', scilimits=(-2, 2))

        self.fig.tight_layout()
        self.draw()


class StatusPanel(QFrame):
    """Panel to display status information"""

    def __init__(self):
        super().__init__()
        self.setFrameShape(QFrame.StyledPanel)

        # Create layout
        layout = QVBoxLayout()
        self.setLayout(layout)

        # Title
        title = QLabel("System Status")
        title.setFont(QFont("Arial", 20, QFont.Bold))
        layout.addWidget(title)

        # Status grid
        grid = QGridLayout()

        # Add status items
        self.status_labels = {}
        status_items = [
            ("current_file", "Current File:"),
            ("timestamp", "Timestamp:"),
            ("condition", "Machine Condition:")
        ]

        for i, (key, label_text) in enumerate(status_items):
            label = QLabel(label_text)
            label.setFont(QFont("Arial", 16, QFont.Bold))
            value = QLabel("-")
            value.setFont(QFont("Arial", 16))

            grid.addWidget(label, i, 0)
            grid.addWidget(value, i, 1)

            self.status_labels[key] = value

        layout.addLayout(grid)
        layout.addStretch(1)

    def update_status(self, result):
        """Update status panel with new results"""
        if result:
            # Update file name
            self.status_labels["current_file"].setText(result["file_name"])

            # Update timestamp
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.status_labels["timestamp"].setText(current_time)

            # Determine machine condition based on metrics
            metrics = result["metrics"]
            condition = "Normal"
            condition_color = "green"

            # Check for anomalies
            if abs(metrics["freq_shift"]) > 50 or metrics["mean_diff"] > 10:
                condition = "Warning"
                condition_color = "orange"

            if abs(metrics["freq_shift"]) > 100 or metrics["mean_diff"] > 20:
                condition = "Alert"
                condition_color = "red"

            # Update condition
            self.status_labels["condition"].setText(condition)
            self.status_labels["condition"].setStyleSheet(
                f"color: {condition_color}; font-weight: bold")


class MetricsPanel(QFrame):
    """Panel to display metrics information"""

    def __init__(self):
        super().__init__()
        self.setFrameShape(QFrame.StyledPanel)

        # Create layout
        layout = QVBoxLayout()
        self.setLayout(layout)

        # Title
        title = QLabel("Metrics")
        title.setFont(QFont("Arial", 20, QFont.Bold))
        layout.addWidget(title)

        # Metrics grid
        grid = QGridLayout()

        # Add metrics items
        self.metric_labels = {}
        metric_items = [
            ("freq_shift", "Frequency Shift (Hz):"),
            ("mean_diff", "Mean Difference (dB):"),
            ("max_amplitude_diff", "Max Amplitude Diff (dB):"),
            ("snr", "Signal-to-Noise:"),
            ("band_1", "Low Freq Diff (0-500Hz):"),
            ("band_2", "Mid-Low Diff (500-2kHz):"),
            ("band_3", "Mid-High Diff (2-5kHz):"),
            ("band_4", "High Freq Diff (5-8kHz):")
        ]

        for i, (key, label_text) in enumerate(metric_items):
            label = QLabel(label_text)
            label.setFont(QFont("Arial", 16))
            value = QLabel("-")
            value.setFont(QFont("Arial", 16, QFont.Bold))

            grid.addWidget(label, i, 0)
            grid.addWidget(value, i, 1)

            self.metric_labels[key] = value

        layout.addLayout(grid)
        layout.addStretch(1)

    def update_metrics(self, result):
        """Update metrics panel with new results"""
        if result and "metrics" in result:
            metrics = result["metrics"]

            # Update basic metrics
            self.metric_labels["freq_shift"].setText(
                f"{metrics['freq_shift']:.2f}")
            self.metric_labels["mean_diff"].setText(
                f"{metrics['mean_diff']:.2f}")
            self.metric_labels["max_amplitude_diff"].setText(
                f"{metrics['max_amplitude_diff']:.2f}")
            self.metric_labels["snr"].setText(f"{metrics['snr']:.2f}")

            # Update band differences
            for i in range(1, 5):
                band_key = f"band_{i}"
                if band_key in metrics["band_differences"]:
                    value = metrics["band_differences"][band_key]["diff"]
                    self.metric_labels[f"band_{i}"].setText(f"{value:.2f}")
                else:
                    self.metric_labels[f"band_{i}"].setText("-")

            # Color code values
            self._color_code_value("freq_shift", abs(
                float(metrics["freq_shift"])), 30, 100)
            self._color_code_value(
                "mean_diff", float(metrics["mean_diff"]), 5, 15)
            self._color_code_value("max_amplitude_diff", abs(
                float(metrics["max_amplitude_diff"])), 5, 15)

            # Color code band differences
            for i in range(1, 5):
                band_key = f"band_{i}"
                if band_key in metrics["band_differences"]:
                    value = metrics["band_differences"][band_key]["diff"]
                    self._color_code_value(band_key, value, 3, 10)

    def _color_code_value(self, key, value, warning_threshold, alert_threshold):
        """Color code a value based on thresholds with more conservative approach"""
        label = self.metric_labels[key]
        
        # More conservative thresholds - multiply original thresholds by ~2
        warning_threshold = warning_threshold * 2
        alert_threshold = alert_threshold * 2
        
        if value < warning_threshold:
            label.setStyleSheet("color: green")
        elif value < alert_threshold:
            label.setStyleSheet("color: orange")
        else:
            label.setStyleSheet("color: red")


class InsightsPanel(QFrame):
    """Panel to display insights from the analysis"""

    def __init__(self):
        super().__init__()
        self.setFrameShape(QFrame.StyledPanel)

        # Create layout
        layout = QVBoxLayout()
        self.setLayout(layout)

        # Title
        title = QLabel("Insights & Diagnostics")
        title.setFont(QFont("Arial", 20, QFont.Bold))
        layout.addWidget(title)

        # Insights text area
        self.insights_text = QLabel("Waiting for analysis results...")
        self.insights_text.setWordWrap(True)
        self.insights_text.setFont(QFont("Arial", 16))
        self.insights_text.setAlignment(Qt.AlignTop | Qt.AlignLeft)

        layout.addWidget(self.insights_text)

        # Anomaly indicators
        anomaly_layout = QGridLayout()

        self.anomaly_labels = {}
        anomaly_items = [
            ("frequency_shift", "Unexpected Frequency Shift:"),
            ("amplitude_change", "Significant Amplitude Change:"),
            ("new_frequencies", "New Frequency Components:"),
            ("snr_degradation", "SNR Degradation:")
        ]

        for i, (key, label_text) in enumerate(anomaly_items):
            label = QLabel(label_text)
            label.setFont(QFont("Arial", 16))
            value = QLabel("No")
            value.setFont(QFont("Arial", 16, QFont.Bold))
            value.setStyleSheet("color: green")

            anomaly_layout.addWidget(label, i, 0)
            anomaly_layout.addWidget(value, i, 1)

            self.anomaly_labels[key] = value

        layout.addLayout(anomaly_layout)
        layout.addStretch(1)

    def update_insights(self, result):
        """Update insights based on analysis results with more conservative thresholds"""
        if result and "metrics" in result:
            metrics = result["metrics"]
        
        # Reset anomaly indicators
            for key, label in self.anomaly_labels.items():
                label.setText("No")
                label.setStyleSheet("color: green")
        
        # Build insights text
            insights = []
            anomaly_detected = False
        
        # Check for frequency shift - use more conservative thresholds
            freq_shift = metrics["freq_shift"]
            if abs(freq_shift) > 200:  # Much higher threshold than original
                insights.append(f"Major frequency shift detected ({freq_shift:.2f} Hz). This may indicate a serious mechanical issue such as misalignment or loose components.")
                self.anomaly_labels["frequency_shift"].setText("Yes - Major")
                self.anomaly_labels["frequency_shift"].setStyleSheet("color: red")
                anomaly_detected = True
            elif abs(freq_shift) > 100:  # Higher threshold than original
                insights.append(f"Moderate frequency shift detected ({freq_shift:.2f} Hz). This might indicate developing issues in rotational components.")
                self.anomaly_labels["frequency_shift"].setText("Yes - Moderate")
                self.anomaly_labels["frequency_shift"].setStyleSheet("color: orange")
                anomaly_detected = True
        
        # Check for amplitude changes - more conservative
            max_amp_diff = metrics["max_amplitude_diff"]
            if abs(max_amp_diff) > 25:  # Much higher threshold
                insights.append(f"Significant amplitude change ({max_amp_diff:.2f} dB). This often indicates changes in energy distribution that may relate to wear or damage.")
                self.anomaly_labels["amplitude_change"].setText("Yes - Major")
                self.anomaly_labels["amplitude_change"].setStyleSheet("color: red")
                anomaly_detected = True
            elif abs(max_amp_diff) > 15:  # Higher threshold
                insights.append(f"Moderate amplitude change ({max_amp_diff:.2f} dB). Monitor this trend as it could develop into a more serious issue.")
                self.anomaly_labels["amplitude_change"].setText("Yes - Moderate")
                self.anomaly_labels["amplitude_change"].setStyleSheet("color: orange")
                anomaly_detected = True
        
        # Check band differences for new frequencies - more conservative
            new_freqs = False
            problematic_band = None
            max_band_diff = 0
        
            for band_key, band_data in metrics["band_differences"].items():
                if band_data["diff"] > max_band_diff:
                    max_band_diff = band_data["diff"]
                    problematic_band = band_key
            
            # Higher threshold (was 10)
                if band_data["diff"] > 20:
                    new_freqs = True
        
            if new_freqs:
                band_num = int(problematic_band.split("_")[1])
                band_ranges = [
                    "low frequency (0-500Hz)",
                    "mid-low frequency (500-2kHz)",
                    "mid-high frequency (2-5kHz)",
                    "high frequency (5-8kHz)"
                ]
                band_str = band_ranges[band_num-1]
            
                insights.append(f"New frequency components detected in the {band_str} range. This could indicate developing faults such as bearing issues, gear damage, or resonance problems.")
                self.anomaly_labels["new_frequencies"].setText("Yes")
                self.anomaly_labels["new_frequencies"].setStyleSheet("color: red")
                anomaly_detected = True
        
        # Check SNR with more realistic expectation
            snr = metrics["snr"]
            baseline_snr = 20  # Placeholder - in real system would compare to baseline SNR
            if snr < baseline_snr - 20:  # More conservative (was 10)
                insights.append(f"Signal-to-noise ratio has degraded significantly. This often indicates increased mechanical noise from wear, loose components, or environmental changes.")
                self.anomaly_labels["snr_degradation"].setText("Yes")
                self.anomaly_labels["snr_degradation"].setStyleSheet("color: red")
                anomaly_detected = True
        
        # If no insights, add a normal operation message
            if not anomaly_detected:
                insights.append("Machine appears to be operating normally. No significant anomalies detected in the frequency spectrum compared to baseline.")
        
        # Update text
            self.insights_text.setText("\n\n".join(insights))


class MainWindow(QMainWindow):
    """Main application window"""

    def __init__(self, data_dir, baseline_dir):
        super().__init__()

        # Set window title and size
        self.setWindowTitle("Machine Condition Monitoring")
        self.setMinimumSize(1200, 800)
        # Set to full screen
        self.showMaximized()

        # Create main widget and layout
        main_widget = QWidget()
        main_layout = QVBoxLayout()
        main_widget.setLayout(main_layout)
        self.setCentralWidget(main_widget)

        # Create FFT analyzer
        try:
            self.analyzer = FFTAnalyzer(baseline_dir)
        except FileNotFoundError as e:
            # Show error message and exit if baseline files not found
            from PyQt5.QtWidgets import QMessageBox
            QMessageBox.critical(self, "Error", str(e))
            sys.exit(1)

        # Create FFT canvas
        self.fft_canvas = FFTCanvas(width=10, height=4)
        main_layout.addWidget(self.fft_canvas)

        # Create bottom panels container
        panels_widget = QWidget()
        panels_layout = QHBoxLayout()
        panels_widget.setLayout(panels_layout)

        # Create status panel
        self.status_panel = StatusPanel()

        # Create metrics panel
        self.metrics_panel = MetricsPanel()

        # Create insights panel
        self.insights_panel = InsightsPanel()

        # Add panels to layout with splitter for resizing
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.status_panel)
        splitter.addWidget(self.metrics_panel)
        splitter.addWidget(self.insights_panel)
        splitter.setSizes([200, 300, 500])  # Set initial sizes
        panels_layout.addWidget(splitter)

        main_layout.addWidget(panels_widget)

        # Create and start analysis thread
        self.analysis_thread = AnalysisThread(self.analyzer, data_dir)
        self.analysis_thread.analysis_complete.connect(self.update_ui)
        self.analysis_thread.error_occurred.connect(self.show_error)
        self.analysis_thread.start()

        # Set dark mode style
        self.set_dark_style()

    def update_ui(self, result):
        """Update UI with new analysis results"""
        if result:
            # Update FFT plot
            self.fft_canvas.plot_fft(result, self.analyzer.baseline_data)

            # Update panels
            self.status_panel.update_status(result)
            self.metrics_panel.update_metrics(result)
            self.insights_panel.update_insights(result)

    def show_error(self, error_message):
        """Show error message in status bar"""
        self.statusBar().showMessage(f"Error: {error_message}", 5000)

    def set_dark_style(self):
        """Set dark mode style for the application"""
        dark_palette = QPalette()

        # Set color groups
        dark_palette.setColor(QPalette.Window, QColor(53, 53, 53))
        dark_palette.setColor(QPalette.WindowText, Qt.white)
        dark_palette.setColor(QPalette.Base, QColor(25, 25, 25))
        dark_palette.setColor(QPalette.AlternateBase, QColor(53, 53, 53))
        dark_palette.setColor(QPalette.ToolTipBase, Qt.white)
        dark_palette.setColor(QPalette.ToolTipText, Qt.white)
        dark_palette.setColor(QPalette.Text, Qt.white)
        dark_palette.setColor(QPalette.Button, QColor(53, 53, 53))
        dark_palette.setColor(QPalette.ButtonText, Qt.white)
        dark_palette.setColor(QPalette.BrightText, Qt.red)
        dark_palette.setColor(QPalette.Link, QColor(42, 130, 218))
        dark_palette.setColor(QPalette.Highlight, QColor(42, 130, 218))
        dark_palette.setColor(QPalette.HighlightedText, Qt.black)

        # Apply the palette
        self.setPalette(dark_palette)

        # Set stylesheet for additional styling
        self.setStyleSheet("""
            QFrame {
                border: 1px solid #3A3A3A;
                border-radius: 4px;
                background-color: #2D2D2D;
            }
            QLabel {
                color: #FFFFFF;
            }
            QSplitter::handle {
                background-color: #3A3A3A;
            }
            QSplitter::handle:horizontal {
                width: 5px;
            }
        """)

    def closeEvent(self, event):
        """Handle window close event"""
        # Stop the analysis thread
        if hasattr(self, 'analysis_thread'):
            self.analysis_thread.terminate()
            self.analysis_thread.wait(1000)
        # Immediately exit the entire Python process
        sys.exit(0)


def main():
    """Main function to run the application"""
    # Get command line arguments or use defaults
    import argparse
    parser = argparse.ArgumentParser(
        description='Machine Condition Monitoring')
    parser.add_argument('--data-dir', default='../data/raw_anomaly',
                        help='Directory containing WAV files to analyze')
    parser.add_argument('--baseline-dir', default='../data/base',
                        help='Directory containing baseline WAV files')
    args = parser.parse_args()

    # Check if directories exist
    if not os.path.isdir(args.data_dir):
        print(
            f"Error: Data directory '{args.data_dir}' not found. Creating it.")
        try:
            os.makedirs(args.data_dir)
        except Exception as e:
            print(f"Failed to create data directory: {e}")
            return 1

    if not os.path.isdir(args.baseline_dir):
        print(
            f"Error: Baseline directory '{args.baseline_dir}' not found. Creating it.")
        try:
            os.makedirs(args.baseline_dir)
        except Exception as e:
            print(f"Failed to create baseline directory: {e}")
            return 1

    # Create and run application
    app = QApplication(sys.argv)
    window = MainWindow(args.data_dir, args.baseline_dir)
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
