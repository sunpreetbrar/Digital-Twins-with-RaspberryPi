import os
import time
import numpy as np
from scipy import signal, stats
from scipy.fft import rfft, rfftfreq
from scipy.signal import butter, filtfilt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from threading import Thread, Lock, Event
from queue import Queue, Empty
import scipy.io
import glob
from datetime import datetime
from collections import deque

class RealTimeMonitor(FileSystemEventHandler):
    def __init__(self):
        print("Initializing RealTimeMonitor...")
        self.fs = 97656  # Sampling frequency
        self.running = True
        self.lock = Lock()
        self.data_queue = Queue(maxsize=10)
        
        # Data storage configuration
        self.max_points = 100
        self.time_points = deque(maxlen=self.max_points)
        self.vibration_data = deque(maxlen=self.max_points)
        
        # Features storage
        self.features = {
            'RMS': deque(maxlen=self.max_points),
            'Crest': deque(maxlen=self.max_points),
            'Kurtosis': deque(maxlen=self.max_points),
            'PCA_Health': deque(maxlen=self.max_points)
        }
        
        # FFT configuration
        self.fft_data = None
        self.fft_freqs = None
        self.start_time = None
        
        # Initialize plots
        self.setup_plots()
        
        # Start processing thread
        self.process_thread = Thread(target=self.process_data, daemon=True)
        self.process_thread.start()
        
        print("Monitor initialized and ready")

    def setup_plots(self):
        """Initialize plots with proper configuration"""
        self.fig = plt.figure(figsize=(12, 8))
        
        # Create subplots
        self.ax1 = plt.subplot(311)  # FFT
        self.ax2 = plt.subplot(312)  # PCA Health
        self.ax3 = plt.subplot(313)  # Other metrics
        
        # Configure FFT plot
        self.fft_line, = self.ax1.plot([], [], 'b-', linewidth=2)
        self.ax1.set_title('FFT Analysis')
        self.ax1.set_xlabel('Frequency (Hz)')
        self.ax1.set_ylabel('Amplitude')
        self.ax1.grid(True)
        
        # Configure PCA Health plot
        self.pca_line, = self.ax2.plot([], [], 'r-', linewidth=2, label='PCA Health')
        self.ax2.set_title('PCA Health Index')
        self.ax2.set_xlabel('Time (s)')
        self.ax2.set_ylabel('Health Index')
        self.ax2.grid(True)
        self.ax2.legend()
        
        # Configure metrics plot
        self.metric_lines = {}
        colors = ['g-', 'm-', 'c-']
        for metric, color in zip(['RMS', 'Crest', 'Kurtosis'], colors):
            line, = self.ax3.plot([], [], color, linewidth=2, label=metric)
            self.metric_lines[metric] = line
        self.ax3.set_title('Health Metrics')
        self.ax3.set_xlabel('Time (s)')
        self.ax3.set_ylabel('Value')
        self.ax3.grid(True)
        self.ax3.legend()
        
        plt.tight_layout()
        self.fig.canvas.draw()

    def update_plots(self):
        """Update all plots with current data"""
        try:
            # Update FFT plot if data available
            if self.fft_data is not None and self.fft_freqs is not None:
                self.fft_line.set_data(self.fft_freqs[:1000], self.fft_data[:1000])
                self.ax1.relim()
                self.ax1.autoscale_view()
            
            # Update time-based plots if data available
            if len(self.time_points) > 0:
                times = list(self.time_points)
                
                # Update PCA Health
                if len(self.features['PCA_Health']) > 0:
                    pca_data = list(self.features['PCA_Health'])
                    self.pca_line.set_data(times, pca_data)
                    self.ax2.relim()
                    self.ax2.autoscale_view()
                
                # Update other metrics
                for metric, line in self.metric_lines.items():
                    if len(self.features[metric]) > 0:
                        metric_data = list(self.features[metric])
                        line.set_data(times, metric_data)
                
                self.ax3.relim()
                self.ax3.autoscale_view()
            
            # Redraw the figure
            self.fig.canvas.draw_idle()
            
        except Exception as e:
            print(f"Error updating plots: {str(e)}")

    def process_data(self):
        """Process incoming data and update plots"""
        while self.running:
            try:
                try:
                    data = self.data_queue.get(timeout=0.1)
                except Empty:
                    continue
                
                vibrations = data['vibrations']
                timestamp = data['timestamp']
                
                if len(vibrations) > 100:
                    # Initialize start time if needed
                    if self.start_time is None:
                        self.start_time = timestamp
                    
                    # Calculate time in seconds
                    current_time = (timestamp - self.start_time).total_seconds()
                    
                    # Process vibration data
                    vibrations = vibrations - np.mean(vibrations)
                    vibrations = self.bandpass_filter(vibrations)
                    
                    # Calculate FFT
                    self.fft_data = np.abs(rfft(vibrations))
                    self.fft_freqs = rfftfreq(len(vibrations), 1/self.fs)
                    if len(self.fft_data) > 0:
                        self.fft_data = self.fft_data / np.max(self.fft_data)
                    
                    # Extract features
                    features = self.extract_features(vibrations)
                    
                    # Store data
                    with self.lock:
                        self.time_points.append(current_time)
                        self.vibration_data.append(vibrations)
                        for metric, value in features.items():
                            self.features[metric].append(value)
                    
                    # Update plots
                    self.update_plots()
                    
                    # Add a small delay to prevent excessive CPU usage
                    time.sleep(0.1)
                
            except Exception as e:
                print(f"Error processing data: {str(e)}")
                time.sleep(0.1)

    def extract_features(self, signal):
        """Extract features from vibration signal"""
        try:
            # Calculate basic features
            rms = np.sqrt(np.mean(signal ** 2))
            peak = np.max(np.abs(signal))
            crest = peak / rms if rms > 0 else 0
            kurt = stats.kurtosis(signal)
            
            features = {
                'RMS': rms,
                'Crest': crest,
                'Kurtosis': kurt,
                'PCA_Health': 50  # Default value
            }
            
            # Calculate PCA Health if enough data
            if len(self.vibration_data) >= 5:
                try:
                    # Prepare data for PCA
                    X = np.array([v[-1000:] for v in list(self.vibration_data)[-5:]])
                    X_scaled = StandardScaler().fit_transform(X)
                    
                    # Perform PCA
                    pca = PCA(n_components=2)
                    components = pca.fit_transform(X_scaled)
                    
                    # Calculate health index
                    health_index = np.linalg.norm(components[-1])
                    features['PCA_Health'] = min(100, max(0, health_index * 50))
                    
                except Exception as e:
                    print(f"PCA calculation error: {str(e)}")
            
            return features
            
        except Exception as e:
            print(f"Feature extraction error: {str(e)}")
            return {'RMS': 0, 'Crest': 0, 'Kurtosis': 0, 'PCA_Health': 50}

    def bandpass_filter(self, data, lowcut=500, highcut=10000, order=4):
        """Apply bandpass filter to the signal"""
        nyquist = 0.5 * self.fs
        low = lowcut / nyquist
        high = highcut / nyquist
        b, a = butter(order, [low, high], btype='band')
        return filtfilt(b, a, data)

    def on_modified(self, event):
        """Handle file modifications"""
        if event.is_directory or not event.src_path.endswith('.mat'):
            return
            
        try:
            # Load MAT file
            mat_data = scipy.io.loadmat(event.src_path)
            vib_data = mat_data.get('vibrations', mat_data.get('vibration', None))
            
            if vib_data is not None:
                # Process vibration data
                vibrations = np.ascontiguousarray(vib_data.flatten(), dtype=np.float32)
                
                # Get timestamp from filename or current time
                try:
                    timestamp_str = ''.join(filter(str.isdigit, os.path.basename(event.src_path)))
                    timestamp = datetime.strptime(timestamp_str[:14], "%Y%m%d%H%M%S")
                except:
                    timestamp = datetime.now()
                
                # Queue data for processing
                if not self.data_queue.full():
                    self.data_queue.put({
                        'vibrations': vibrations,
                        'timestamp': timestamp
                    })
                    print(f"Queued data from {os.path.basename(event.src_path)}")
                
        except Exception as e:
            print(f"Error processing {event.src_path}: {str(e)}")

    def stop(self):
        """Clean shutdown"""
        self.running = False
        if self.process_thread.is_alive():
            self.process_thread.join()
        plt.close('all')

def main():
    print("Starting vibration monitoring system...")
    
    # Configure paths
    root_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(root_dir, 'reconstructed')
    os.makedirs(data_dir, exist_ok=True)
    
    # Initialize monitor
    monitor = RealTimeMonitor()
    observer = Observer()
    observer.schedule(monitor, path=data_dir, recursive=False)
    
    try:
        observer.start()
        print(f"Monitoring directory: {data_dir}")
        
        # Process existing files
        existing_files = sorted(glob.glob(os.path.join(data_dir, "*.mat")))[-10:]
        for filepath in existing_files:
            monitor.on_modified(type('Event', (), {'is_directory': False, 'src_path': filepath})())
        
        # Run the main event loop
        plt.show(block=True)
            
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        monitor.stop()
        observer.stop()
        observer.join()
        print("System stopped")

if __name__ == '__main__':
    main()