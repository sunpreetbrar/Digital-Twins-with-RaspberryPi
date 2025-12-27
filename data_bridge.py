import os
import json
import numpy as np
from scipy.io import savemat
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
import time
import glob

class JsonlHandler(FileSystemEventHandler):
    def __init__(self):
        self.processed_files = {}
        
    def on_modified(self, event):
        if event.src_path.endswith('.jsonl'):
            self.process_jsonl_file(event.src_path)

    def process_jsonl_file(self, filepath):
        try:
            filename = os.path.basename(filepath)
            if filename not in self.processed_files:
                self.processed_files[filename] = set()
                
            # Read all lines from the JSONL file
            with open(filepath, 'r') as f:
                lines = f.readlines()
                if not lines:
                    return
                
            # Process each line that hasn't been processed yet
            all_vibrations = []
            all_tachometer = []
            
            for line in lines:
                data = json.loads(line)
                batch_id = f"{data['batch_index']}"
                
                # Skip if we've already processed this batch
                if batch_id in self.processed_files[filename]:
                    continue
                    
                # Mark as processed
                self.processed_files[filename].add(batch_id)
                
                # Extract and validate vibration data
                vibration_data = data.get('vibration', [])
                if vibration_data:
                    vibrations = np.array(vibration_data)
                    all_vibrations.extend(vibrations)
                
                # Extract and validate tachometer data
                tachometer_data = data.get('tach', [])
                if tachometer_data:
                    tachometer = np.array(tachometer_data)
                    all_tachometer.extend(tachometer)
            
            if all_vibrations:  # Only save if we have new data
                # Create MAT file in reconstructed directory
                mat_filename = os.path.splitext(filename)[0] + '.mat'
                mat_path = os.path.join('reconstructed', mat_filename)
                
                # Ensure reconstructed directory exists
                os.makedirs('reconstructed', exist_ok=True)
                
                # Convert to numpy arrays
                vibration_array = np.array(all_vibrations)
                tachometer_array = np.array(all_tachometer) if all_tachometer else np.zeros_like(vibration_array)
                
                # Save as MAT file
                savemat(mat_path, {
                    'vibration': vibration_array,
                    'tachometer': tachometer_array
                })
                print(f"Reconstructed {filepath} to {mat_path}")
                print(f"Data shape - Vibration: {vibration_array.shape}, Tachometer: {tachometer_array.shape}")
                
        except Exception as e:
            print(f"Error processing {filepath}: {str(e)}")
            import traceback
            traceback.print_exc()

    def process_existing_files(self, directory):
        """Process all existing JSONL files in the directory"""
        print(f"\nProcessing existing files in {directory}...")
        for filepath in glob.glob(os.path.join(directory, "*.jsonl")):
            print(f"Processing existing file: {filepath}")
            self.process_jsonl_file(filepath)
        print("Finished processing existing files\n")

def start_file_watcher():
    # Ensure directories exist
    os.makedirs('received_data', exist_ok=True)
    os.makedirs('reconstructed', exist_ok=True)
    
    # Create handler and process existing files
    handler = JsonlHandler()
    handler.process_existing_files('received_data')
    
    # Start watching for new changes
    observer = Observer()
    observer.schedule(handler, "received_data", recursive=False)
    observer.start()
    print(f"Watching directory: {os.path.abspath('received_data')}")
    print("Ready to reconstruct .jsonl files into .mat files")
    return observer

if __name__ == '__main__':
    watcher = start_file_watcher()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        watcher.stop()
    watcher.join() 