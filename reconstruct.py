import os
import json
import time
import numpy as np
from scipy.io import savemat
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

class JsonlHandler(FileSystemEventHandler):
    def __init__(self):
        self.processed_files = set()
        self.output_dir = 'reconstructed'
        os.makedirs(self.output_dir, exist_ok=True)

    def on_created(self, event):
        if event.is_directory:
            return
        if event.src_path.endswith('.jsonl'):
            self.process_file(event.src_path)

    def process_file(self, file_path):
        if file_path in self.processed_files:
            return

        print(f"\nNew file detected: {file_path}")
        time.sleep(0.5)  # Small delay to ensure file is fully written

        try:
            with open(file_path) as f:
                batches = [json.loads(line) for line in f]

            # Generate output filename based on timestamp
            timestamp = os.path.basename(file_path).split('.')[0]
            output_path = os.path.join(self.output_dir, f'{timestamp}.mat')

            # Reconstruct data
            tachometer = np.array([batch['tachometer'] for batch in batches])
            vibrations = np.concatenate([batch['vibrations'] for batch in batches])

            # Save MAT file
            savemat(output_path, {
                'tachometer': tachometer,
                'vibrations': vibrations,
                'source_file': os.path.basename(file_path)
            })

            print(f"Reconstructed {file_path} -> {output_path}")
            self.processed_files.add(file_path)

        except Exception as e:
            print(f"Error processing {file_path}: {str(e)}")

def realtime_reconstructor():
    event_handler = JsonlHandler()
    observer = Observer()
    observer.schedule(event_handler, path='received_data', recursive=False)
    observer.start()

    print("Starting real-time reconstruction monitor...")
    print(f"Watching directory: {os.path.abspath('received_data')}")
    print("Press Ctrl+C to stop")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()

if __name__ == '__main__':
    # First process any existing files
    initial_handler = JsonlHandler()
    jsonl_files = sorted([f for f in os.listdir('received_data') if f.endswith('.jsonl')])
    for file in jsonl_files:
        initial_handler.process_file(os.path.join('received_data', file))

    # Start watching for new files
    realtime_reconstructor()