import os
import requests
from scipy.io import loadmat
import numpy as np
import time

SERVER_URL = "http://192.168.X.X:5000/file-sensor-data"
MAT_FILES_DIR = "/path/to/mat_files/"

def send_file_data():
    for mat_file in sorted(os.listdir(MAT_FILES_DIR)):
        if not mat_file.endswith('.mat'):
            continue
        
        file_id = os.path.splitext(mat_file)[0]  # Remove .mat extension
        data = loadmat(os.path.join(MAT_FILES_DIR, mat_file))
        
        tach = data['tachometer'].flatten()
        vibs = data['vibrations'].flatten()
        samples_per_tach = len(vibs) // len(tach)
        
        for i in range(len(tach)):
            payload = {
                "filename": file_id,
                "tachometer": float(tach[i]),
                "vibrations": vibs[i*samples_per_tach : (i+1)*samples_per_tach].astype(np.int16).tolist(),
                "batch_index": i,
                "total_batches": len(tach),
                "sample_rate": samples_per_tach  # For reconstruction
            }
            
            try:
                response = requests.post(SERVER_URL, json=payload, timeout=3)
                print(f"{file_id} | Batch {i+1}/{len(tach)} | Status: {response.status_code}")
            except Exception as e:
                print(f"{file_id} Error: {str(e)}")
                time.sleep(5)  # Wait before retry
                continue
            
            time.sleep(0.01)  # Minimal delay

if __name__ == '__main__':
    send_file_data()