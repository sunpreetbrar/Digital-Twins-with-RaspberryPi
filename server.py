from flask import Flask, request, jsonify
import os
import json
import scipy.io
import numpy as np

app = Flask(__name__)

@app.route('/file-sensor-data', methods=['POST'])
def receive_file_data():
    data = request.json
    filename = data['filename']  # Original MAT filename without extension
    
    # Create reconstructed directory
    os.makedirs("reconstructed", exist_ok=True)
    
    # Convert the data to numpy arrays
    vibration_data = np.array(data.get('vibration', []))
    tachometer_data = np.array(data.get('tachometer', []))
    
    # Save as MAT file in reconstructed directory
    mat_file_path = f"reconstructed/{filename}.mat"
    scipy.io.savemat(mat_file_path, {
        'vibration': vibration_data,
        'tachometer': tachometer_data
    })
    
    print(f"Saved {filename}.mat to reconstructed directory")
    return jsonify({"status": "success", "file": filename}), 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001)