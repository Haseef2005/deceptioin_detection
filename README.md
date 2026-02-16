# Deception Detection using Face Landmarks

This project implements a deception detection system that analyzes facial expressions and head movements from video data. It extracts 3D facial landmarks using MediaPipe and uses them to compute features related to eye openness, lip movement, eyebrow height, and head orientation.

## Features

- **Automated Landmark Extraction**: Uses MediaPipe Face Landmarker to track 468 facial landmarks.
- **Dynamic Feature Engineering**: Computes behavioral signals including:
  - Eye openness (Blinking patterns)
  - Lip width (Mouth tension)
  - Eyebrow height (Expression changes)
  - Head Pose (Pitch, Yaw, Roll)
  - Velocity and Tension (Derivatives and Rolling Standard Deviation)
- **Machine Learning**: Trains a classifier to distinguish between "truthful" and "deceptive" behaviors.

## Project Structure

- `deception_detection.ipynb`: Main Jupyter notebook for data processing and model training.
- `requirements.txt`: List of Python dependencies.
- `face_landmarker.task`: MediaPipe model file for landmark detection.
- `landmarks_cache/`: Directory to store pre-extracted landmarks for performance.
- `Real-life Deception Detection Dataset With Train Test/`: The dataset used for training and evaluation.

## Getting Started

### Prerequisites

- Python 3.8+
- [MediaPipe Face Landmarker Model](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task) (Should be placed in the root directory).

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/time_series_deception.git
   cd time_series_deception
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

## Usage

1. Open the Jupyter notebook:
   ```bash
   jupyter notebook deception_detection.ipynb
   ```
2. Run the cells to download the dataset (if not present), extract landmarks, and train the model.

## Dataset

This project uses the **Real-life Deception Detection Dataset**. It consists of videos labeled as "lie" or "truth" from real-world scenarios.

## License

[MIT](LICENSE)
