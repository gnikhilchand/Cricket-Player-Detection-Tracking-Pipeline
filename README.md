# Cricket Player Detection & Tracking Pipeline

## Overview
This project implements a computer vision pipeline to detect and track cricket players in video footage. It utilizes **RT-DETR (Real-Time Detection Transformer)** for high-accuracy detection and **ByteTrack** for robust multi-object tracking. Additionally, it features a **Top-View Projection** module that maps player movements onto a 2D digital representation of the cricket ground using Homography.

## Features
* **Player Detection:** Identifies players while filtering out non-human objects (stumps, balls).
* **Persistent Tracking:** Assigns unique, stable IDs to players across frames, handling occlusions.
* **Top-View Analytics:** Projects player coordinates onto a 2D pitch map to visualize spatial positioning.
* **Trajectory Visualization:** Generates heatmaps/trails showing player movement history.

## Dependencies
The project requires Python 3.8+ and the following libraries:
* `ultralytics` (Model inference)
* `supervision` (Annotation and handling detections)
* `opencv-python` (Video processing)
* `lapx` (Linear assignment for tracking)
* `numpy` (Matrix operations)

## Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd cricket-tracking-pipeline
    ```

2.  **Create a virtual environment (Recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install ultralytics supervision opencv-python lapx numpy
    ```

## Usage

1.  **Prepare Data:**
    * Place your input video file (e.g., `match_footage.mp4`) in the root directory.
    * Ensure the `Ground Image.png` file is present for the top-view projection.

2.  **Configure Coordinates (if changing camera angle):**
    * Open `main.py` and update the `SRC_PTS` array with the pixel coordinates of the pitch corners from your video.

3.  **Run the Pipeline:**
    ```bash
    python main.py
    ```

4.  **Output:**
    * The processed video will be saved as `final_submission_output.mp4` containing the side-by-side view (Camera View + Top-View Map).

## Project Structure
* `main.py`: Core script handling detection, tracking, and homography.
* `get_coords.py`: Helper utility to click and find pixel coordinates for calibration.
* `assets/`: Folder containing the ground map image.