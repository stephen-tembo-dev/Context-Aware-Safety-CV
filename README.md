# Real-Time Child Safety Risk Detection System

This project is a sophisticated, real-time computer vision system designed to monitor children's play environments and identify potential safety risks. 

Unlike traditional security systems that merely record video, this system evaluates the scene **contextually** using Vision-Language Models (VLMs) and **spatially** using Object/Pose detection algorithms to identify hazardous intersections.

## Architecture

The system pipeline is entirely custom-built and operates in two simultaneous lanes to compute an intelligent, contextual risk factor:

1. **Spatial Perception (YOLOv8):** 
   - Uses `yolov8n.pt` for real-time object detection (identifying dangerous household objects such as knives, scissors, or bottles).
   - Uses `yolov8n-pose.pt` for ultra-fast human pose estimation.
   - Computes pixel-distance between a person's vulnerable keypoints (like hands) and hazardous object bounding boxes (Proximity Math).
2. **Context Analyzer (Google Gemini):**
   - A multi-threaded background process that extracts visual frames from the video loop every 3 seconds.
   - Hands frames securely to Google's `gemini-2.5-flash` Multimodal API.
   - Evaluates the "abstract danger" of the whole environment (e.g. recognizing a child climbing on a rollercoaster, near a cliff, or balancing on a railing).
   - Generates an exponential **Risk Multiplier** to instantly trigger safety alarms before an object-level hazard even occurs.

---

## Installation & Setup

1. **Clone or Open the Repository**
2. **Create a Virtual Environment**
   Open PowerShell and run:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
3. **Install Dependencies**
   The computer vision suite includes Heavy dependencies like `ultralytics`, `torch`, `opencv-python`, and Google Gemini.
   ```powershell
   pip install -r requirements.txt
   ```

## Configuration

To power the scene's "Context Analyzer", the system requires a secure Google Gemini API token.
Set your token as an environment variable in Powershell before running:

```powershell
$env:GEMINI_API_KEY="AIzaSy_YOUR_API_KEY_HERE"
```

---

## Usage Guide

The script `main.py` is the central hub for the pipeline. It supports natively streaming from local webcams, IP Phone cameras, and direct internet URLs (including YouTube Shorts).

### 1. Web Camera (Default)
To run the system using your laptop's built-in webcam (`source 0`):
```powershell
python main.py
```

### 2. IP Phone Camera (Wireless)
If you are using an app like **IP Webcam** on Android/iOS to stream your phone camera over Wi-Fi, provide the direct snapshot endpoint to bypass MJPEG stream bugs:
```powershell
python main.py --source "http://192.168.1.100:8080/shot.jpg"
```

### 3. YouTube Shorts and Standard Videos
The system has native integration with `yt-dlp` to parse complex modern streaming signatures. Just paste the URL directly as the `--source`!
```powershell
python main.py --source "https://www.youtube.com/shorts/P9jqFr3TvSE"
```

> **Note:** Press the **`q`** key on your keyboard while the video window is focused to safely quit the stream and close the daemon threads!

---

## File Structure

* `main.py` - Core application logic, video streaming loop, GUI drawing.
* `perception.py` - Wraps the Ultralytics logic for YOLO bounds and skeletons.
* `context_analyzer.py` - Handles the asynchronous VLM calls to evaluate global environmental threats.
* `risk_assessment.py` - Computes physical distance overlaps, risk thresholds, and contextual multipliers.
* `requirements.txt` - Required python packages.
