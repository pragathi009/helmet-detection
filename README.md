# 🪖 Helmet Detection and Tracking using YOLOv8 + ByteTrack

A real-time computer vision system for detecting and tracking motorcycles, riders, helmets, caps, and no-helmet violations using YOLOv8 and ByteTrack.

## Features

- Real-time object detection using YOLOv8
- Multi-object tracking with ByteTrack
- Detects:
  - Motorcycle
  - Person
  - Helmet
  - No Helmet
  - Cap
- Live object counting
- Saves annotated output video
- Smooth video playback
- CPU compatible

---

## Project Structure

```
helmet-detection/
│
├── detect.py
├── requirements.txt
├── README.md
│
├── models/
│   └── best.pt
│
├── videos/
│   └── test.mp4
│
├── outputs/
│   └── tracked_output.mp4
│
└── violations/   (optional)
```

---

## Dataset

Custom YOLOv8 dataset trained to detect:

- Cap
- Helmet
- Motorcycle
- No Helmet
- Person

---

## Installation

Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/helmet-detection.git
cd helmet-detection
```

Create a virtual environment

```bash
python -m venv venv
```

Activate it

### Windows

```bash
venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Project

Place the test video inside:

```
videos/test.mp4
```

Run

```bash
python detect.py
```

Press **Q** or **ESC** to exit.

---

## Output

The processed video is automatically saved to

```
outputs/tracked_output.mp4
```

The application displays live counts of:

- Motorcycles
- Persons
- Helmets
- No Helmet
- Caps

---

## Technologies Used

- Python
- OpenCV
- Ultralytics YOLOv8
- ByteTrack

---

## Future Improvements

- Helmet violation detection
- Automatic violation screenshot capture
- CSV violation logging
- License plate recognition
- Web dashboard for analytics

---

## Author

Pragathi
