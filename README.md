# Intelligent Real-Time Attendance Through Facial Identification

An AI-powered student attendance management system using Deep Learning, Computer Vision and real-time facial recognition.

## Project Overview

This project automates student attendance using facial identification through a webcam. It detects faces, extracts facial feature embeddings, compares them against registered students and automatically records attendance.

The application includes a Streamlit dashboard for student registration, face recognition, attendance monitoring and CSV report downloads.

## Key Features

- Real-time face detection using YuNet.
- Facial feature extraction using SFace.
- 128-dimensional face embeddings.
- Face matching using cosine similarity.
- Multiple-sample student registration.
- Five-consecutive-frame recognition confirmation.
- Configurable webcam session duration.
- Automatic attendance recording.
- Same-day duplicate attendance prevention.
- Unknown-person rejection.
- SQLite database integration.
- Streamlit dashboard.
- Date-wise attendance reports.
- CSV export.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Webcam access and computer vision |
| YuNet | Face detection |
| SFace | Face feature extraction |
| NumPy | Numerical operations |
| Cosine Similarity | Face embedding comparison |
| SQLite | Student and attendance storage |
| Pandas | Attendance data processing |
| Streamlit | Web dashboard |
| ONNX | Pretrained model format |

## System Architecture

1. Webcam captures the student's face.
2. YuNet detects the face and facial landmarks.
3. SFace aligns the face and extracts its feature embedding.
4. The system compares the embedding against registered student embeddings using cosine similarity.
5. A similarity threshold determines whether the face matches a registered student.
6. Consecutive-frame confirmation reduces recognition based on isolated frames.
7. The attendance module checks for an existing record for that student and date.
8. SQLite stores the attendance result.
9. Streamlit displays student and attendance information.

## Project Structure

```text
Facial-Attendance/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── src/
│   ├── attendance.py
│   ├── database.py
│   ├── face_engine.py
│   ├── recognition.py
│   └── registration.py
│
├── models/
│   ├── face_detection_yunet_2023mar.onnx
│   ├── face_recognition_sface_2021dec.onnx
│   ├── LICENSE_YUNET
│   └── LICENSE_SFACE
│
├── data/
│   └── .gitkeep
│
└── reports/
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/HemCharanKalavakuri/Facial-Attendance.git
cd Facial-Attendance
```

### 2. Create a virtual environment

Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Run the application

```powershell
python -m streamlit run app.py
```

Open the local Streamlit URL displayed in the terminal.

## Face Recognition Models

### YuNet

YuNet is used for face detection. It identifies face locations and facial landmarks in webcam frames.

Official source:
https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet

### SFace

SFace is used for face feature extraction. It converts an aligned face into a numerical embedding that can be compared with registered embeddings.

Official source:
https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface

The project uses pretrained ONNX models. The models are not trained or fine-tuned as part of this implementation.

## Database

The application uses SQLite with two primary tables:

**Students**
- Student ID
- Name
- Face embedding
- Registration timestamp

**Attendance**
- Attendance ID
- Student ID
- Attendance date
- Attendance time
- Attendance status

Attendance is recorded once per student per day.

## Privacy and Security

- Student face embeddings and attendance records are stored locally.
- Real student images and database files should not be committed to public repositories.
- Only register participants who have provided appropriate consent.
- This academic prototype does not implement reliable liveness detection and should not be treated as secure biometric authentication.
- Similarity thresholds require validation with representative face samples.

## Limitations

- Recognition performance depends on lighting, camera quality and face positioning.
- The similarity threshold requires calibration.
- The prototype does not include robust photo/video anti-spoofing.
- The current implementation uses a local SQLite database.

## Future Improvements

- Face anti-spoofing and liveness detection.
- Administrator authentication and role-based access.
- Multiple-camera support.
- PostgreSQL integration.
- Recognition performance evaluation using precision, recall and false-acceptance/false-rejection metrics.
- Improved recognition threshold calibration.

## Author

Hem Charan Kalavakuri

GitHub: https://github.com/HemCharanKalavakuri

## Disclaimer

This project is developed as an academic and demonstration prototype. It is not intended to replace secure institutional biometric systems without further validation, privacy safeguards and security improvements.