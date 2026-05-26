# Face Emotion Recognition

Real-time face emotion recognition with a webcam, OpenCV, and FER.

## Features

- Opens the default webcam.
- Detects faces in real time.
- Shows the predicted emotion and confidence score above each face.
- Press `q` to quit.

## Setup

Create or activate a Python environment, then install dependencies:

```powershell
python -m pip install -r requirements.txt
```

If you use Conda:

```powershell
conda activate semantometrics_env
python -m pip install -r requirements.txt
```

## Run

```powershell
python face_emotion_recognition.py
```

## Notes

The `fer` package currently depends on `pkg_resources`, so `setuptools` is pinned below version 81.
