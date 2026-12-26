# Face Comparison Demo

An educational local OpenCV prototype that compares a user-captured reference image with webcam face regions.

## Features

- Face region detection and local capture.
- Explores OpenCV LBPH recognition.
- Displays experimental similarity feedback.

## Getting started

Use Python, a webcam, and a desktop environment with GUI support. From the repository directory:

```bash
python -m pip install opencv-contrib-python numpy
python "saveface.py"
```

## Usage

Use only your own face or imagery with explicit consent and keep the locally saved FACES folder private. Press q to exit.

## Project status

Not a secure biometric or authentication system. Comparisons can be wrong, and the prototype has not been validated for accuracy or demographic fairness.
