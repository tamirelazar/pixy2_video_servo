# Face Recognition Wrapper for Video Servo Interface

This module provides a wrapper around the video_servo_interface.py that:
1. Captures video frames from the Pixy camera as a continuous stream
2. Performs face recognition on those frames in real-time
3. Optionally tracks detected faces using the servo motors

## Dependencies

Install the required dependencies:

```bash
pip install -r requirements-face-recognition.txt
```

Note: Installing `dlib` might require additional system dependencies. On macOS, you might need to install it with:

```bash
brew install cmake
pip install dlib
```

On Linux:

```bash
sudo apt-get install cmake
pip install dlib
```

## Usage

### Basic Usage

Run the face recognition wrapper:

```bash
python src/face_recognition_wrapper.py
```

This will:
- Capture video frames from the Pixy camera
- Detect faces in the frames
- Recognize faces if they match known faces
- Track faces using the servo motors

### Command Line Options

```
usage: face_recognition_wrapper.py [-h] [--no-tracking] [--no-recognition]
                                  [--known-faces-dir KNOWN_FACES_DIR]
                                  [--add-face ADD_FACE]

Face Recognition Wrapper for Pixy Camera

optional arguments:
  -h, --help            show this help message and exit
  --no-tracking         Disable face tracking with servos
  --no-recognition      Disable face recognition (detection only)
  --known-faces-dir KNOWN_FACES_DIR
                        Directory for known faces (default: known_faces)
  --add-face ADD_FACE   Add a new face with the specified name and exit
```

### Adding Known Faces

To add a new face to the recognition database:

```bash
python src/face_recognition_wrapper.py --add-face "John Doe"
```

This will:
1. Start the camera
2. Capture a frame with your face
3. Extract and save the face encoding
4. Save a cropped image of your face in the known_faces directory

### Using as a Library

You can also use the FaceRecognitionWrapper class in your own code:

```python
from src.face_recognition_wrapper import FaceRecognitionWrapper

# Create the wrapper
wrapper = FaceRecognitionWrapper(
    enable_tracking=True,
    enable_recognition=True,
    known_faces_dir="known_faces"
)

# Start the wrapper
wrapper.start()

# Do other things...

# Stop the wrapper when done
wrapper.stop()
```

## Keyboard Controls

While the face recognition window is active:
- Press 'q' to quit

## Troubleshooting

### Face Recognition Not Working

If face recognition is not working:

1. Make sure the `face_recognition` library is installed correctly
2. Check that the `known_faces` directory exists and contains face images
3. Ensure there is adequate lighting for face detection

### Servo Tracking Issues

If face tracking with servos is not working properly:

1. Check that the Pixy2 camera is properly connected
2. Verify that the servo motors are functioning correctly
3. Adjust the PID controller parameters in the configuration file

## License

This project is licensed under the same license as the Video Servo Interface project. 