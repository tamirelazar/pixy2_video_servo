# Video Servo

A Python-based video servo control system for the Pixy2 camera, enabling automated pan/tilt tracking functionality with audio recording capabilities.

## Prerequisites

Before building and running the video servo system, ensure you have the following dependencies installed:

### macOS
```bash
brew install swig libusb portaudio ffmpeg
```

### Ubuntu/Debian
```bash
sudo apt-get update
sudo apt-get install -y swig libusb-1.0-0-dev python3-dev portaudio19-dev ffmpeg
```

Alternatively, you can use the provided installation script:
```bash
./install_prerequisites.sh
```

### Python Dependencies
Install the required Python packages using either:
```bash
# From the root directory
pip3 install -r requirements.txt

# Or from the python_demos directory
cd src/python_demos
pip3 install -r requirements.txt
```

## Building

1. Clone the repository:
```bash
git clone https://github.com/tamirelazar/video_servo.git
cd video_servo
```

2. Build the Python module:
```bash
cd src/python_demos
python3 setup.py build_ext --inplace
```

Note: The build process will create a `_pixy.cpython-*.so` file in the `python_demos` directory. This file is specific to your Python version and operating system.

### Common Build Issues

1. If you get an error about missing `libusb-1.0`:
   - On macOS: Make sure you've installed libusb with `brew install libusb`
   - On Ubuntu/Debian: Install with `sudo apt-get install libusb-1.0-0-dev`

2. If you get an error about missing `Python.h`:
   - On Ubuntu/Debian: Install python3-dev with `sudo apt-get install python3-dev`

3. If you get an error about SWIG:
   - Make sure SWIG is installed:
     - macOS: `brew install swig`
     - Ubuntu/Debian: `sudo apt-get install swig`

## Usage

1. Connect your Pixy2 camera to your computer via USB.

2. Run the video servo program:
```bash
cd src/python_demos
python3 video_servo.py
```

### Controls
- Movement: 
  - `a/d`: Pan left/right
  - `w/s`: Tilt up/down
  - `c`: Center servos

- Presets:
  - `1`: Smooth (slower, precise)
  - `2`: Responsive (quick)
  - `3`: Precise (balanced speed)
  - `4`: Balanced (default)

- Speed Control:
  - `[`: Decrease velocity scale
  - `]`: Increase velocity scale

- Video/Audio:
  - `r`: Toggle recording (video + audio)
  - `p`: Toggle preview
  - `q`: Quit

### Audio Recording
The system now supports audio recording alongside video capture. When enabled in the `config.json` file, audio will be recorded from your selected microphone whenever video recording is active. The recordings are automatically combined using FFmpeg after recording stops.

To configure audio settings, modify the `audio` section in `src/config.json`:
```json
"audio": {
    "enabled": true,       // Set to false to disable audio recording
    "sample_rate": 44100,  // Audio sample rate in Hz
    "channels": 1,         // Number of audio channels (1 for mono, 2 for stereo)
    "format": "paInt16",   // Audio format (paInt16, paInt24, paInt32, paFloat32)
    "chunk_size": 1024,    // Audio buffer chunk size
    "device_index": null   // Specify a device index or null for default
}
```

On first run with audio enabled, you'll be prompted to select an audio input device from available microphones.

### Output Files
Recordings are saved to the `src/output` directory with the following naming convention:
- Video: `video_servo_YYYYMMDD_HHMMSS.mp4`
- Audio: `audio_servo_YYYYMMDD_HHMMSS.wav`
- Combined: `video_servo_YYYYMMDD_HHMMSS_combined.mp4`

## Project Structure

```
.
├── src/
│   ├── arduino/            # Arduino library headers
│   ├── common/            # Common utility files
│   ├── libpixyusb2/      # Core USB communication library
│   ├── audio_recorder.py  # Audio recording functionality
│   ├── config.json        # Configuration settings
│   ├── video_servo_interface.py # Main interface program
│   └── python_demos/     # Python interface and examples
│       ├── setup.py      # Build script for Python module
│       ├── pixy.i        # SWIG interface file
│       ├── pixy_python_interface.cpp  # Python/C++ interface
│       ├── requirements.txt # Python dependencies
│       └── video_servo.py # Main program
├── install_prerequisites.sh
└── README.md
```

## Development

The project uses SWIG to generate Python bindings for the C++ Pixy2 library. The main components are:

- `video_servo.py`: Main program for video-based servo control
- `libpixyusb2`: Core C++ library for USB communication with Pixy2
- SWIG interface files for Python bindings

### Building from Source

The build process involves several steps:
1. SWIG generates Python wrapper code from the interface file (`pixy.i`)
2. The C++ code is compiled into a shared library
3. Python bindings are created to interface with the library

If you modify any of the C++ source files or SWIG interface, you'll need to rebuild the module:
```bash
cd src/python_demos
python3 setup.py clean --all
python3 setup.py build_ext --inplace
```

## License

This project is derived from the Pixy2 library. All original Pixy2 code retains its original license.

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request 

## Audio-Video Synchronization

The system now includes robust audio-video synchronization to ensure that recorded media stays properly aligned. This resolves issues where the audio track might be out of sync with the video.

Key features:

- **Timestamp-Based Synchronization**: Each audio and video frame is precisely timestamped at capture time
- **Real-time Synchronized Access**: External applications can access perfectly synchronized audio and video streams
- **Drift Monitoring**: The system continuously monitors audio-video drift with visual indicators
- **Enhanced FFmpeg Processing**: Improved audio-video combination that uses timestamp metadata
- **Configurable Parameters**: Fine-tune synchronization behavior through config.json
- **Adaptive Time Stretching**: Automatically stretches the shorter media file (audio or video) to match the duration of the longer one, ensuring perfect synchronization

### Configuration

Configure synchronization in the `config.json` file:

```json
"sync": {
  "buffer_size": 30,           // Number of frames to keep in sync buffer
  "enabled": true,             // Enable/disable synchronization
  "max_drift_warning_ms": 50,  // Threshold for warning on sync drift
  "max_drift_error_ms": 100,   // Threshold for error on sync drift
  "stretch_threshold_ms": 100  // Minimum time difference (ms) required to trigger time stretching
}
```

Enable sync debugging in the `config.json` file:

```json
"debug": {
  "show_sync_info": true       // Show sync quality info on frames
}
```

### Accessing Synchronized Media

External applications can access synchronized media in real-time:

```python
from video_servo_interface import get_synchronized_media

# Get synchronized media
sync_quality, frame, audio_data, timestamp = get_synchronized_media()

# sync_quality: Dictionary with stats about sync quality (avg_drift, max_drift)
# frame: The synchronized video frame (numpy array)
# audio_data: The synchronized audio data (bytes)
# timestamp: Current timestamp (milliseconds)
```

See `test_sync.py` for a complete example of a program that accesses synchronized media streams.

### Testing Synchronization

You can test the audio-video synchronization with the included test script:

```bash
python3 src/test_sync_fix.py
```

This script demonstrates the time-stretching algorithm by:
1. Finding the latest recorded audio and video files
2. Analyzing their durations and determining which file needs to be stretched
3. Creating a synchronized output file with perfect audio-video alignment
4. Providing options to play and verify the synchronized output 