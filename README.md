# Video Servo

A Python-based video servo control system for the Pixy2 camera, enabling automated pan/tilt tracking functionality.

## Prerequisites

Before building and running the video servo system, ensure you have the following dependencies installed:

### macOS
```bash
brew install swig libusb
```

### Ubuntu/Debian
```bash
sudo apt-get update
sudo apt-get install -y swig libusb-1.0-0-dev python3-dev
```

Alternatively, you can use the provided installation script:
```bash
./install_prerequisites.sh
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

## Usage

1. Connect your Pixy2 camera to your computer via USB.

2. Run the video servo program:
```bash
cd src/python_demos
python3 video_servo.py
```

## Project Structure

```
.
├── src/
│   ├── arduino/            # Arduino library headers
│   ├── common/            # Common utility files
│   ├── libpixyusb2/      # Core USB communication library
│   └── python_demos/     # Python interface and examples
├── install_prerequisites.sh
└── README.md
```

## Development

The project uses SWIG to generate Python bindings for the C++ Pixy2 library. The main components are:

- `video_servo.py`: Main program for video-based servo control
- `libpixyusb2`: Core C++ library for USB communication with Pixy2
- SWIG interface files for Python bindings

## License

This project is derived from the Pixy2 library. All original Pixy2 code retains its original license.

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request 