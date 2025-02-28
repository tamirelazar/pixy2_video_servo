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

## Project Structure

```
.
├── src/
│   ├── arduino/            # Arduino library headers
│   ├── common/            # Common utility files
│   ├── libpixyusb2/      # Core USB communication library
│   └── python_demos/     # Python interface and examples
│       ├── setup.py      # Build script for Python module
│       ├── pixy.i        # SWIG interface file
│       ├── pixy_python_interface.cpp  # Python/C++ interface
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