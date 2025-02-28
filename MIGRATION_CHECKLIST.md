# Video Servo Migration Checklist

## Prerequisites Installation
- [ ] Install SWIG
  ```bash
  # For macOS
  brew install swig
  # For Ubuntu/Debian
  # sudo apt-get install swig
  ```
- [ ] Install libusb-1.0
  ```bash
  # For macOS
  brew install libusb
  # For Ubuntu/Debian
  # sudo apt-get install libusb-1.0-0-dev
  ```
- [ ] Install Python development headers
  ```bash
  # For Ubuntu/Debian only
  # sudo apt-get install python3-dev
  ```

## Files to Copy

### Python Files
- [x] `src/host/libpixyusb2_examples/python_demos/video_servo.py` → `src/python_demos/`
- [x] `src/host/libpixyusb2_examples/python_demos/video_servo_config.json` → `src/python_demos/`
- [x] `src/host/libpixyusb2_examples/python_demos/pixy.py` → `src/python_demos/`
- [x] `src/host/libpixyusb2_examples/python_demos/_pixy.cpython-*.so` → `src/python_demos/`

### Build Files
- [x] `src/host/libpixyusb2_examples/python_demos/pixy.i` → `src/python_demos/`
- [x] `src/host/libpixyusb2_examples/python_demos/pixy_python_interface.cpp` → `src/python_demos/`
- [x] `src/host/libpixyusb2_examples/python_demos/swig.dat` → `src/python_demos/`

### C++ Library Files
- [x] `src/host/libpixyusb2/src/libpixyusb2.cpp` → `src/libpixyusb2/src/`
- [x] `src/host/libpixyusb2/src/usblink.cpp` → `src/libpixyusb2/src/`
- [x] `src/host/libpixyusb2/src/util.cpp` → `src/libpixyusb2/src/`
- [x] `src/host/libpixyusb2/include/libpixyusb2.h` → `src/libpixyusb2/include/`
- [x] `src/host/libpixyusb2/include/usblink.h` → `src/libpixyusb2/include/`
- [x] `src/host/libpixyusb2/include/util.h` → `src/libpixyusb2/include/`

### Common Files
- [x] `src/common/src/chirp.cpp` → `src/common/src/`
- [x] `src/common/inc/chirp.hpp` → `src/common/inc/`

### Arduino Library Headers
- [x] `src/host/arduino/libraries/Pixy2/*.h` → `src/arduino/libraries/Pixy2/`

## Post-Migration Tasks
- [ ] Create new build script based on `scripts/build_python_demos.sh`
- [ ] Test building the Python module in new structure
- [ ] Test running video_servo.py
- [ ] Create README.md with build and usage instructions
- [ ] Initialize git repository
- [ ] Make initial commit

## Notes
- The new directory structure will be simplified compared to the original
- All paths in build scripts need to be updated to match new structure
- Ensure all dependencies are properly documented
- Test on both macOS and Linux if possible 