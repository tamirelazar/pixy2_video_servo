# Current System Behavior Documentation

This document records the current behavior of the video_servo_interface.py system before refactoring, to establish a baseline for comparison.

## Test Date
February 28, 2025

## System Test Results

### Startup Behavior
- Pixy2 initialization fails with error code -1 on multiple attempts
- System can continue functioning despite Pixy2 initialization failures
- Audio permissions are checked and microphone access is granted
- Frame dimensions are reported as 316x208

### Audio Device Selection
- System displays a list of available audio input devices
- Provides interactive prompt for device selection
- Accepts default selection by pressing Enter
- Available audio devices detected on test system:
  1. "Tamir's Special Friend Microphone" - 1 channel, 48000 Hz
  2. "External Microphone" - 1 channel, 48000 Hz
  3. "MacBook Pro Microphone" - 1 channel, 48000 Hz
  4. "Jump Desktop Microphone" - 8 channels, 192000 Hz
  5. "Jump Desktop Audio" - 8 channels, 192000 Hz

### Output Files
- System creates video files named in the format: `video_servo_YYYYMMDD_HHMMSS.mp4`
- During the test, two video files were created:
  - video_servo_20250228_115208.mp4 (0.3 KB)
  - video_servo_20250228_115222.mp4 (0.3 KB)
- File sizes are very small (0.3 KB), indicating they may be empty or contain minimal data due to the test duration

### Termination Behavior
- System responds to SIGINT (CTRL+C) signal
- Prints "Exiting..." message when terminating
- Exits with code 1 after forced termination

## Known Issues
1. Pixy2 initialization consistently fails with error code -1
2. System requires multiple retry attempts to proceed past Pixy2 initialization
3. Exit code is non-zero (1) after termination, even when core functionality appears to work

## Runtime Requirements
- Requires user input for audio device selection (but accepts default)
- Creates output files in the src/output directory
- Continues operation despite hardware initialization failures

This baseline document will serve as a reference to ensure that the system's core functionality remains intact throughout the refactoring process. 