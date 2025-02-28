#!/usr/bin/env python3

import os
import subprocess
import sys

def check_ffmpeg():
    """Check if FFmpeg is installed and working properly"""
    print("=== FFmpeg Installation Check ===")
    
    # Check if ffmpeg is in path
    try:
        # Run ffmpeg -version and get output
        process = subprocess.run(
            ['ffmpeg', '-version'],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        if process.returncode == 0:
            # Extract the first line with version info
            version_info = process.stdout.split('\n')[0]
            print(f"FFmpeg found: {version_info}")
            return True
        else:
            print("FFmpeg command returned an error:")
            print(process.stderr)
            return False
            
    except FileNotFoundError:
        print("ERROR: FFmpeg not found in PATH")
        print("\nPlease install FFmpeg:")
        print("  macOS: brew install ffmpeg")
        print("  Ubuntu/Debian: sudo apt-get install ffmpeg")
        return False
    except Exception as e:
        print(f"ERROR: An unexpected error occurred: {str(e)}")
        return False

def test_ffmpeg():
    """Test that FFmpeg can create a simple file"""
    if not check_ffmpeg():
        return False
    
    print("\nTesting FFmpeg functionality...")
    
    # Create a test directory
    test_dir = os.path.join(os.path.dirname(__file__), 'output')
    if not os.path.exists(test_dir):
        os.makedirs(test_dir)
    
    # Create paths for test files
    test_output = os.path.join(test_dir, 'ffmpeg_test.mp4')
    
    # Remove existing test file if it exists
    if os.path.exists(test_output):
        os.remove(test_output)
    
    try:
        # Create a simple test video
        cmd = [
            'ffmpeg',
            '-f', 'lavfi',           # Input is a filter
            '-i', 'testsrc=duration=1:size=320x240:rate=30',  # Generate a test pattern
            '-c:v', 'libx264',       # Use H.264 codec
            '-pix_fmt', 'yuv420p',   # Common pixel format
            '-y',                   # Overwrite without asking
            test_output
        ]
        
        # Run the command
        process = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        if process.returncode == 0:
            # Check if the file was created
            if os.path.exists(test_output):
                file_size = os.path.getsize(test_output)
                print(f"SUCCESS: Test file created at {test_output}")
                print(f"File size: {file_size} bytes")
                return True
            else:
                print(f"ERROR: Test file was not created at {test_output}")
                return False
        else:
            print(f"ERROR: FFmpeg command failed with return code {process.returncode}")
            print("Error output:")
            print(process.stderr)
            return False
            
    except Exception as e:
        print(f"ERROR: An exception occurred while testing FFmpeg: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_ffmpeg()
    if success:
        print("\nFFmpeg is working correctly!")
        sys.exit(0)
    else:
        print("\nFFmpeg test failed. Please check errors above.")
        sys.exit(1) 