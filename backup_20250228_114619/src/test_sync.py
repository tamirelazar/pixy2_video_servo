#!/usr/bin/env python3

"""
Test script for demonstrating real-time synchronized audio and video.
This acts as an example of how external applications can use the 
synchronized media from the video_servo_interface.
"""

import sys
import os
import time
import cv2
import numpy as np
import pyaudio
from threading import Thread
import json

# Import the synchronized media function
# Note: This assumes video_servo_interface is running and importable
try:
    from video_servo_interface import get_synchronized_media
except ImportError:
    print("Error: Could not import get_synchronized_media function.")
    print("Make sure video_servo_interface.py is in the same directory and is running.")
    sys.exit(1)

# Load configuration
CONFIG_PATH = os.path.join(os.path.dirname(__file__), 'config.json')
try:
    with open(CONFIG_PATH, 'r') as f:
        CONFIG = json.load(f)
except Exception as e:
    print(f"Error loading config file: {str(e)}")
    CONFIG = {}

# Audio playback settings
CHUNK = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 44100

def main():
    """Main function to demonstrate synchronized media playback"""
    print("Starting synchronized media test")
    print("This demonstrates accessing real-time synchronized audio and video")
    
    # Initialize PyAudio for playback
    p = pyaudio.PyAudio()
    
    # Open audio stream for playback
    try:
        stream = p.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=RATE,
            output=True,
            frames_per_buffer=CHUNK
        )
        print("Audio playback stream opened")
    except Exception as e:
        print(f"Error opening audio stream: {str(e)}")
        p.terminate()
        return
    
    # Create a window for displaying synchronized video
    window_name = "Synchronized Media"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 640, 480)
    
    print("Press 'q' to quit")
    
    try:
        # Main loop
        while True:
            # Get synchronized media
            sync_quality, frame, audio_data, timestamp = get_synchronized_media()
            
            if frame is not None:
                # Display sync quality information on the frame
                if sync_quality:
                    avg_drift = sync_quality.get("avg_drift", 0)
                    max_drift = sync_quality.get("max_drift", 0)
                    
                    # Add color-coded sync quality indicator
                    if max_drift > CONFIG.get("sync", {}).get("max_drift_error_ms", 100):
                        color = (0, 0, 255)  # Red for poor sync
                        status = "POOR"
                    elif max_drift > CONFIG.get("sync", {}).get("max_drift_warning_ms", 50):
                        color = (0, 255, 255)  # Yellow for marginal sync
                        status = "MARGINAL"
                    else:
                        color = (0, 255, 0)  # Green for good sync
                        status = "GOOD"
                    
                    # Add text to the frame
                    cv2.putText(
                        frame, 
                        f"Sync {status}: Avg={avg_drift:.1f}ms Max={max_drift:.1f}ms", 
                        (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 
                        0.7, 
                        color, 
                        2
                    )
                
                # Display timestamp
                cv2.putText(
                    frame,
                    f"Timestamp: {timestamp} ms",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )
                
                # Show the frame
                cv2.imshow(window_name, frame)
            
            # Play audio if available
            if audio_data:
                try:
                    stream.write(audio_data)
                except Exception as e:
                    print(f"Error playing audio: {str(e)}")
            
            # Check for key press to exit
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("Exiting...")
                break
            
            # Short sleep to prevent high CPU usage
            time.sleep(0.01)
    
    except KeyboardInterrupt:
        print("Interrupted by user")
    except Exception as e:
        print(f"Error in main loop: {str(e)}")
        import traceback
        traceback.print_exc()
    finally:
        # Clean up
        cv2.destroyAllWindows()
        stream.stop_stream()
        stream.close()
        p.terminate()
        print("Resources cleaned up")

if __name__ == "__main__":
    main() 