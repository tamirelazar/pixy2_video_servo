#!/usr/bin/env python3

import os
import sys
import glob
from audio_recorder import combine_audio_video
import logging

# Setup basic logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

def find_latest_files(output_dir):
    """Find latest video and audio files"""
    # Find all video files
    video_files = glob.glob(os.path.join(output_dir, 'video_servo_*.mp4'))
    # Find all audio files
    audio_files = glob.glob(os.path.join(output_dir, 'audio_servo_*.wav'))
    # Additionally look for test audio files
    test_audio_files = glob.glob(os.path.join(output_dir, 'audio_test_*.wav'))
    
    audio_files.extend(test_audio_files)
    
    # Sort by modification time (newest first)
    video_files.sort(key=os.path.getmtime, reverse=True)
    audio_files.sort(key=os.path.getmtime, reverse=True)
    
    latest_video = video_files[0] if video_files else None
    latest_audio = audio_files[0] if audio_files else None
    
    return latest_video, latest_audio

def main():
    """Test audio-video combination functionality"""
    print("=== Audio-Video Combination Test ===")
    
    # Get output directory
    output_dir = os.path.join(os.path.dirname(__file__), 'output')
    if not os.path.exists(output_dir):
        print(f"Error: Output directory '{output_dir}' does not exist")
        sys.exit(1)
    
    # Find latest files for testing
    latest_video, latest_audio = find_latest_files(output_dir)
    
    if not latest_video:
        print("Error: No video files found in output directory")
        sys.exit(1)
        
    if not latest_audio:
        print("Error: No audio files found in output directory")
        sys.exit(1)
    
    print(f"Using video file: {latest_video}")
    print(f"Using audio file: {latest_audio}")
    
    # Generate output path
    filename, ext = os.path.splitext(latest_video)
    output_path = f"{filename}_combined_test{ext}"
    
    print(f"Output will be saved to: {output_path}")
    
    print("\nCombining audio and video...")
    try:
        # Try to combine the files
        result = combine_audio_video(latest_video, latest_audio, output_path)
        
        if result:
            file_size = os.path.getsize(output_path)
            print(f"\nSUCCESS: Combined file created at {output_path}")
            print(f"File size: {file_size} bytes")
        else:
            print(f"\nERROR: Failed to combine audio and video")
    except Exception as e:
        print(f"\nERROR: An exception occurred: {str(e)}")
        import traceback
        traceback.print_exc()
    
    print("\nTest completed.")

if __name__ == "__main__":
    main() 