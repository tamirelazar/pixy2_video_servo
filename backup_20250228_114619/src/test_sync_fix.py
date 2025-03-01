#!/usr/bin/env python3

"""
Test script to verify the audio-video synchronization fix.
This script locates the latest recorded audio and video files,
combines them using the updated combine_audio_video function,
and tests the playback to verify synchronization.
"""

import os
import sys
import glob
import time
import cv2
import subprocess
import logging
import json
from audio_recorder import combine_audio_video

# Setup basic logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger("test_sync_fix")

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

def get_media_info(file_path):
    """Get detailed media information using ffprobe"""
    if not os.path.exists(file_path):
        logger.error(f"File doesn't exist: {file_path}")
        return None
        
    cmd = [
        'ffprobe',
        '-v', 'quiet',
        '-print_format', 'json',
        '-show_format',
        '-show_streams',
        file_path
    ]
    
    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        if result.returncode != 0:
            logger.error(f"Error getting media info: {result.stderr}")
            return None
            
        return json.loads(result.stdout)
    except Exception as e:
        logger.error(f"Error analyzing file {file_path}: {str(e)}")
        return None

def play_media(file_path):
    """Play the media file to check synchronization visually"""
    if not os.path.exists(file_path):
        logger.error(f"File doesn't exist: {file_path}")
        return False
        
    # Use ffplay to play the file
    print(f"\nPlaying {os.path.basename(file_path)}...")
    print("Press 'q' to stop playback")
    
    try:
        subprocess.run([
            'ffplay',
            '-autoexit',
            '-window_title', f"Sync Test: {os.path.basename(file_path)}",
            file_path
        ])
        return True
    except Exception as e:
        logger.error(f"Error playing file: {str(e)}")
        return False

def main():
    """Test the audio-video synchronization fix"""
    print("=== Audio-Video Synchronization Fix Test ===")
    
    # Get output directory
    output_dir = os.path.join(os.path.dirname(__file__), 'output')
    if not os.path.exists(output_dir):
        print(f"Error: Output directory '{output_dir}' does not exist")
        print("Creating output directory...")
        try:
            os.makedirs(output_dir)
        except Exception as e:
            print(f"Failed to create output directory: {str(e)}")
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
    
    # Analyze source files
    print("\nAnalyzing source files...")
    
    video_info = get_media_info(latest_video)
    audio_info = get_media_info(latest_audio)
    
    if video_info and 'format' in video_info:
        video_duration = float(video_info['format'].get('duration', 0))
        print(f"Video duration: {video_duration:.3f} seconds")
    else:
        print("Could not determine video duration")
        
    if audio_info and 'format' in audio_info:
        audio_duration = float(audio_info['format'].get('duration', 0))
        print(f"Audio duration: {audio_duration:.3f} seconds")
    else:
        print("Could not determine audio duration")
    
    # Generate output path
    filename, ext = os.path.splitext(latest_video)
    output_path = f"{filename}_sync_fixed{ext}"
    
    print(f"\nOutput will be saved to: {output_path}")
    
    print("\nCombining audio and video with sync fix...")
    try:
        # Try to combine the files using the fixed function
        start_time = time.time()
        result = combine_audio_video(latest_video, latest_audio, output_path)
        end_time = time.time()
        
        if result:
            file_size = os.path.getsize(output_path)
            print(f"\nSUCCESS: Combined file created at {output_path}")
            print(f"File size: {file_size} bytes")
            print(f"Processing time: {end_time - start_time:.2f} seconds")
            
            # Analyze the output file
            print("\nAnalyzing output file...")
            output_info = get_media_info(output_path)
            
            if output_info and 'format' in output_info:
                output_duration = float(output_info['format'].get('duration', 0))
                print(f"Output file duration: {output_duration:.3f} seconds")
                
                # Check if stretching worked as expected
                if video_info and audio_info and 'format' in video_info and 'format' in audio_info:
                    video_duration = float(video_info['format'].get('duration', 0))
                    audio_duration = float(audio_info['format'].get('duration', 0))
                    
                    max_duration = max(video_duration, audio_duration)
                    
                    print(f"\nOriginal durations: video={video_duration:.3f}s, audio={audio_duration:.3f}s")
                    print(f"Output duration: {output_duration:.3f}s")
                    print(f"Expected duration: ~{max_duration:.3f}s")
                    
                    if abs(output_duration - max_duration) < 0.5:  # Within 0.5s tolerance
                        print("\nDuration test PASSED: Output duration matches expected duration")
                    else:
                        print("\nDuration test WARNING: Output duration doesn't match expected duration")
            
            # Offer to play the file
            print("\nWould you like to play the file to check synchronization? (y/n)")
            choice = input("> ").strip().lower()
            if choice == 'y':
                play_media(output_path)
        else:
            print(f"\nERROR: Failed to combine audio and video")
    except Exception as e:
        print(f"\nERROR: An exception occurred: {str(e)}")
        import traceback
        traceback.print_exc()
    
    print("\nTest completed.")

if __name__ == "__main__":
    main() 