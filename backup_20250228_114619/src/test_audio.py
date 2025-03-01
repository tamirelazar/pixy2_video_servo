#!/usr/bin/env python3

import os
import time
import json
from audio_recorder import AudioRecorder, select_audio_device
import logging

# Setup basic logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

def load_config():
    """Load configuration or use defaults if not available"""
    try:
        with open('config.json', 'r') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        # Use default config if file not found or invalid
        return {
            "audio": {
                "enabled": True,
                "sample_rate": 44100,
                "channels": 1,
                "format": "paInt16",
                "chunk_size": 1024,
                "output_format": "wav",
                "device_index": None
            }
        }

def ensure_output_dir():
    """Ensure output directory exists"""
    output_dir = os.path.join(os.path.dirname(__file__), 'output')
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    return output_dir

def main():
    """Test audio recording functionality"""
    print("=== Audio Recording Test ===")
    
    # Load configuration
    config = load_config()
    print(f"Loaded configuration: {config['audio']}")
    
    # Create output directory if it doesn't exist
    output_dir = ensure_output_dir()
    output_file = os.path.join(output_dir, f'audio_test_{int(time.time())}.wav')
    print(f"Audio will be saved to: {output_file}")
    
    # Let user select audio device if needed
    if config['audio'].get('device_index') is None:
        print("\nNo audio device specified in config, prompting for selection...")
        device_index = select_audio_device(config)
        if device_index is not None:
            config['audio']['device_index'] = device_index
            print(f"Selected device index: {device_index}")
        else:
            print("Using default audio device")
    
    try:
        # Initialize audio recorder
        recorder = AudioRecorder(config)
        print("Audio recorder initialized successfully")
        
        # Start recording
        print("\nStarting audio recording for 5 seconds...")
        recorder.start_recording(output_file)
        
        # Record for 5 seconds
        time.sleep(5)
        
        # Stop recording
        print("Stopping recording...")
        recorder.stop_recording()
        
        # Clean up
        recorder.cleanup()
        
        # Verify file was created
        if os.path.exists(output_file):
            file_size = os.path.getsize(output_file)
            print(f"\nSUCCESS: Audio file created at {output_file}")
            print(f"File size: {file_size} bytes")
            if file_size < 1000:
                print("WARNING: File size is very small, may not contain valid audio data")
        else:
            print(f"\nERROR: Failed to create audio file at {output_file}")
            
    except Exception as e:
        print(f"\nERROR: An exception occurred: {str(e)}")
        import traceback
        traceback.print_exc()
    
    print("\nTest completed.")

if __name__ == "__main__":
    main() 