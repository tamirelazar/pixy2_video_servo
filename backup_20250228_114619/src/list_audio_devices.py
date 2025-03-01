#!/usr/bin/env python3

import pyaudio
import json

def load_config():
    """Load config or use defaults"""
    try:
        with open('config.json', 'r') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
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

def list_audio_devices():
    """List all available audio input devices"""
    print("=== Audio Device List ===")
    
    try:
        # Initialize PyAudio
        p = pyaudio.PyAudio()
        
        # Get device count
        device_count = p.get_device_count()
        print(f"Found {device_count} audio devices:")
        
        # List all devices
        for i in range(device_count):
            device_info = p.get_device_info_by_index(i)
            
            # Calculate max values
            max_input_channels = device_info.get('maxInputChannels', 0)
            max_output_channels = device_info.get('maxOutputChannels', 0)
            
            # Skip devices with no input channels if we're only looking for input devices
            is_input = max_input_channels > 0
            is_output = max_output_channels > 0
            device_type = []
            if is_input:
                device_type.append("INPUT")
            if is_output:
                device_type.append("OUTPUT")
                
            # Print device details
            print(f"\nDevice {i}: {device_info.get('name')}")
            print(f"  Type: {', '.join(device_type)}")
            if is_input:
                print(f"  Max Input Channels: {max_input_channels}")
            if is_output:
                print(f"  Max Output Channels: {max_output_channels}")
            print(f"  Default Sample Rate: {device_info.get('defaultSampleRate')} Hz")
            
            # Print current config
            config = load_config()
            if config['audio'].get('device_index') == i:
                print(f"  ** CURRENTLY SELECTED IN CONFIG **")
            
        # Clean up
        p.terminate()
        
        # Check default devices
        default_input = p.get_default_input_device_info()
        print(f"\nDefault input device: {default_input['index']} - {default_input['name']}")
        
    except Exception as e:
        print(f"\nERROR: An exception occurred: {str(e)}")
        import traceback
        traceback.print_exc()
    
    print("\nList complete.")

if __name__ == "__main__":
    list_audio_devices() 