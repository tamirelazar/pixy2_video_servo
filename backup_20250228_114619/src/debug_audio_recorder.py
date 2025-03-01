#!/usr/bin/env python3

import os
import inspect
import importlib
import sys

def debug_audio_recorder():
    """Debug the AudioRecorder module and verify its structure"""
    print("=== AudioRecorder Module Debug ===")
    
    # Check if the audio_recorder.py file exists
    audio_recorder_path = os.path.join(os.path.dirname(__file__), 'audio_recorder.py')
    if not os.path.exists(audio_recorder_path):
        print(f"ERROR: audio_recorder.py not found at {audio_recorder_path}")
        return False
    
    print(f"Found audio_recorder.py at {audio_recorder_path}")
    
    # Try to import the module
    try:
        print("\nTrying to import the audio_recorder module...")
        
        # Add the directory to the path if needed
        module_dir = os.path.dirname(audio_recorder_path)
        if module_dir not in sys.path:
            sys.path.insert(0, module_dir)
        
        # Force reload if already imported
        import audio_recorder
        importlib.reload(audio_recorder)
        
        print("Successfully imported the audio_recorder module")
        
        # Check for AudioRecorder class
        if hasattr(audio_recorder, 'AudioRecorder'):
            print("\nFound AudioRecorder class")
            
            # Inspect the AudioRecorder class
            methods = inspect.getmembers(audio_recorder.AudioRecorder, predicate=inspect.isfunction)
            
            # Print methods
            print(f"AudioRecorder has {len(methods)} methods:")
            for name, method in methods:
                method_sig = str(inspect.signature(method))
                print(f"  - {name}{method_sig}")
            
            # Check for required methods
            required_methods = ['__init__', 'start_recording', 'stop_recording', 'cleanup']
            for method in required_methods:
                if any(name == method for name, _ in methods):
                    print(f"✓ Required method found: {method}")
                else:
                    print(f"✗ Missing required method: {method}")
        else:
            print("ERROR: AudioRecorder class not found in module")
            return False
        
        # Check for combine_audio_video function
        if hasattr(audio_recorder, 'combine_audio_video'):
            print("\nFound combine_audio_video function")
            
            # Get signature
            func_sig = str(inspect.signature(audio_recorder.combine_audio_video))
            print(f"combine_audio_video{func_sig}")
        else:
            print("ERROR: combine_audio_video function not found in module")
            return False
        
        # Check for select_audio_device function
        if hasattr(audio_recorder, 'select_audio_device'):
            print("\nFound select_audio_device function")
            
            # Get signature
            func_sig = str(inspect.signature(audio_recorder.select_audio_device))
            print(f"select_audio_device{func_sig}")
        else:
            print("ERROR: select_audio_device function not found in module")
            return False
        
        return True
        
    except ImportError as e:
        print(f"ERROR: Failed to import audio_recorder module: {str(e)}")
        return False
    except Exception as e:
        print(f"ERROR: An unexpected error occurred: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = debug_audio_recorder()
    if success:
        print("\nAudioRecorder module validation completed successfully!")
        sys.exit(0)
    else:
        print("\nAudioRecorder module validation failed. Please check errors above.")
        sys.exit(1) 