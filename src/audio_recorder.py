#!/usr/bin/env python3

import pyaudio
import wave
import threading
import logging
import os
import time
import numpy as np
from contextlib import contextmanager
import subprocess
import sys

# Configure logging
logger = logging.getLogger("audio_recorder")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)

class AudioRecorder:
    def __init__(self, config):
        """Initialize audio recorder with configuration settings"""
        logger.debug("Initializing AudioRecorder with config: %s", config.get('audio', {}))
        self.config = config
        try:
            self.audio = pyaudio.PyAudio()
            logger.debug("PyAudio initialized successfully")
        except Exception as e:
            logger.error("Failed to initialize PyAudio: %s", str(e))
            raise
            
        self.stream = None
        self.frames = []
        self.is_recording = False
        self.recording_thread = None
        self.output_path = None
        self.setup_format()
        
    def setup_format(self):
        """Setup audio format based on config"""
        format_map = {
            'paInt16': pyaudio.paInt16,
            'paInt24': pyaudio.paInt24,
            'paInt32': pyaudio.paInt32,
            'paFloat32': pyaudio.paFloat32
        }
        
        config_format = self.config['audio']['format']
        if config_format not in format_map:
            logger.warning("Unsupported format '%s', defaulting to paInt16", config_format)
            config_format = 'paInt16'
            
        self.format = format_map.get(config_format, pyaudio.paInt16)
        self.sample_rate = self.config['audio']['sample_rate']
        self.channels = self.config['audio']['channels']
        self.chunk = self.config['audio']['chunk_size']
        
        logger.debug("Audio format set: format=%s, sample_rate=%d, channels=%d, chunk_size=%d", 
                   config_format, self.sample_rate, self.channels, self.chunk)
        
    def list_devices(self):
        """List available audio input devices"""
        logger.debug("Listing available audio input devices")
        info = []
        try:
            for i in range(self.audio.get_device_count()):
                device_info = self.audio.get_device_info_by_index(i)
                if device_info['maxInputChannels'] > 0:  # Only input devices
                    logger.debug("Found input device %d: %s", i, device_info['name'])
                    info.append({
                        'index': i,
                        'name': device_info['name'],
                        'channels': device_info['maxInputChannels'],
                        'sample_rate': device_info['defaultSampleRate']
                    })
            
            # Get default input device
            try:
                default_input = self.audio.get_default_input_device_info()
                logger.debug("Default input device: %d - %s", 
                           default_input['index'], default_input['name'])
            except Exception as e:
                logger.warning("Could not determine default input device: %s", str(e))
                
            return info
        except Exception as e:
            logger.error("Error listing audio devices: %s", str(e))
            return []
        
    def start_recording(self, output_path):
        """Start audio recording in a separate thread"""
        if self.is_recording:
            logger.warning("Recording already in progress, ignoring start request")
            return False
            
        logger.info("Starting audio recording to: %s", output_path)
        self.output_path = output_path
        self.frames = []
        self.is_recording = True
        
        # Select device
        device_index = self.config['audio']['device_index']
        if device_index is not None:
            logger.debug("Using device index: %s", device_index)
        else:
            logger.debug("Using default input device")
        
        # Open audio stream
        try:
            logger.debug("Opening audio stream")
            self.stream = self.audio.open(
                format=self.format,
                channels=self.channels,
                rate=self.sample_rate,
                input=True,
                input_device_index=device_index,
                frames_per_buffer=self.chunk
            )
            logger.debug("Audio stream opened successfully")
            
            # Start recording thread
            self.recording_thread = threading.Thread(target=self._record_audio)
            self.recording_thread.daemon = True
            self.recording_thread.start()
            logger.debug("Recording thread started")
            
            return True
        except Exception as e:
            self.is_recording = False
            logger.error("Failed to start audio recording: %s", str(e))
            raise
        
    def _record_audio(self):
        """Record audio data in a loop until stopped"""
        logger.debug("Record audio thread started")
        error_count = 0
        max_errors = 5
        
        while self.is_recording:
            try:
                data = self.stream.read(self.chunk, exception_on_overflow=False)
                self.frames.append(data)
                error_count = 0  # Reset error count on successful read
            except Exception as e:
                error_count += 1
                logger.error("Error recording audio [%d/%d]: %s", 
                           error_count, max_errors, str(e))
                
                # If we have too many consecutive errors, stop recording
                if error_count >= max_errors:
                    logger.error("Too many consecutive errors, stopping recording")
                    self.is_recording = False
                    break
                    
                # Small delay before trying again
                time.sleep(0.1)
                
        logger.debug("Record audio thread finished with %d frames", len(self.frames))
                
    def stop_recording(self):
        """Stop recording and save audio file"""
        if not self.is_recording:
            logger.warning("No recording in progress, ignoring stop request")
            return False
            
        logger.info("Stopping audio recording")
        self.is_recording = False
        
        # Wait for recording thread to finish
        if self.recording_thread and self.recording_thread.is_alive():
            logger.debug("Waiting for recording thread to finish")
            self.recording_thread.join(timeout=1.0)
            if self.recording_thread.is_alive():
                logger.warning("Recording thread did not finish within timeout")
            
        # Close and cleanup stream
        if self.stream:
            logger.debug("Closing audio stream")
            try:
                self.stream.stop_stream()
                self.stream.close()
                logger.debug("Audio stream closed")
            except Exception as e:
                logger.error("Error closing audio stream: %s", str(e))
            finally:
                self.stream = None
            
        # Save recorded audio
        if self.frames and self.output_path:
            logger.debug("Saving %d frames to audio file", len(self.frames))
            if not self._save_audio_file():
                logger.error("Failed to save audio file")
                return False
            
        return True
        
    def _save_audio_file(self):
        """Save recorded audio frames to a WAV file"""
        if not self.frames:
            logger.error("No audio frames to save")
            return False
            
        if not self.output_path:
            logger.error("No output path specified")
            return False
            
        try:
            # Create directory if it doesn't exist
            output_dir = os.path.dirname(self.output_path)
            if output_dir and not os.path.exists(output_dir):
                logger.debug("Creating output directory: %s", output_dir)
                os.makedirs(output_dir)
                
            logger.debug("Writing %d frames to WAV file: %s", 
                       len(self.frames), self.output_path)
            with wave.open(self.output_path, 'wb') as wf:
                wf.setnchannels(self.channels)
                wf.setsampwidth(self.audio.get_sample_size(self.format))
                wf.setframerate(self.sample_rate)
                wf.writeframes(b''.join(self.frames))
                
            # Verify file was created with non-zero size
            if os.path.exists(self.output_path):
                file_size = os.path.getsize(self.output_path)
                logger.info("Audio saved to %s (%d bytes)", self.output_path, file_size)
                if file_size < 100:
                    logger.warning("Audio file is suspiciously small (%d bytes)", file_size)
                return True
            else:
                logger.error("Audio file was not created")
                return False
        except Exception as e:
            logger.error("Error saving audio file: %s", str(e))
            import traceback
            logger.error("Traceback: %s", traceback.format_exc())
            return False
            
    def cleanup(self):
        """Clean up PyAudio resources"""
        logger.debug("Cleaning up AudioRecorder resources")
        if self.is_recording:
            logger.debug("Recording still active, stopping first")
            self.stop_recording()
        
        if hasattr(self, 'audio') and self.audio:
            try:
                logger.debug("Terminating PyAudio")
                self.audio.terminate()
                logger.debug("PyAudio terminated")
            except Exception as e:
                logger.error("Error terminating PyAudio: %s", str(e))


def combine_audio_video(video_path, audio_path, output_path=None):
    """Combine video and audio files using ffmpeg"""
    logger.info("Combining video and audio: video=%s, audio=%s", 
               os.path.basename(video_path), os.path.basename(audio_path))
               
    # Verify input files exist
    if not os.path.exists(video_path):
        logger.error("Video file not found: %s", video_path)
        return None
        
    if not os.path.exists(audio_path):
        logger.error("Audio file not found: %s", audio_path)
        return None
        
    # Get file sizes
    video_size = os.path.getsize(video_path)
    audio_size = os.path.getsize(audio_path)
    logger.debug("File sizes: video=%d bytes, audio=%d bytes", video_size, audio_size)
    
    # Check for empty files
    if video_size == 0:
        logger.error("Video file is empty: %s", video_path)
        return None
        
    if audio_size == 0:
        logger.error("Audio file is empty: %s", audio_path)
        return None
        
    if output_path is None:
        # Generate output path based on video path
        filename, ext = os.path.splitext(video_path)
        output_path = f"{filename}_combined{ext}"
        
    logger.debug("Output will be saved to: %s", output_path)
        
    try:
        # Check if ffmpeg is available
        try:
            subprocess.run(
                ['ffmpeg', '-version'], 
                stdout=subprocess.PIPE, 
                stderr=subprocess.PIPE, 
                text=True, 
                check=True
            )
            logger.debug("FFmpeg is available")
        except (subprocess.SubprocessError, FileNotFoundError) as e:
            logger.error("FFmpeg not found or not working: %s", str(e))
            return None
            
        # Use subprocess to call ffmpeg directly
        cmd = [
            'ffmpeg',
            '-i', video_path,
            '-i', audio_path,
            '-c:v', 'copy',     # Copy video codec to avoid re-encoding
            '-c:a', 'aac',      # Use AAC for audio
            '-strict', 'experimental',
            '-y',               # Overwrite output files without asking
            output_path
        ]
        
        logger.debug("Running FFmpeg command: %s", ' '.join(cmd))
        
        # Run ffmpeg command
        process = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        
        if process.returncode != 0:
            logger.error("FFmpeg error (code %d): %s", process.returncode, process.stderr)
            return None
            
        # Verify the output file was created with non-zero size
        if os.path.exists(output_path):
            file_size = os.path.getsize(output_path)
            logger.info("Combined audio and video to: %s (%d bytes)", output_path, file_size)
            if file_size < 1000:
                logger.warning("Combined file is suspiciously small (%d bytes)", file_size)
            return output_path
        else:
            logger.error("Combined file was not created: %s", output_path)
            return None
            
    except Exception as e:
        logger.error("Error combining audio and video: %s", str(e))
        import traceback
        logger.error("Traceback: %s", traceback.format_exc())
        return None


def select_audio_device(config):
    """Helper function to list and select audio devices"""
    logger.info("Running audio device selection")
    try:
        temp_recorder = AudioRecorder(config)
        devices = temp_recorder.list_devices()
        
        if not devices:
            logger.warning("No audio input devices found")
            print("No audio input devices found")
            return None
            
        print("\nAvailable audio input devices:")
        for i, device in enumerate(devices):
            print(f"{i+1}. {device['name']} - {device['channels']} channels, {int(device['sample_rate'])} Hz")
            
        choice = input("\nSelect device number (or Enter for default): ")
        if choice.strip():
            try:
                index = int(choice) - 1
                if 0 <= index < len(devices):
                    device_index = devices[index]['index']
                    logger.info("Selected audio device: %d - %s", 
                              device_index, devices[index]['name'])
                    print(f"Selected: {devices[index]['name']}")
                    return device_index
                else:
                    logger.warning("Invalid device selection: %s", choice)
                    print("Invalid selection, using default device")
            except ValueError:
                logger.warning("Invalid input: %s", choice)
                print("Invalid input, using default device")
                
        logger.info("Using default audio input device")
        print("Using default audio input device")
        return None
    except Exception as e:
        logger.error("Error selecting audio device: %s", str(e))
        print(f"Error selecting audio device: {str(e)}")
        return None


# Simple test function if this file is run directly
if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    
    # Default config
    test_config = {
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
    
    print("=== Audio Recorder Test ===")
    
    # Step 1: List devices
    print("\nStep 1: Listing audio devices...")
    temp_recorder = AudioRecorder(test_config)
    devices = temp_recorder.list_devices()
    temp_recorder.cleanup()
    
    if not devices:
        print("No audio input devices found!")
        sys.exit(1)
        
    # Step 2: Select a device
    print("\nStep 2: Select an audio device")
    device_index = select_audio_device(test_config)
    test_config['audio']['device_index'] = device_index
    
    # Step 3: Record a short sample
    print("\nStep 3: Recording a 3-second audio sample...")
    recorder = AudioRecorder(test_config)
    
    # Create output directory
    output_dir = os.path.join(os.path.dirname(__file__), 'output')
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    output_file = os.path.join(output_dir, f'test_recording_{int(time.time())}.wav')
    
    try:
        recorder.start_recording(output_file)
        print("Recording... (3 seconds)")
        time.sleep(3)
        recorder.stop_recording()
        recorder.cleanup()
        
        if os.path.exists(output_file):
            print(f"\nRecording saved to: {output_file}")
            print(f"File size: {os.path.getsize(output_file)} bytes")
            print("\nAudio recording test completed successfully!")
        else:
            print("\nERROR: Recording file was not created")
    except Exception as e:
        print(f"\nERROR: Recording failed: {str(e)}")
        import traceback
        traceback.print_exc() 