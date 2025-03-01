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
import json
from media_sync import MediaTimestampGenerator

# Load configuration
CONFIG_PATH = os.path.join(os.path.dirname(__file__), 'config.json')
try:
    with open(CONFIG_PATH, 'r') as f:
        CONFIG = json.load(f)
except Exception as e:
    print(f"Error loading config file: {str(e)}")
    CONFIG = {}

# Configure logging
logger = logging.getLogger("audio_recorder")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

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
        self.frames = []  # Will be changed to store (timestamp, data) tuples
        self.is_recording = False
        self.recording_thread = None
        self.output_path = None
        self.timestamp_generator = None  # Will be initialized on recording start
        self.setup_format()
        
    def setup_format(self):
        """Setup audio format based on config"""
        format_map = {
            'paInt16': pyaudio.paInt16,
            'paInt24': pyaudio.paInt24,
            'paInt32': pyaudio.paInt32,
            'paFloat32': pyaudio.paFloat32
        }
        
        audio_config = self.config.get('audio', {})
        
        # Get configuration values with defaults
        self.format = format_map.get(audio_config.get('format', 'paInt16'), pyaudio.paInt16)
        self.sample_rate = audio_config.get('sample_rate', 44100)
        self.channels = audio_config.get('channels', 1)
        self.chunk = audio_config.get('chunk_size', 1024)
        
        logger.debug("Audio format set: format=%s, sample_rate=%d, channels=%d, chunk_size=%d", 
                  audio_config.get('format', 'paInt16'), 
                  self.sample_rate, 
                  self.channels, 
                  self.chunk)
        
    def list_devices(self):
        """List available audio input devices"""
        logger.debug("Listing available audio input devices")
        input_devices = []
        
        try:
            device_count = self.audio.get_device_count()
            
            # Get default input device
            default_input = self.audio.get_default_input_device_info()
            default_device_index = default_input['index'] if default_input else None
            
            # List input devices
            for i in range(device_count):
                try:
                    device_info = self.audio.get_device_info_by_index(i)
                    if device_info['maxInputChannels'] > 0:  # This is an input device
                        is_default = device_info['index'] == default_device_index
                        input_devices.append({
                            'index': device_info['index'],
                            'name': device_info['name'],
                            'channels': device_info['maxInputChannels'],
                            'sample_rate': int(device_info['defaultSampleRate']),
                            'is_default': is_default
                        })
                        logger.debug("Found input device %d: %s", 
                                  device_info['index'], 
                                  device_info['name'])
                except Exception as e:
                    logger.error("Error getting device info for index %d: %s", i, str(e))
            
            logger.debug("Default input device: %s - %s", 
                      default_device_index,
                      default_input['name'] if default_input else "None")
                      
            return input_devices, default_device_index
            
        except Exception as e:
            logger.error("Failed to list audio devices: %s", str(e))
            return [], None
        
    def start_recording(self, output_path):
        """Start audio recording in a separate thread"""
        if self.is_recording:
            logger.warning("Recording already in progress, ignoring start request")
            return False
            
        logger.info("Starting audio recording to: %s", output_path)
        self.output_path = output_path
        self.frames = []
        self.is_recording = True
        
        # Initialize timestamp generator
        self.timestamp_generator = MediaTimestampGenerator()
        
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
            logger.info("Audio stream opened successfully")
            
            # Start recording thread
            self.recording_thread = threading.Thread(target=self._record_audio)
            self.recording_thread.daemon = True
            self.recording_thread.start()
            logger.info("Recording thread started")
            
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
        frame_count = 0
        last_log_time = time.time()
        log_interval = 1.0  # Log every second
        
        while self.is_recording:
            try:
                # Get current timestamp before reading audio data
                timestamp = self.timestamp_generator.get_timestamp()
                
                data = self.stream.read(self.chunk, exception_on_overflow=False)
                self.frames.append((timestamp, data))  # Store timestamp with audio data
                frame_count += 1
                error_count = 0  # Reset error count on successful read
                
                # Periodically log frame count
                current_time = time.time()
                if current_time - last_log_time >= log_interval:
                    logger.debug("Recording progress: %d frames collected (%d bytes)", 
                               frame_count, 
                               sum(len(frame[1]) for frame in self.frames))  # Access data via tuple index 1
                    last_log_time = current_time
                    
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
                
        logger.debug("Record audio thread finished with %d frames (%d bytes)", 
                   len(self.frames), 
                   sum(len(frame[1]) for frame in self.frames))  # Access data via tuple index 1
                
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
            self.recording_thread.join(timeout=2.0)
            if self.recording_thread.is_alive():
                logger.warning("Recording thread did not finish, proceeding anyway")
                
        # Close the audio stream
        if self.stream:
            try:
                logger.debug("Closing audio stream")
                self.stream.stop_stream()
                self.stream.close()
                logger.debug("Audio stream closed")
            except Exception as e:
                logger.error("Error closing audio stream: %s", str(e))
                
        # Save the audio file if we have frames
        if self.frames and self.output_path:
            try:
                logger.debug("Saving audio to %s", self.output_path)
                
                # Ensure output directory exists
                os.makedirs(os.path.dirname(os.path.abspath(self.output_path)), exist_ok=True)
                
                # Write audio data to file
                with wave.open(self.output_path, 'wb') as wf:
                    wf.setnchannels(self.channels)
                    wf.setsampwidth(self.audio.get_sample_size(self.format))
                    wf.setframerate(self.sample_rate)
                    # Extract just the audio data from each (timestamp, data) tuple
                    for _, audio_data in self.frames:
                        wf.writeframes(audio_data)
                
                # Create timestamp file for synchronization
                self._save_timestamp_metadata()
                
                file_size = os.path.getsize(self.output_path)
                logger.info("Audio saved to %s (%d bytes / %.2f MB)", 
                          self.output_path, 
                          file_size,
                          file_size / (1024 * 1024))
                          
                return True
            except Exception as e:
                logger.error("Failed to save audio file: %s", str(e))
                import traceback
                logger.error("Traceback: %s", traceback.format_exc())
                return False
        else:
            logger.warning("No audio frames collected or no output path, nothing to save")
            return False
    
    def _save_timestamp_metadata(self):
        """Save timestamp metadata to a file"""
        try:
            if not self.frames:
                logger.warning("No frames to save timestamps for")
                return
            
            # Create metadata filename by adding .meta.json extension
            metadata_path = self.output_path + '.meta.json'
            
            # Prepare timestamp data - we only need frame index and timestamps
            timestamp_data = {
                "sample_rate": self.sample_rate,
                "channels": self.channels,
                "chunk_size": self.chunk,
                "frame_count": len(self.frames),
                "total_samples": len(self.frames) * self.chunk,
                "frames": [
                    {"frame_index": i, "timestamp_ms": ts}
                    for i, (ts, _) in enumerate(self.frames)
                ]
            }
            
            # Save as JSON
            import json
            with open(metadata_path, 'w') as f:
                json.dump(timestamp_data, f, indent=2)
                
            logger.debug("Saved timestamp metadata to %s", metadata_path)
        except Exception as e:
            logger.error("Failed to save timestamp metadata: %s", str(e))
    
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

    def get_audio_frames_with_timestamps(self):
        """Return a copy of the current audio frames with their timestamps
        
        Returns:
            List of (timestamp, audio_data) tuples
        """
        return self.frames.copy() if self.frames else []

    def get_latest_audio_frame(self):
        """Return the latest audio frame and timestamp
        
        Returns:
            Tuple of (timestamp, audio_data) or None if no frames
        """
        return self.frames[-1] if self.frames else None


def combine_audio_video(video_path, audio_path, output_path=None):
    """Combine video and audio files using ffmpeg with enhanced synchronization"""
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
    
    # Check for metadata file
    metadata_path = audio_path + '.meta.json'
    use_metadata = os.path.exists(metadata_path)
    if use_metadata:
        logger.info("Found audio metadata file, will use for enhanced synchronization")
    else:
        logger.warning("No audio metadata file found, using basic synchronization")
        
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
        
        # Load metadata if available
        offset_ms = 0
        if use_metadata:
            try:
                import json
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                
                # Get the timestamp of the first audio frame for synchronization
                if metadata.get("frames") and len(metadata["frames"]) > 0:
                    # Use the first frame's timestamp as our baseline
                    offset_ms = metadata["frames"][0]["timestamp_ms"]
                    logger.debug("Using metadata offset: %d ms", offset_ms)
            except Exception as e:
                logger.error("Failed to load metadata file: %s", str(e))
                use_metadata = False
        
        # First, get duration of both audio and video files
        def get_duration(file_path):
            cmd = [
                'ffprobe', 
                '-v', 'error', 
                '-show_entries', 'format=duration', 
                '-of', 'json', 
                file_path
            ]
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            if result.returncode != 0:
                logger.error("Could not determine duration: %s", result.stderr)
                return None
            try:
                import json
                duration = json.loads(result.stdout)['format']['duration']
                return float(duration)
            except (json.JSONDecodeError, KeyError, ValueError) as e:
                logger.error("Error parsing duration: %s", str(e))
                return None
                
        video_duration = get_duration(video_path)
        audio_duration = get_duration(audio_path)
        
        if video_duration is None or audio_duration is None:
            logger.warning("Could not determine media durations, using basic synchronization")
        else:
            logger.info("Media durations: video=%.3f sec, audio=%.3f sec", 
                      video_duration, audio_duration)
        
        # Prepare ffmpeg command with enhanced synchronization options
        cmd = ['ffmpeg']
        
        # Determine which file needs to be stretched
        video_filter = None
        audio_filter = None
        
        if video_duration is not None and audio_duration is not None:
            # Get stretch threshold from config, default to 100ms
            stretch_threshold_sec = CONFIG.get('sync', {}).get('stretch_threshold_ms', 100) / 1000.0
            
            # Only apply stretching if there's a significant difference
            duration_diff = abs(video_duration - audio_duration)
            if duration_diff > stretch_threshold_sec:  # More than the threshold difference
                logger.info("Adjusting media durations (difference: %.3f sec)", duration_diff)
                
                if video_duration < audio_duration:
                    # Video is shorter, need to stretch video
                    stretch_ratio = audio_duration / video_duration
                    logger.info("Stretching video by factor %.4f", stretch_ratio)
                    video_filter = f"setpts={stretch_ratio}*PTS"
                elif audio_duration < video_duration:
                    # Audio is shorter, need to stretch audio
                    stretch_ratio = video_duration / audio_duration
                    logger.info("Stretching audio by factor %.4f", stretch_ratio)
                    audio_filter = f"atempo={1/stretch_ratio}"
            else:
                logger.debug("No stretching needed, duration difference (%.3f sec) is below threshold (%.3f sec)",
                           duration_diff, stretch_threshold_sec)
        
        # Add synchronization options based on metadata availability
        if use_metadata and offset_ms > 0:
            # Calculate offset in seconds (for itsoffset parameter)
            offset_sec = offset_ms / 1000.0
            logger.debug("Using offset: %f seconds (%d ms)", offset_sec, offset_ms)
            
            # Apply offset to input - must come BEFORE the input it applies to
            cmd.extend([
                '-i', video_path,
                '-itsoffset', f'{offset_sec}',  # Apply offset to the next input (audio)
                '-i', audio_path,
            ])
        else:
            # No special timing parameters needed
            cmd.extend([
                '-i', video_path,
                '-i', audio_path,
            ])
        
        # Add filter complex if needed
        filter_complex = []
        map_options = ['-map', '0:v', '-map', '1:a']  # Default mapping
        
        if video_filter:
            filter_complex.append(f"[0:v]{video_filter}[vout]")
            map_options = ['-map', '[vout]', '-map', '1:a']  # Update mapping to use filtered output
        
        if audio_filter:
            filter_complex.append(f"[1:a]{audio_filter}[aout]")
            if video_filter:
                map_options = ['-map', '[vout]', '-map', '[aout]']
            else:
                map_options = ['-map', '0:v', '-map', '[aout]']
        
        if filter_complex:
            cmd.extend(['-filter_complex', ';'.join(filter_complex)])
        
        # Add mapping options
        cmd.extend(map_options)
        
        # Add codec parameters
        cmd.extend([
            '-c:v', 'libx264',  # Use video encoding to handle potential filter
            '-c:a', 'aac',      # Use AAC for audio
            '-strict', 'experimental',
            '-shortest',        # End when shortest input ends
        ])
        
        # Add additional synchronization parameters
        if use_metadata:
            cmd.extend([
                '-vsync', '2',     # Passthrough video with sync inserts if needed
                '-async', '1000'   # Audio sync tolerance in samples
            ])
        
        # Add output file path and overwrite flag
        cmd.extend(['-y', output_path])
        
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
    """Display available audio devices and let user select one"""
    logger.info("Running audio device selection")
    try:
        temp_recorder = AudioRecorder(config)
        devices, default_device_index = temp_recorder.list_devices()
        
        if not devices:
            logger.warning("No audio input devices found")
            return None
            
        print("\nAvailable audio input devices:")
        for i, device in enumerate(devices):
            print(f"{i+1}. {device['name']} - {device['channels']} channels, {device['sample_rate']} Hz")
            
        choice = input("\nSelect device number (or Enter for default): ")
        
        if choice:
            try:
                choice_idx = int(choice) - 1  # Convert to zero-based index
                if 0 <= choice_idx < len(devices):
                    selected_index = devices[choice_idx]['index']
                    logger.info("Selected audio device: %s - %s", selected_index, devices[choice_idx]['name'])
                    print(f"Selected: {devices[choice_idx]['name']}")
                    return selected_index
                else:
                    logger.warning("Invalid selection, using default device")
                    print("Invalid selection, using default device")
            except ValueError:
                logger.warning("Invalid input, using default device")
                print("Invalid input, using default device")
        
        # Use default device
        logger.info("Using default audio input device")
        print("Using default audio input device")
        return default_device_index
    except Exception as e:
        logger.error("Error selecting audio device: %s", str(e))
        return None


def test_audio_recording():
    """
    Test audio recording functionality.
    This function runs a series of tests to verify that audio recording works correctly.
    """
    print("\nAudio Recorder Test")
    print("==================\n")
    
    test_config = {
        'audio': {
            'enabled': True,
            'sample_rate': 44100,
            'channels': 1,
            'format': 'paInt16',
            'chunk_size': 1024,
            'output_format': 'wav',
            'device_index': None
        }
    }
    
    # Step 1: List audio devices
    print("\nStep 1: Listing audio devices...")
    temp_recorder = AudioRecorder(test_config)
    devices, default_device_index = temp_recorder.list_devices()
    temp_recorder.cleanup()
    
    if not devices:
        print("No audio input devices found. Test failed.")
        return False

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


# Simple test function if this file is run directly
if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    
    test_audio_recording() 