#!/usr/bin/env python3

"""
Face Recognition Wrapper for Video Servo Interface

This module provides a wrapper around the video_servo_interface.py that:
1. Captures video frames from the Pixy camera as a continuous stream
2. Performs face recognition on those frames in real-time
3. Optionally tracks detected faces using the servo motors

Dependencies:
- OpenCV (cv2)
- dlib
- face_recognition
- numpy
"""

import sys
import os
import time
import threading
import logging
import numpy as np
import cv2
from contextlib import contextmanager
import queue

# Add the parent directory to the path to import from video_servo_interface
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.video_servo_interface import (
    pixy, suppress_pixy_output, bayer_to_rgb, 
    init_pixy_with_suppression, PID_Controller,
    PIXY_RCS_CENTER_POSITION, CONFIG, load_config
)

# Constants
FACE_DETECTION_INTERVAL = 0.1  # Seconds between face detection runs (for performance)
FACE_RECOGNITION_INTERVAL = 1.0  # Seconds between face recognition runs (more intensive)
KNOWN_FACES_DIR = "known_faces"  # Directory to store known face encodings
FACE_CONFIDENCE_THRESHOLD = 0.6  # Minimum confidence for face recognition

class FaceRecognitionWrapper:
    """
    Wrapper class that captures frames from Pixy camera and performs face recognition.
    """
    def __init__(self, enable_tracking=True, enable_recognition=True, known_faces_dir=KNOWN_FACES_DIR, force_mock=False):
        """
        Initialize the face recognition wrapper.
        
        Args:
            enable_tracking (bool): Whether to track faces using servo motors
            enable_recognition (bool): Whether to perform face recognition (vs. just detection)
            known_faces_dir (str): Directory containing known face images
            force_mock (bool): Force mock mode even if Pixy2 is available
        """
        # Load configuration
        load_config()
        
        # Initialize mock mode flag
        self.mock_mode = force_mock
        
        # Initialize Pixy2
        self.init_pixy()
        
        # Initialize frame dimensions (if not already set in init_pixy for mock mode)
        if not hasattr(self, 'frame_width') or not hasattr(self, 'frame_height'):
            with suppress_pixy_output():
                self.frame_width = pixy.get_raw_frame_width()
                self.frame_height = pixy.get_raw_frame_height()
        
        # Initialize frame buffer (only if not in mock mode)
        if not self.mock_mode:
            self.frame_buffer = pixy.RawFrame(self.frame_width * self.frame_height)
        
        # Initialize face recognition settings
        self.enable_tracking = enable_tracking and not self.mock_mode  # Disable tracking in mock mode
        self.enable_recognition = enable_recognition
        self.known_faces_dir = known_faces_dir
        self.known_face_encodings = []
        self.known_face_names = []
        
        # Initialize tracking
        if self.enable_tracking:
            self.pan_controller = PID_Controller(
                CONFIG.get('pid', {}).get('pan_p', 0.5),
                CONFIG.get('pid', {}).get('pan_i', 0.0),
                CONFIG.get('pid', {}).get('pan_d', 0.5),
                True  # is_pan
            )
            self.tilt_controller = PID_Controller(
                CONFIG.get('pid', {}).get('tilt_p', 0.5),
                CONFIG.get('pid', {}).get('tilt_i', 0.0),
                CONFIG.get('pid', {}).get('tilt_d', 0.5),
                False  # is_tilt
            )
            
            # Set initial positions
            self.current_pan = PIXY_RCS_CENTER_POSITION
            self.current_tilt = PIXY_RCS_CENTER_POSITION
            with suppress_pixy_output():
                pixy.set_servos(int(self.current_pan), int(self.current_tilt))
        
        # Threading and synchronization
        self.running = False
        self.frame_queue = queue.Queue(maxsize=1)  # Only keep the latest frame
        self.face_locations = []
        self.face_names = []
        self.last_detection_time = 0
        self.last_recognition_time = 0
        
        # Load known faces if recognition is enabled
        if self.enable_recognition:
            self.load_known_faces()
    
    def init_pixy(self):
        """Initialize the Pixy2 camera."""
        # If mock mode is forced, skip actual initialization
        if self.mock_mode:
            logging.info("Mock mode enabled - skipping Pixy2 initialization")
            self.frame_width = 320  # Default Pixy2 frame width
            self.frame_height = 200  # Default Pixy2 frame height
            return
            
        # Disable debug output
        pixy.set_debug(False)
        
        # Initialize Pixy2
        init_result = init_pixy_with_suppression()
        if init_result < 0:
            # If we can't initialize the Pixy2, log a warning and enable mock mode
            logging.warning(f"Failed to initialize Pixy2 (code: {init_result}). Enabling mock mode.")
            self.mock_mode = True
            self.frame_width = 320  # Default Pixy2 frame width
            self.frame_height = 200  # Default Pixy2 frame height
            return
        
        # Switch to video mode
        with suppress_pixy_output():
            prog_result = pixy.change_prog("video")
        if prog_result < 0:
            logging.warning(f"Failed to switch to video mode (code: {prog_result}). Enabling mock mode.")
            self.mock_mode = True
            return
        
        # Stop current program to allow raw frame capture
        with suppress_pixy_output():
            pixy.stop()
    
    def load_known_faces(self):
        """Load known faces from the specified directory."""
        if not os.path.exists(self.known_faces_dir):
            os.makedirs(self.known_faces_dir)
            logging.info(f"Created directory for known faces: {self.known_faces_dir}")
            return
        
        # Import face_recognition here to avoid dependency if not using recognition
        try:
            import face_recognition
            
            logging.info(f"Loading known faces from {self.known_faces_dir}")
            for filename in os.listdir(self.known_faces_dir):
                if filename.endswith(".jpg") or filename.endswith(".png"):
                    # Extract name from filename (without extension)
                    name = os.path.splitext(filename)[0]
                    
                    # Load image and compute face encoding
                    image_path = os.path.join(self.known_faces_dir, filename)
                    image = face_recognition.load_image_file(image_path)
                    
                    # Try to find a face in the image
                    face_encodings = face_recognition.face_encodings(image)
                    
                    if len(face_encodings) > 0:
                        # Use the first face found in the image
                        self.known_face_encodings.append(face_encodings[0])
                        self.known_face_names.append(name)
                        logging.info(f"Loaded face: {name}")
                    else:
                        logging.warning(f"No face found in {filename}")
            
            logging.info(f"Loaded {len(self.known_face_encodings)} known faces")
        except ImportError:
            logging.warning("face_recognition library not available. Running in detection-only mode.")
            self.enable_recognition = False
    
    def generate_mock_frame(self):
        """Generate a mock frame for testing without hardware."""
        # Create a black frame
        frame = np.zeros((self.frame_height, self.frame_width, 3), dtype=np.uint8)
        
        # Add some text
        cv2.putText(frame, "MOCK MODE", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(frame, "No Pixy2 camera detected", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
        cv2.putText(frame, "Press 'q' to quit", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
        
        # Add a fake face box occasionally for testing
        if time.time() % 5 < 2.5:  # Show face every 5 seconds for 2.5 seconds
            cv2.rectangle(frame, (120, 60), (200, 140), (0, 0, 255), 2)
            cv2.putText(frame, "Mock Face", (120, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        return frame
    
    def capture_frames(self):
        """Continuously capture frames from the Pixy camera."""
        while self.running:
            if self.mock_mode:
                # Generate a mock frame
                frame = self.generate_mock_frame()
                
                # Put the frame in the queue
                try:
                    # Clear the queue first
                    while not self.frame_queue.empty():
                        self.frame_queue.get_nowait()
                    # Then add the new frame
                    self.frame_queue.put(frame)
                except queue.Full:
                    pass
                
                # Sleep to simulate camera frame rate
                time.sleep(0.03)  # ~30 FPS
            else:
                # Get raw frame from Pixy2
                ret = -1
                with suppress_pixy_output():
                    ret = pixy.get_raw_frame(self.frame_buffer)
                
                if ret >= 0:
                    # Convert Bayer pattern to RGB
                    frame = bayer_to_rgb(self.frame_buffer, self.frame_width, self.frame_height)
                    
                    # Put the frame in the queue (replacing any existing frame)
                    try:
                        # Clear the queue first
                        while not self.frame_queue.empty():
                            self.frame_queue.get_nowait()
                        # Then add the new frame
                        self.frame_queue.put(frame)
                    except queue.Full:
                        # This shouldn't happen with a queue size of 1 and clearing first
                        pass
                
                # Small sleep to avoid maxing out CPU
                time.sleep(0.01)
    
    def process_frames(self):
        """Process frames for face detection and recognition."""
        # Import face_recognition here to avoid dependency if not using recognition
        try:
            import face_recognition
            face_recognition_available = True
        except ImportError:
            face_recognition_available = False
            if self.enable_recognition:
                logging.warning("face_recognition library not available. Running in detection-only mode.")
                self.enable_recognition = False
        
        while self.running:
            try:
                # Get the latest frame
                frame = self.frame_queue.get(timeout=0.1)
                
                current_time = time.time()
                
                # In mock mode with simulated face, we don't need to do actual detection
                if self.mock_mode:
                    # Just display the frame with the simulated face
                    cv2.imshow('Face Recognition', frame)
                    
                    # Exit on 'q' key press
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        self.running = False
                    continue
                
                # Perform face detection at regular intervals
                if current_time - self.last_detection_time >= FACE_DETECTION_INTERVAL and face_recognition_available:
                    # Resize frame for faster processing (optional)
                    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
                    
                    # Convert from BGR to RGB (face_recognition uses RGB)
                    rgb_small_frame = small_frame[:, :, ::-1]
                    
                    # Find face locations
                    self.face_locations = face_recognition.face_locations(rgb_small_frame)
                    
                    # Scale face locations back to original size
                    self.face_locations = [(top*4, right*4, bottom*4, left*4) 
                                          for top, right, bottom, left in self.face_locations]
                    
                    self.last_detection_time = current_time
                    
                    # If tracking is enabled, update servo positions
                    if self.enable_tracking and self.face_locations:
                        self.track_face(frame, self.face_locations[0])
                
                # Perform face recognition at less frequent intervals (it's more CPU intensive)
                if (self.enable_recognition and 
                    self.face_locations and 
                    current_time - self.last_recognition_time >= FACE_RECOGNITION_INTERVAL and
                    self.known_face_encodings and
                    face_recognition_available):
                    
                    # Convert from BGR to RGB
                    rgb_frame = frame[:, :, ::-1]
                    
                    # Get face encodings
                    face_encodings = face_recognition.face_encodings(rgb_frame, self.face_locations)
                    
                    # Reset face names
                    self.face_names = []
                    
                    # Match faces to known faces
                    for face_encoding in face_encodings:
                        # Compare with known faces
                        matches = face_recognition.compare_faces(
                            self.known_face_encodings, face_encoding
                        )
                        name = "Unknown"
                        
                        # Use the known face with the smallest distance to the new face
                        face_distances = face_recognition.face_distance(
                            self.known_face_encodings, face_encoding
                        )
                        if len(face_distances) > 0:
                            best_match_index = np.argmin(face_distances)
                            if matches[best_match_index] and face_distances[best_match_index] < FACE_CONFIDENCE_THRESHOLD:
                                name = self.known_face_names[best_match_index]
                        
                        self.face_names.append(name)
                    
                    self.last_recognition_time = current_time
                
                # Draw face boxes and labels on the frame
                self.draw_faces(frame)
                
                # Display the frame
                cv2.imshow('Face Recognition', frame)
                
                # Exit on 'q' key press
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    self.running = False
            
            except queue.Empty:
                # No frame available, just continue
                pass
            except Exception as e:
                logging.error(f"Error processing frame: {str(e)}")
    
    def draw_faces(self, frame):
        """Draw face boxes and labels on the frame."""
        for i, (top, right, bottom, left) in enumerate(self.face_locations):
            # Draw a box around the face
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
            
            # Draw a label with the name below the face
            if self.enable_recognition and i < len(self.face_names):
                name = self.face_names[i]
                cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)
                cv2.putText(frame, name, (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 1)
    
    def track_face(self, frame, face_location):
        """Track a face using the servo motors."""
        # Skip tracking in mock mode
        if self.mock_mode:
            return
            
        top, right, bottom, left = face_location
        
        # Calculate center of the face
        face_center_x = (left + right) // 2
        face_center_y = (top + bottom) // 2
        
        # Calculate error from center of frame
        error_x = self.frame_width // 2 - face_center_x
        error_y = self.frame_height // 2 - face_center_y
        
        # Update PID controllers
        pan_update = self.pan_controller.update(error_x)
        tilt_update = self.tilt_controller.update(error_y)
        
        # Update servo positions
        self.current_pan += pan_update
        self.current_tilt += tilt_update
        
        # Ensure values are within valid range
        self.current_pan = max(0, min(1000, self.current_pan))
        self.current_tilt = max(0, min(1000, self.current_tilt))
        
        # Set servo positions
        with suppress_pixy_output():
            pixy.set_servos(int(self.current_pan), int(self.current_tilt))
    
    def add_face(self, name, frame=None):
        """
        Add a new face to the known faces.
        
        Args:
            name (str): Name to associate with the face
            frame (numpy.ndarray, optional): Frame containing the face to add.
                If None, the current frame will be used.
        
        Returns:
            bool: True if face was added successfully, False otherwise
        """
        if not self.enable_recognition:
            logging.warning("Face recognition is disabled")
            return False
        
        # Import face_recognition here to avoid dependency if not using recognition
        try:
            import face_recognition
        except ImportError:
            logging.error("face_recognition library not available. Cannot add face.")
            return False
        
        # Ensure the directory exists
        if not os.path.exists(self.known_faces_dir):
            os.makedirs(self.known_faces_dir)
        
        try:
            # Get the frame to use
            if frame is None:
                try:
                    frame = self.frame_queue.get(timeout=0.5)
                except queue.Empty:
                    logging.error("No frame available to add face")
                    return False
            
            # In mock mode, we can't add real faces
            if self.mock_mode:
                logging.warning("Cannot add real faces in mock mode")
                # Save the mock frame anyway for demonstration
                face_filename = os.path.join(self.known_faces_dir, f"{name}.jpg")
                cv2.imwrite(face_filename, frame)
                logging.info(f"Saved mock face image as: {name}")
                return True
            
            # Convert from BGR to RGB
            rgb_frame = frame[:, :, ::-1]
            
            # Find faces in the frame
            face_locations = face_recognition.face_locations(rgb_frame)
            
            if not face_locations:
                logging.warning("No face detected in the frame")
                return False
            
            # Use the first face found
            face_location = face_locations[0]
            top, right, bottom, left = face_location
            
            # Compute face encoding
            face_encodings = face_recognition.face_encodings(rgb_frame, [face_location])
            
            if not face_encodings:
                logging.warning("Could not compute face encoding")
                return False
            
            face_encoding = face_encodings[0]
            
            # Add to known faces
            self.known_face_encodings.append(face_encoding)
            self.known_face_names.append(name)
            
            # Save the face image
            face_image = frame[top:bottom, left:right]
            face_filename = os.path.join(self.known_faces_dir, f"{name}.jpg")
            cv2.imwrite(face_filename, face_image)
            
            logging.info(f"Added new face: {name}")
            return True
        
        except Exception as e:
            logging.error(f"Error adding face: {str(e)}")
            return False
    
    def start(self):
        """Start the face recognition wrapper."""
        if self.running:
            logging.warning("Face recognition wrapper is already running")
            return
        
        self.running = True
        
        # Start frame capture thread
        self.capture_thread = threading.Thread(target=self.capture_frames)
        self.capture_thread.daemon = True
        self.capture_thread.start()
        
        # Start frame processing thread
        self.processing_thread = threading.Thread(target=self.process_frames)
        self.processing_thread.daemon = True
        self.processing_thread.start()
        
        logging.info("Face recognition wrapper started")
    
    def stop(self):
        """Stop the face recognition wrapper."""
        self.running = False
        
        # Wait for threads to finish
        if hasattr(self, 'capture_thread') and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=1.0)
        
        if hasattr(self, 'processing_thread') and self.processing_thread.is_alive():
            self.processing_thread.join(timeout=1.0)
        
        # Close all OpenCV windows
        cv2.destroyAllWindows()
        
        logging.info("Face recognition wrapper stopped")


def main():
    """Main function to run the face recognition wrapper."""
    import argparse
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Face Recognition Wrapper for Pixy Camera')
    parser.add_argument('--no-tracking', dest='tracking', action='store_false',
                        help='Disable face tracking with servos')
    parser.add_argument('--no-recognition', dest='recognition', action='store_false',
                        help='Disable face recognition (detection only)')
    parser.add_argument('--known-faces-dir', type=str, default=KNOWN_FACES_DIR,
                        help=f'Directory for known faces (default: {KNOWN_FACES_DIR})')
    parser.add_argument('--add-face', type=str, default=None,
                        help='Add a new face with the specified name and exit')
    parser.add_argument('--mock', action='store_true',
                        help='Force mock mode (for testing without Pixy2 hardware)')
    parser.set_defaults(tracking=True, recognition=True, mock=False)
    
    args = parser.parse_args()
    
    try:
        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        
        if args.mock:
            logging.info("Starting in mock mode (no Pixy2 hardware required)")
        
        # Create face recognition wrapper
        wrapper = FaceRecognitionWrapper(
            enable_tracking=args.tracking,
            enable_recognition=args.recognition,
            known_faces_dir=args.known_faces_dir,
            force_mock=args.mock
        )
        
        # If adding a face
        if args.add_face:
            logging.info(f"Adding new face: {args.add_face}")
            wrapper.start()
            
            # Wait a bit to get some frames
            time.sleep(2)
            
            # Add the face
            success = wrapper.add_face(args.add_face)
            
            # Stop the wrapper
            wrapper.stop()
            
            if success:
                logging.info(f"Successfully added face: {args.add_face}")
                return 0
            else:
                logging.error(f"Failed to add face: {args.add_face}")
                return 1
        
        # Start the wrapper
        wrapper.start()
        
        # Keep running until interrupted
        try:
            while wrapper.running:
                time.sleep(0.1)
        except KeyboardInterrupt:
            logging.info("Interrupted by user")
        
        # Stop the wrapper
        wrapper.stop()
        
        return 0
    
    except Exception as e:
        logging.error(f"Error: {str(e)}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
