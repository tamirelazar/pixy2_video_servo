import cv2
import numpy as np
from typing import Optional, Tuple, List
import logging
import time
import os
import tempfile

logger = logging.getLogger(__name__)

class FaceTracker:
    def __init__(self, config: dict, servo_interface=None):
        """Initialize the face tracker with configuration parameters."""
        self.logger = logging.getLogger(f"{__name__}.FaceTracker")
        
        # Load the primary cascade classifier and alternatives for challenging conditions
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.alt_face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt.xml')
        # Add alt2 face cascade which worked better in our tests
        self.alt2_face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')
        # Add profile face cascade which worked better for tilted faces
        self.profile_face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')
        
        # Store servo interface for tracking
        self.servo_interface = servo_interface
        
        # Get config values with defaults
        self.frame_width = config.get('camera_width', 320)
        self.frame_height = config.get('camera_height', 240)
        self.frame_center = (self.frame_width // 2, self.frame_height // 2)
        
        face_config = config.get('face_tracking', {})
        self.min_face_size = face_config.get('min_face_size', 30)  # Updated to 30px based on test results
        # Increased from 0.5 to 0.8 for more responsive tracking
        self.tracking_gain = face_config.get('tracking_gain', 0.8)
        self.max_pan_angle = face_config.get('max_pan_angle', 90)
        self.max_tilt_angle = face_config.get('max_tilt_angle', 60)
        
        # Face detection parameters (optimized based on testing with problematic images)
        self.detection_scale_factor = face_config.get('detection_scale_factor', 1.05)  # Updated to 1.05 based on test results
        self.detection_min_neighbors = face_config.get('detection_min_neighbors', 1)   # Kept at 1 to be permissive
        self.use_alt_cascade = face_config.get('use_alt_cascade', True)
        self.use_profile_cascade = face_config.get('use_profile_cascade', True)  # Ensure profile cascade is enabled
        
        # Add flag for enhanced detection in challenging conditions
        self.enhanced_detection = face_config.get('enhanced_detection', True)
        self.last_detection_method = 'default'  # Track which method last succeeded
        
        self.tracking_enabled = False
        self.last_face_center: Optional[Tuple[int, int]] = None
        self.last_detection_time = 0
        self.consecutive_failures = 0

        self.logger.info("Initializing FaceTracker with config:")
        self.logger.info(f" - Frame size: {self.frame_width}x{self.frame_height}")
        self.logger.info(f" - Min face size: {self.min_face_size}px")
        self.logger.info(f" - Detection params: scale={self.detection_scale_factor}, neighbors={self.detection_min_neighbors}")
        self.logger.info(f" - Enhanced detection: {self.enhanced_detection}")
        self.logger.info(f" - Use profile cascade: {self.use_profile_cascade}")
        self.logger.info(f" - Tracking gain: {self.tracking_gain}")

        # Add debug logging for tracking enable/disable
        self.logger.debug(f"Face tracking initialized with config: {face_config}")
        self.logger.debug(f"Max pan/tilt angles: {self.max_pan_angle}/{self.max_tilt_angle}")

    def test_image_write_capability(self):
        """Test if OpenCV can write images in various formats and determine the best format to use."""
        self.logger.info("Testing OpenCV image write capability...")
        # Create a simple test image
        test_img = np.zeros((100, 100, 3), dtype=np.uint8)
        test_img[40:60, 40:60] = (0, 0, 255)  # Add a red square for testing
        
        formats_to_test = [
            ('.jpg', 'JPEG'),
            ('.png', 'PNG'),
            ('.bmp', 'BMP'),
        ]
        
        results = {}
        best_format = None
        best_score = -1
        
        for ext, name in formats_to_test:
            try:
                # Create a temporary file for testing
                with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as temp:
                    temp_path = temp.name
                
                # Try to write the test image
                write_success = cv2.imwrite(temp_path, test_img)
                
                # Check if file exists and has size
                if os.path.exists(temp_path):
                    file_size = os.path.getsize(temp_path)
                    can_read = cv2.imread(temp_path) is not None
                    score = 3 if (write_success and can_read and file_size > 0) else 0
                    score = score - (file_size / 10000)  # Smaller size is better
                    
                    results[ext] = {
                        'success': write_success,
                        'size': file_size,
                        'can_read': can_read,
                        'score': score
                    }
                    
                    self.logger.info(f"Test {name}: Write={write_success}, Size={file_size}, Read={can_read}")
                    
                    # Determine if this is the best format
                    if score > best_score:
                        best_score = score
                        best_format = ext
                    
                    # Clean up
                    try:
                        os.unlink(temp_path)
                    except:
                        pass
                else:
                    results[ext] = {
                        'success': False,
                        'size': 0,
                        'can_read': False,
                        'score': 0
                    }
                    self.logger.warning(f"Test {name}: Failed to create file")
            except Exception as e:
                self.logger.error(f"Error testing {name} format: {str(e)}")
                results[ext] = {
                    'success': False,
                    'size': 0,
                    'can_read': False,
                    'score': 0,
                    'error': str(e)
                }
        
        # Log the best format
        if best_format:
            self.logger.info(f"Best image format for this system: {best_format} (Score: {best_score:.2f})")
            print(f"Selected {best_format} as best image format for visualizations")
        else:
            self.logger.warning("No suitable image format found, defaulting to PNG")
            best_format = '.png'
            print("No suitable image format found, defaulting to PNG")
        
        return best_format, results

    def detect_faces(self, frame) -> List[Tuple[int, int, int, int]]:
        """Detect faces in the frame using Haar cascade classifier with optimized parameters."""
        try:
            if frame is None:
                self.logger.warning("Received null frame for face detection")
                return []
            
            # Add frame validation
            if len(frame.shape) != 3 or frame.shape[2] != 3:
                self.logger.error(f"Invalid frame format: {frame.shape if frame is not None else 'None'}")
                return []
            
            # Convert to grayscale for face detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Set minimum size based on configured parameter
            min_size = (self.min_face_size, self.min_face_size)
            faces = []
            
            # Try with profile face cascade first if enabled
            if self.use_profile_cascade:
                faces = self.profile_face_cascade.detectMultiScale(
                    gray,
                    scaleFactor=self.detection_scale_factor,
                    minNeighbors=self.detection_min_neighbors,
                    minSize=min_size,
                    flags=cv2.CASCADE_SCALE_IMAGE
                )
                
                # Convert to list of tuples if it's a numpy array
                if isinstance(faces, np.ndarray) and faces.size > 0:
                    faces = [tuple(face) for face in faces]
                    self.logger.debug(f"Profile cascade detected {len(faces)} faces")
                    self.last_detection_method = 'profile'
                    self.consecutive_failures = 0
                    return faces
                elif isinstance(faces, np.ndarray) and faces.size == 0:
                    # Empty numpy array, convert to empty list
                    faces = []
            
            # If profile detection failed, try alt2 cascade which performed well in tests
            if len(faces) == 0:
                faces = self.alt2_face_cascade.detectMultiScale(
                    gray,
                    scaleFactor=self.detection_scale_factor,
                    minNeighbors=self.detection_min_neighbors,
                    minSize=min_size,
                    flags=cv2.CASCADE_SCALE_IMAGE
                )
                
                # Convert to list of tuples if it's a numpy array
                if isinstance(faces, np.ndarray) and faces.size > 0:
                    faces = [tuple(face) for face in faces]
                    self.logger.debug(f"Alt2 cascade detected {len(faces)} faces")
                    self.last_detection_method = 'alt2'
                    self.consecutive_failures = 0
                    return faces
                elif isinstance(faces, np.ndarray) and faces.size == 0:
                    # Empty numpy array, convert to empty list
                    faces = []
            
            # If alt2 detection failed, try standard detection
            if len(faces) == 0:
                faces = self.face_cascade.detectMultiScale(
                    gray,
                    scaleFactor=self.detection_scale_factor,
                    minNeighbors=self.detection_min_neighbors,
                    minSize=min_size,
                    flags=cv2.CASCADE_SCALE_IMAGE
                )
                
                # Convert to list of tuples if it's a numpy array
                if isinstance(faces, np.ndarray) and faces.size > 0:
                    faces = [tuple(face) for face in faces]
                    self.logger.debug(f"Standard cascade detected {len(faces)} faces")
                    self.last_detection_method = 'default'
                    self.consecutive_failures = 0
                    return faces
                elif isinstance(faces, np.ndarray) and faces.size == 0:
                    # Empty numpy array, convert to empty list
                    faces = []
            
            # If no faces found with standard detection and enhanced detection is enabled,
            # try more aggressive parameters or alternate cascade
            if len(faces) == 0 and self.enhanced_detection:
                self.logger.debug("Standard detection failed, trying enhanced detection methods")
                self.consecutive_failures += 1
                
                # Try the alt2 cascade first (based on our test results)
                self.logger.debug("Trying alt2 cascade with optimized parameters")
                alt2_faces = self.alt2_face_cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.05,  # Based on our test results
                    minNeighbors=1,    # Keep permissive
                    minSize=(30, 30),  # Optimal from our testing
                    flags=cv2.CASCADE_SCALE_IMAGE
                )
                
                # Convert to list of tuples if it's a numpy array
                if isinstance(alt2_faces, np.ndarray) and alt2_faces.size > 0:
                    alt2_faces = [tuple(face) for face in alt2_faces]
                    self.logger.debug(f"Alt2 cascade detection successful, found {len(alt2_faces)} faces")
                    self.last_detection_method = 'alt2'
                    self.consecutive_failures = 0
                    return alt2_faces
                elif isinstance(alt2_faces, np.ndarray) and alt2_faces.size == 0:
                    # Empty numpy array, convert to empty list
                    alt2_faces = []
                
                # Try with alternative cascade if alt2 failed
                if self.use_alt_cascade:
                    self.logger.debug("Trying alt cascade with optimized parameters")
                    alt_faces = self.alt_face_cascade.detectMultiScale(
                        gray,
                        scaleFactor=1.03,  # More fine-grained scanning
                        minNeighbors=1,    # Less strict grouping
                        minSize=(self.min_face_size, self.min_face_size),
                        flags=cv2.CASCADE_SCALE_IMAGE
                    )
                    
                    # Convert to list of tuples if it's a numpy array
                    if isinstance(alt_faces, np.ndarray) and alt_faces.size > 0:
                        alt_faces = [tuple(face) for face in alt_faces]
                        self.logger.debug(f"Alt cascade detection successful, found {len(alt_faces)} faces")
                        self.last_detection_method = 'alt'
                        self.consecutive_failures = 0
                        return alt_faces
                    elif isinstance(alt_faces, np.ndarray) and alt_faces.size == 0:
                        # Empty numpy array, convert to empty list
                        alt_faces = []
            
            # For real-time usage, if multiple faces are detected, choose the largest one
            if len(faces) > 1:
                # Find the largest face by area
                largest_face = max(faces, key=lambda face: face[2] * face[3])
                self.logger.debug(f"Multiple faces detected ({len(faces)}), selecting largest")
                faces = [largest_face]  # Convert to list with single tuple
            
            self.logger.debug(f"Detected {len(faces)} faces in {frame.shape} frame using {self.last_detection_method} method")
            return faces
            
        except Exception as e:
            self.logger.error(f"Critical face detection error: {str(e)}", exc_info=True)
            # Return empty list to indicate no faces detected
            return []

    def get_largest_face_center(self, faces: List[Tuple[int, int, int, int]]) -> Optional[Tuple[int, int]]:
        """Get the center coordinates of the largest detected face."""
        if len(faces) == 0:
            self.logger.debug("No faces detected")
            return None
            
        # Find the largest face by area (width * height)
        largest_face = max(faces, key=lambda face: face[2] * face[3])
        x, y, w, h = largest_face
        
        # Calculate center of the face
        center_x = x + w // 2
        center_y = y + h // 2
        
        self.last_face_center = (center_x, center_y)
        self.logger.debug(f"Largest face center: {self.last_face_center}")
        return self.last_face_center

    def calculate_tracking_error(self, face_center: Optional[Tuple[int, int]]) -> Tuple[float, float]:
        """Calculate the normalized error for pan and tilt servos."""
        if face_center is None:
            self.logger.debug("No face center for error calculation")
            return 0.0, 0.0
            
        # Calculate error from center of frame
        x_error = (face_center[0] - self.frame_center[0]) / (self.frame_width / 2)
        y_error = (face_center[1] - self.frame_center[1]) / (self.frame_height / 2)
        
        # Apply tracking gain and clamp values
        # Increased tracking gain multiplication for more aggressive correction
        x_error = max(min(x_error * self.tracking_gain * 1.5, 1.0), -1.0)
        y_error = max(min(y_error * self.tracking_gain * 1.5, 1.0), -1.0)
        
        self.logger.debug(f"Normalized errors - X: {x_error:.2f}, Y: {y_error:.2f}")  # More detailed error logging
        return -x_error, -y_error  # Invert errors for correct servo direction

    def update_tracking(self, error_x: float, error_y: float) -> Tuple[float, float]:
        """
        Update servo positions based on tracking errors.
        Returns the pan and tilt adjustment values.
        
        Args:
            error_x: The horizontal error from the center (positive = right, negative = left)
            error_y: The vertical error from the center (positive = down, negative = up)
        """
        if not self.tracking_enabled:
            self.logger.debug("Tracking is disabled, ignoring update request")
            return 0.0, 0.0
            
        try:
            # Calculate normalized error (-1 to 1)
            frame_half_width = self.frame_width / 2
            frame_half_height = self.frame_height / 2
            
            norm_error_x = max(min(error_x / frame_half_width, 1.0), -1.0) 
            norm_error_y = max(min(error_y / frame_half_height, 1.0), -1.0)
            
            # Skip if error is very small (prevents unnecessary micro-adjustments)
            # Reduced from 0.01 to 0.005 to be more sensitive to small errors
            if abs(norm_error_x) < 0.005 and abs(norm_error_y) < 0.005:
                self.logger.debug(f"Error too small, skipping adjustment. Error: ({error_x}, {error_y})")
                return 0.0, 0.0
            
            # Apply tracking gain and invert for correct servo direction
            # Increased from 0.8 to 1.5 for more responsive movement
            tracking_gain = 1.5  # Higher for more responsive movement
            # Note: We invert the error for correct servo movement direction
            # For pan: positive error (brightness to the right) should decrease pan value (move camera right)
            # For tilt: positive error (brightness below center) should increase tilt value (move camera down)
            pan_adjustment = -norm_error_x * tracking_gain * 100  # Scale to reasonable range
            tilt_adjustment = norm_error_y * tracking_gain * 100  # Scale to reasonable range
            
            # Log the servo adjustments
            self.logger.debug(f"Face tracking adjustments - Pan: {pan_adjustment:.2f}, Tilt: {tilt_adjustment:.2f}")
            
            return pan_adjustment, tilt_adjustment
            
        except Exception as e:
            self.logger.error(f"Error updating tracking: {str(e)}", exc_info=True)
            return 0.0, 0.0  # Return no adjustment in case of error

    def test_servo_movement(self):
        """Test function to verify servo control is working"""
        try:
            # Import pixy directly to control servos
            import pixy
            import time
            from video_servo_interface import PIXY_RCS_CENTER_POSITION
            
            print("Testing servo movement...")
            center_pos = PIXY_RCS_CENTER_POSITION
            
            # Get current positions to return to later
            current_pan = center_pos
            current_tilt = center_pos
            
            # Test pan movement: left
            print("Testing pan movement: left")
            test_pan = center_pos - 100
            pixy.set_servos(int(test_pan), int(current_tilt))
            time.sleep(1)
            
            # Test pan movement: right
            print("Testing pan movement: right")
            test_pan = center_pos + 100
            pixy.set_servos(int(test_pan), int(current_tilt))
            time.sleep(1)
            
            # Test tilt movement: up
            print("Testing tilt movement: up")
            test_tilt = center_pos - 100
            pixy.set_servos(int(center_pos), int(test_tilt))
            time.sleep(1)
            
            # Test tilt movement: down
            print("Testing tilt movement: down")
            test_tilt = center_pos + 100
            pixy.set_servos(int(center_pos), int(test_tilt))
            time.sleep(1)
            
            # Return to center position
            print("Returning to center position")
            pixy.set_servos(int(center_pos), int(center_pos))
            
            print("Servo test complete")
            return True
        except Exception as e:
            print(f"Error during servo test: {str(e)}")
            import traceback
            traceback.print_exc()
            return False 
            
    def find_brightest_area(self, frame):
        """Find the brightest area in the frame."""
        try:
            if frame is None:
                self.logger.warning("Received null frame for brightness detection")
                return None
                
            # Create a copy of the frame for visualization
            debug_frame = frame.copy() if len(frame.shape) == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                
            # Convert frame to grayscale if it's a color image
            if len(frame.shape) == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame
                
            # Apply Gaussian blur to reduce noise
            blurred = cv2.GaussianBlur(gray, (21, 21), 0)
            
            # Apply thresholding to identify the brightest areas (top 10%)
            _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Alternative approach: Use adaptive thresholding
            # Find the average brightness
            avg_brightness = np.mean(blurred)
            # Set threshold at 1.5x the average brightness (adjust as needed)
            threshold = min(255, avg_brightness * 1.5)
            _, mask = cv2.threshold(blurred, threshold, 255, cv2.THRESH_BINARY)
            
            # Check if we found any bright areas
            if cv2.countNonZero(mask) < 10:  # At least 10 pixels
                # If no significant bright areas, fall back to finding max point
                (min_val, max_val, min_loc, max_loc) = cv2.minMaxLoc(blurred)
                
                # Draw the brightest point on the debug frame
                cv2.circle(debug_frame, max_loc, 10, (0, 0, 255), 2)
                cv2.putText(debug_frame, f"Brightness: {max_val}", 
                           (max_loc[0] + 15, max_loc[1]), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                
                self.logger.debug(f"Using max point detection. Brightest at {max_loc} with value {max_val}")
                
                # Save a debug image if in debug mode
                cv2.imwrite("brightest_point_debug.jpg", debug_frame)
                
                return max_loc
            
            # Find contours of bright areas
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                # If no contours are found, fall back to the original method
                (min_val, max_val, min_loc, max_loc) = cv2.minMaxLoc(blurred)
                
                # Draw the brightest point on the debug frame
                cv2.circle(debug_frame, max_loc, 10, (0, 0, 255), 2)
                
                self.logger.debug(f"No contours found. Using max point: {max_loc}")
                
                # Save a debug image
                cv2.imwrite("brightest_point_fallback.jpg", debug_frame)
                
                return max_loc
                
            # Find the largest bright area
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Get the center of the contour using moments
            M = cv2.moments(largest_contour)
            if M["m00"] > 0:
                # Calculate center using moments
                center_x = int(M["m10"] / M["m00"])
                center_y = int(M["m01"] / M["m00"])
                center = (center_x, center_y)
                
                # Draw the contour and its center on the debug frame
                cv2.drawContours(debug_frame, [largest_contour], 0, (0, 255, 0), 2)
                cv2.circle(debug_frame, center, 10, (255, 0, 0), -1)
                
                area = cv2.contourArea(largest_contour)
                cv2.putText(debug_frame, f"Area: {area:.1f} px", 
                           (center_x + 15, center_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
                
                self.logger.debug(f"Brightest area center detected at {center} with area {area:.1f}")
                
                # Save the debug image
                cv2.imwrite("brightest_area_debug.jpg", debug_frame)
                
                return center
            else:
                # Fallback to the original method
                (min_val, max_val, min_loc, max_loc) = cv2.minMaxLoc(blurred)
                
                # Draw the brightest point on the debug frame
                cv2.circle(debug_frame, max_loc, 10, (0, 0, 255), 2)
                
                self.logger.debug(f"Invalid moment. Using max point: {max_loc}")
                
                # Save a debug image
                cv2.imwrite("brightest_point_moments_fallback.jpg", debug_frame)
                
                return max_loc
                
        except Exception as e:
            self.logger.error(f"Error finding brightest area: {str(e)}", exc_info=True)
            return None
    
    def test_cv_servo_control(self, terminal=None):
        """Test function to control servos based on the brightest area in the frame.
        
        Args:
            terminal: The terminal handler object with access to current_frame
        """
        try:
            # Import pixy directly to control servos
            import pixy
            import time
            from video_servo_interface import PIXY_RCS_CENTER_POSITION
            
            print("Testing CV-based servo control (brightest area tracking)...")
            center_pos = PIXY_RCS_CENTER_POSITION
            
            # Check if we have access to the terminal
            if terminal is None:
                print("Error: Missing terminal parameter. Terminal object is required.")
                return False
                
            # Wait for frames to become available (up to 5 seconds)
            frame_available = False
            timeout = time.time() + 5  # 5-second timeout
            
            print("Waiting for camera frames to become available...")
            while time.time() < timeout:
                # First check if the terminal has the current_frame attribute
                if not hasattr(terminal, 'current_frame'):
                    print("Warning: Terminal does not have current_frame attribute. Waiting...")
                    time.sleep(0.5)
                    continue
                    
                # Now check if a frame is available
                if terminal.current_frame is not None:
                    print("Frame available! Starting tracking test.")
                    frame_available = True
                    break
                    
                print("Waiting for frames...")
                time.sleep(0.5)
                
            if not frame_available:
                print("Error: No frames available after timeout. Check camera capture.")
                return False
                
            # Test duration parameters
            test_duration = 20  # seconds
            update_interval = 0.05  # seconds
            end_time = time.time() + test_duration
            
            # Start at center position
            current_pan = center_pos
            current_tilt = center_pos
            pixy.set_servos(int(current_pan), int(current_tilt))
            print(f"Initial servo positions set to center: pan={current_pan}, tilt={current_tilt}")
            
            print(f"Running brightest area tracking test for {test_duration} seconds...")
            
            # Save a few frames for debugging
            frame_count = 0
            frame_processed_count = 0
            saved_frames = 0
            
            # For tracking errors and issues
            consecutive_failures = 0
            last_frame_hash = None
            last_brightness_check = time.time()
            
            # Create a directory for debug frames
            debug_dir = "debug_frames"
            visual_dir = "visual_tracking"
            try:
                for directory in [debug_dir, visual_dir]:
                    if not os.path.exists(directory):
                        os.makedirs(directory, exist_ok=True)
                        print(f"Created directory: {directory}")
                    else:
                        # Verify the directory is writable
                        test_file = os.path.join(directory, "test_write_access.tmp")
                        try:
                            with open(test_file, 'w') as f:
                                f.write("test")
                            os.remove(test_file)
                            print(f"Directory {directory} is writable")
                        except Exception as e:
                            print(f"WARNING: Directory {directory} is not writable: {e}")
                
                # Save initial frame for debugging
                if terminal.current_frame is not None:
                    test_path = f"{debug_dir}/initial_frame.jpg"
                    cv2.imwrite(test_path, terminal.current_frame)
                    print(f"Initial frame saved to {test_path}")
                    if not os.path.exists(test_path):
                        print(f"WARNING: Failed to save initial frame - file doesn't exist after write")
            except Exception as e:
                print(f"Error creating/verifying directories: {str(e)}")
                import traceback
                traceback.print_exc()
            
            # Test random movements to ensure servos are responsive
            print("Testing servo responsiveness...")
            test_positions = [
                (center_pos + 100, center_pos),  # Right
                (center_pos, center_pos + 100),  # Down
                (center_pos - 100, center_pos),  # Left 
                (center_pos, center_pos - 100),  # Up
                (center_pos, center_pos)         # Center
            ]
            
            for i, (pan, tilt) in enumerate(test_positions):
                print(f"Moving to test position {i+1}: pan={int(pan)}, tilt={int(tilt)}")
                pixy.set_servos(int(pan), int(tilt))
                time.sleep(0.3)  # Wait for servo movement
                
                # Capture frame at this position if available
                if terminal.current_frame is not None:
                    cv2.imwrite(f"{debug_dir}/test_pos_{i+1}.jpg", terminal.current_frame)
            
            # Reset to center
            pixy.set_servos(int(center_pos), int(center_pos))
            print("Servo test complete. Starting tracking...")
            time.sleep(1)  # Give camera time to update
            
            # Create tracking history for visualization
            tracking_history = []
            max_history_points = 30  # Number of previous positions to show in tracking history
            
            # Initialize placeholders for composite images - actual dimensions will be set from first frame
            composite_image = None
            brightness_map = None
            
            # Test image write capability to determine best format
            best_image_format, format_test_results = self.test_image_write_capability()
            # Use for saving frames
            visual_file_ext = best_image_format
            
            while time.time() < end_time:
                # Get the current frame
                frame = None
                try:
                    # Make a copy to prevent threading issues
                    if terminal.current_frame is not None:
                        frame = terminal.current_frame.copy()
                except Exception as e:
                    print(f"Error copying frame: {str(e)}")
                    time.sleep(0.1)
                    continue
                
                if frame is None:
                    print("Warning: No frame available, waiting...")
                    time.sleep(0.1)
                    consecutive_failures += 1
                    
                    # If we haven't seen a valid frame for a while, try forcing servo movement
                    if consecutive_failures > 10 and consecutive_failures % 10 == 0:
                        test_pan = center_pos + (50 * (consecutive_failures % 4 - 1))
                        test_tilt = center_pos + (50 * ((consecutive_failures // 4) % 4 - 1))
                        print(f"Testing servo responsiveness with pan={int(test_pan)}, tilt={int(test_tilt)}...")
                        pixy.set_servos(int(test_pan), int(test_tilt))
                        time.sleep(0.2)
                    continue
                
                frame_count += 1
                
                # Check frame for major changes every 0.5 seconds to avoid too many hash calculations
                current_time = time.time()
                if current_time - last_brightness_check > 0.5:
                    # Sample a few pixels for quick brightness check
                    h, w = frame.shape[:2]
                    sample_points = [
                        (w//4, h//4),
                        (3*w//4, h//4),
                        (w//4, 3*h//4),
                        (3*w//4, 3*h//4),
                        (w//2, h//2)
                    ]
                    
                    brightness_values = [int(np.mean(frame[y, x])) for x, y in sample_points]
                    brightness_fingerprint = "-".join([str(b) for b in brightness_values])
                    
                    if last_frame_hash == brightness_fingerprint:
                        # If we detect the same frame multiple times, save it for debugging
                        if consecutive_failures % 10 == 0:
                            cv2.imwrite(f"{debug_dir}/static_frame_{consecutive_failures}.jpg", frame)
                            print(f"Warning: Frame appears unchanged! Saving debug image.")
                        
                        consecutive_failures += 1
                        time.sleep(0.1)
                        continue
                    
                    last_frame_hash = brightness_fingerprint
                    last_brightness_check = current_time
                    consecutive_failures = 0
                
                # Create a copy for visualization
                display_frame = frame.copy()
                
                # Draw crosshair at center of frame for reference
                h, w = frame.shape[:2]
                frame_center_x = w // 2
                frame_center_y = h // 2
                cv2.line(display_frame, (frame_center_x - 20, frame_center_y), 
                        (frame_center_x + 20, frame_center_y), (0, 255, 0), 2)
                cv2.line(display_frame, (frame_center_x, frame_center_y - 20), 
                        (frame_center_x, frame_center_y + 20), (0, 255, 0), 2)
                
                # Find the brightest point in the frame
                brightest_point = self.find_brightest_area(frame)
                
                if brightest_point is None:
                    print("Warning: Could not detect brightest point, continuing...")
                    time.sleep(0.1)
                    continue
                
                # Add point to tracking history
                tracking_history.append(brightest_point)
                # Keep history to a manageable size
                if len(tracking_history) > max_history_points:
                    tracking_history = tracking_history[-max_history_points:]
                
                # Create a brightness visualization frame
                # First, convert frame to grayscale if it's not already
                if len(frame.shape) == 3:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                else:
                    gray = frame
                
                # Initialize brightness map if needed (using actual frame dimensions)
                if brightness_map is None:
                    brightness_map = np.zeros(gray.shape, dtype=np.uint8)
                    print(f"Initialized brightness map with dimensions: {brightness_map.shape}")
                
                # Enhance brightness for visibility
                _, bright_viz = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
                bright_viz_color = cv2.cvtColor(bright_viz, cv2.COLOR_GRAY2BGR)
                
                # Update brightness map with a moving average
                brightness_map = (brightness_map * 0.7).astype(np.uint8)
                # Add new bright areas to the map
                # Fix: Ensure both arrays have the same type and shape before adding
                bright_contribution = (bright_viz * 0.3).astype(np.uint8)
                # Make sure shapes match
                if brightness_map.shape != bright_contribution.shape:
                    # Resize if needed
                    bright_contribution = cv2.resize(bright_contribution, 
                                                    (brightness_map.shape[1], brightness_map.shape[0]))
                
                brightness_map = cv2.add(brightness_map, bright_contribution)
                brightness_map_color = cv2.applyColorMap(brightness_map, cv2.COLORMAP_JET)
                
                # Save frames more frequently for better visualization (every frame for first 50, then every 5th)
                should_save = (frame_count <= 50) or (frame_count % 5 == 0)
                
                # Create a visual tracking frame with tracking history
                visual_frame = display_frame.copy()
                
                # Draw tracking path (history points with fading intensity)
                for i, point in enumerate(tracking_history):
                    # Calculate color intensity based on age (newer = brighter)
                    intensity = int(255 * (i + 1) / len(tracking_history))
                    color = (0, intensity, 255)  # Green with intensity based on age
                    size = 2 + (i * 8 // len(tracking_history))  # Size also increases with age
                    cv2.circle(visual_frame, point, size, color, -1)
                
                # Draw the current brightest point
                cv2.circle(visual_frame, brightest_point, 15, (0, 0, 255), 2)
                cv2.circle(visual_frame, brightest_point, 4, (0, 0, 255), -1)
                
                # Draw a line from center to brightest point
                cv2.line(visual_frame, (frame_center_x, frame_center_y), 
                        brightest_point, (255, 0, 0), 2)
                
                # Draw servo position indicator
                # Create a small visualization of servo positions
                servo_viz_size = 100
                servo_viz = np.zeros((servo_viz_size, servo_viz_size, 3), dtype=np.uint8)
                
                # Calculate normalized servo positions - correct the mapping to match actual servo direction
                # For pan: 0 = left edge, 1000 = right edge of visualization
                # For tilt: 0 = top edge, 1000 = bottom edge of visualization
                norm_pan = current_pan / 1000.0  # 0.0 to 1.0 (left to right)
                norm_tilt = current_tilt / 1000.0  # 0.0 to 1.0 (top to bottom)
                
                # Convert to pixel coordinates
                servo_x = int(norm_pan * (servo_viz_size - 20)) + 10
                servo_y = int(norm_tilt * (servo_viz_size - 20)) + 10
                
                # Draw the servo position grid
                cv2.rectangle(servo_viz, (5, 5), (servo_viz_size-5, servo_viz_size-5), (50, 50, 50), 1)
                cv2.line(servo_viz, (servo_viz_size//2, 5), (servo_viz_size//2, servo_viz_size-5), (70, 70, 70), 1)
                cv2.line(servo_viz, (5, servo_viz_size//2), (servo_viz_size-5, servo_viz_size//2), (70, 70, 70), 1)
                
                # Draw the current servo position
                cv2.circle(servo_viz, (servo_x, servo_y), 8, (0, 255, 255), -1)  # Yellow dot
                cv2.circle(servo_viz, (servo_x, servo_y), 8, (0, 0, 0), 1)
                
                # Add labels for clarity
                cv2.putText(servo_viz, "L", (5, servo_viz_size//2 - 5), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
                cv2.putText(servo_viz, "R", (servo_viz_size - 15, servo_viz_size//2 - 5), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
                cv2.putText(servo_viz, "U", (servo_viz_size//2 - 5, 15), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
                cv2.putText(servo_viz, "D", (servo_viz_size//2 - 5, servo_viz_size - 10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
                
                # Add servo position to corner of the main display
                if visual_frame.shape[0] >= servo_viz_size and visual_frame.shape[1] >= servo_viz_size:
                    visual_frame[visual_frame.shape[0]-servo_viz_size:, 0:servo_viz_size] = servo_viz
                
                # Add text information
                cv2.putText(visual_frame, f"Brightest: {brightest_point}", 
                          (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(visual_frame, f"Pan: {int(current_pan)}, Tilt: {int(current_tilt)}", 
                          (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(visual_frame, f"Frame: {frame_count}", 
                          (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                # Create a blend of the visual frame and brightness visualization
                alpha = 0.7
                # Ensure brightness_map_color has the same dimensions as visual_frame before blending
                if brightness_map_color.shape != visual_frame.shape:
                    brightness_map_color = cv2.resize(brightness_map_color, 
                                                    (visual_frame.shape[1], visual_frame.shape[0]))
                
                blended_viz = cv2.addWeighted(visual_frame, alpha, brightness_map_color, 1-alpha, 0)
                
                # Save the visual tracking frame if needed
                if should_save:
                    try:
                        # Use the best detected format for saving images
                        track_path = f"{visual_dir}/track_{frame_count:04d}{visual_file_ext}"
                        bright_path = f"{visual_dir}/bright_{frame_count:04d}{visual_file_ext}"
                        blend_path = f"{visual_dir}/blend_{frame_count:04d}{visual_file_ext}"
                        
                        cv2.imwrite(track_path, visual_frame)
                        cv2.imwrite(bright_path, bright_viz_color)
                        cv2.imwrite(blend_path, blended_viz)
                        
                        # Periodically verify files were saved
                        if frame_count % 20 == 0:
                            all_saved = all(os.path.exists(p) for p in [track_path, bright_path, blend_path])
                            print(f"Frame {frame_count} visualization saved: {all_saved}")
                            if not all_saved:
                                missing = [p for p in [track_path, bright_path, blend_path] if not os.path.exists(p)]
                                print(f"Missing files: {missing}")
                    except Exception as e:
                        print(f"Error saving visualization frame {frame_count}: {str(e)}")
                        import traceback
                        traceback.print_exc()
                
                # Calculate error from center
                error_x = brightest_point[0] - frame_center_x
                error_y = brightest_point[1] - frame_center_y
                
                # Skip if error is very small
                if abs(error_x) < 3 and abs(error_y) < 3:
                    if frame_count % 10 == 0:
                        print(f"Error too small, skipping adjustment. Error: ({error_x}, {error_y})")
                    time.sleep(update_interval)
                    continue
                
                # Calculate normalized error (-1 to 1)
                norm_error_x = error_x / (frame.shape[1] / 2)
                norm_error_y = error_y / (frame.shape[0] / 2)
                
                # Apply tracking gain and invert for correct servo direction
                tracking_gain = 0.8  # Higher for more responsive movement
                # Note: We invert the error for correct servo movement direction
                # For pan: positive error (brightness to the right) should decrease pan value (move camera right)
                # For tilt: positive error (brightness below center) should increase tilt value (move camera down)
                pan_adjustment = -norm_error_x * tracking_gain * 100  # Scale to reasonable range
                tilt_adjustment = norm_error_y * tracking_gain * 100  # Scale to reasonable range
                
                # Add smoothing to prevent jerky movements
                smoothing_factor = 0.5  # Lower for more responsive movements
                new_pan = center_pos + pan_adjustment
                new_tilt = center_pos + tilt_adjustment
                
                # Apply smoothing between current and new positions
                current_pan = (smoothing_factor * current_pan) + ((1-smoothing_factor) * new_pan)
                current_tilt = (smoothing_factor * current_tilt) + ((1-smoothing_factor) * new_tilt)
                
                # Ensure values are within valid range
                # Allow full range of motion in all directions
                # For pan: 0-500 is left of center, 500-1000 is right of center
                # For tilt: 0-500 is above center, 500-1000 is below center
                current_pan = max(0, min(current_pan, 1000))
                current_tilt = max(0, min(current_tilt, 1000))
                
                # Set servo positions
                pixy.set_servos(int(current_pan), int(current_tilt))
                frame_processed_count += 1
                
                # Debug output (less frequently to avoid console flooding)
                if frame_count % 5 == 0:
                    print(f"Processed frame {frame_count}: "
                          f"Brightest at: ({brightest_point[0]}, {brightest_point[1]}), "
                          f"Error: ({error_x}, {error_y}), " 
                          f"Servos: ({int(current_pan)}, {int(current_tilt)})")
                
                # Wait before next update
                time.sleep(update_interval)
            
            # Return to center position
            print("Test complete. Returning to center position.")
            pixy.set_servos(int(center_pos), int(center_pos))
            
            # Create a video from the collected images if ffmpeg is available
            try:
                import subprocess
                import glob
                
                # Check for frames with the detected best format
                saved_frames = glob.glob(f"{visual_dir}/track_*{visual_file_ext}")
                if not saved_frames:
                    print(f"WARNING: No frames found with {visual_file_ext} extension in {visual_dir}")
                    # Try to detect what image format was actually used
                    for ext in ['.jpg', '.png', '.bmp']:
                        if ext != visual_file_ext:  # Only check other formats
                            alt_frames = glob.glob(f"{visual_dir}/track_*{ext}")
                            if alt_frames:
                                print(f"Found {len(alt_frames)} frames with {ext} extension instead")
                                saved_frames = alt_frames
                                visual_file_ext = ext
                                break
                            
                    if not saved_frames:
                        print(f"No frames found matching any known image formats in {visual_dir}")
                        # List contents for debugging
                        if os.path.exists(visual_dir):
                            dir_contents = os.listdir(visual_dir)
                            print(f"Files in {visual_dir} directory: {dir_contents}")
                else:
                    print(f"Found {len(saved_frames)} frames with {visual_file_ext} extension for video creation")
                
                if saved_frames:
                    # Try to create a video from the saved frames
                    video_file = f"{visual_dir}/brightness_tracking.mp4"
                    
                    # Determine the correct file extension pattern based on what we found
                    file_ext = os.path.splitext(saved_frames[0])[1]  # Get extension from first file
                    input_pattern = f"{visual_dir}/track_*{file_ext}"
                    
                    ffmpeg_cmd = [
                        "ffmpeg", "-y", "-framerate", "20", "-pattern_type", "glob", 
                        "-i", input_pattern, "-c:v", "libx264", 
                        "-pix_fmt", "yuv420p", video_file
                    ]
                    
                    print(f"Creating tracking visualization video with command: {' '.join(ffmpeg_cmd)}")
                    result = subprocess.run(ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    
                    if result.returncode != 0:
                        stderr = result.stderr.decode('utf-8')
                        print(f"Error creating video: {stderr}")
                        # Try a more compatible ffmpeg command as fallback
                        fallback_cmd = [
                            "ffmpeg", "-y", "-framerate", "10", "-pattern_type", "glob", 
                            "-i", input_pattern, "-c:v", "libx264", "-preset", "ultrafast",
                            "-pix_fmt", "yuv420p", video_file
                        ]
                        print(f"Trying fallback ffmpeg command: {' '.join(fallback_cmd)}")
                        fallback_result = subprocess.run(fallback_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                        
                        if fallback_result.returncode == 0:
                            print(f"Successfully created video with fallback method: {video_file}")
                        else:
                            fallback_stderr = fallback_result.stderr.decode('utf-8')
                            print(f"Fallback video creation also failed: {fallback_stderr}")
                    else:
                        print(f"Successfully created video: {video_file}")
                    
                    # Also create a video for the brightness visualization if files exist
                    bright_files = glob.glob(f"{visual_dir}/bright_*{file_ext}")
                    if bright_files:
                        bright_video = f"{visual_dir}/brightness_map.mp4"
                        ffmpeg_cmd = [
                            "ffmpeg", "-y", "-framerate", "20", "-pattern_type", "glob", 
                            "-i", f"{visual_dir}/bright_*{file_ext}", "-c:v", "libx264", 
                            "-pix_fmt", "yuv420p", bright_video
                        ]
                        
                        print(f"Creating brightness visualization video...")
                        subprocess.run(ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                        
                        if os.path.exists(bright_video):
                            print(f"Brightness video created: {bright_video}")
                    else:
                        print(f"No brightness visualization frames found for video creation")
                    
                    # Create a blended visualization video if files exist
                    blend_files = glob.glob(f"{visual_dir}/blend_*{file_ext}")
                    if blend_files:
                        blend_video = f"{visual_dir}/blended_visualization.mp4"
                        ffmpeg_cmd = [
                            "ffmpeg", "-y", "-framerate", "20", "-pattern_type", "glob", 
                            "-i", f"{visual_dir}/blend_*{file_ext}", "-c:v", "libx264", 
                            "-pix_fmt", "yuv420p", blend_video
                        ]
                        
                        print(f"Creating blended visualization video...")
                        subprocess.run(ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                        
                        if os.path.exists(blend_video):
                            print(f"Blended video created: {blend_video}")
                    else:
                        print(f"No blended visualization frames found for video creation")
                else:
                    print("No frames found for video creation. Check if frames are being saved correctly.")
                
            except Exception as e:
                print(f"Could not create video from frames: {str(e)}")
                import traceback
                traceback.print_exc()
                print(f"Individual frames should be available in {visual_dir} directory")
            
            # Save a final debug summary
            try:
                with open(f"{debug_dir}/brightness_tracking_summary.txt", "w") as f:
                    f.write(f"Brightness Tracking Test Summary\n")
                    f.write(f"-------------------------------\n")
                    f.write(f"Total frames received: {frame_count}\n")
                    f.write(f"Frames processed for servo control: {frame_processed_count}\n")
                    f.write(f"Image format used: {visual_file_ext}\n")
                    
                    # Count frames actually saved
                    saved_frames = glob.glob(f"{visual_dir}/track_*{visual_file_ext}")
                    f.write(f"Frames saved: {len(saved_frames)}\n")
                    
                    f.write(f"Last brightest point: {brightest_point if 'brightest_point' in locals() else 'Unknown'}\n")
                    f.write(f"Final servo positions: Pan={int(current_pan)}, Tilt={int(current_tilt)}\n")
                    
                    if os.path.exists(f"{visual_dir}/brightness_tracking.mp4"):
                        f.write(f"Video created: {visual_dir}/brightness_tracking.mp4\n")
            except Exception as e:
                print(f"Error writing tracking summary: {str(e)}")
                import traceback
                traceback.print_exc()
            
            return True
        except Exception as e:
            print(f"Error during CV servo control test: {str(e)}")
            import traceback
            traceback.print_exc()
            return False

    def run_face_tracking(self, terminal=None, duration=None):
        """Run face tracking using direct servo control
        
        Args:
            terminal: The terminal handler object with access to current_frame
            duration: Optional duration in seconds to run tracking (None for indefinite)
        """
        try:
            # Import pixy directly to control servos
            import pixy
            import time
            from video_servo_interface import PIXY_RCS_CENTER_POSITION
            
            print("Starting face tracking mode...")
            center_pos = PIXY_RCS_CENTER_POSITION
            
            # Check if we have access to the terminal
            if terminal is None:
                print("Error: Missing terminal parameter. Terminal object is required.")
                return False
                
            # Wait for frames to become available (up to 5 seconds)
            frame_available = False
            timeout = time.time() + 5  # 5-second timeout
            
            print("Waiting for camera frames to become available...")
            while time.time() < timeout:
                # Check if the terminal has the current_frame attribute
                if not hasattr(terminal, 'current_frame'):
                    print("Warning: Terminal does not have current_frame attribute. Waiting...")
                    time.sleep(0.5)
                    continue
                    
                # Now check if a frame is available
                if terminal.current_frame is not None:
                    print("Frame available! Starting face tracking.")
                    frame_available = True
                    break
                    
                print("Waiting for frames...")
                time.sleep(0.5)
                
            if not frame_available:
                print("Error: No frames available after timeout. Check camera capture.")
                return False
            
            # Start at center position
            current_pan = center_pos
            current_tilt = center_pos
            pixy.set_servos(int(current_pan), int(current_tilt))
            print(f"Initial servo positions set to center: pan={current_pan}, tilt={current_tilt}")
            
            # Create directories for debug frames and visual tracking
            # Ensure these directories exist and have proper permissions
            debug_dir = "debug_frames"
            visual_dir = "face_tracking_visual"
            
            # Explicitly create directories with proper error handling
            try:
                for directory in [debug_dir, visual_dir]:
                    if not os.path.exists(directory):
                        os.makedirs(directory, exist_ok=True)
                        print(f"Created directory: {directory}")
                    else:
                        # Verify the directory is writable
                        test_file = os.path.join(directory, "test_write_access.tmp")
                        try:
                            with open(test_file, 'w') as f:
                                f.write("test")
                            os.remove(test_file)
                            print(f"Directory {directory} is writable")
                        except Exception as e:
                            print(f"WARNING: Directory {directory} is not writable: {e}")
                
                # Save initial frame with explicit error handling
                if terminal.current_frame is not None:
                    initial_path = f"{debug_dir}/face_tracking_initial.jpg"
                    success = cv2.imwrite(initial_path, terminal.current_frame)
                    if success and os.path.exists(initial_path):
                        print(f"Initial frame saved successfully to {initial_path}")
                    else:
                        print(f"WARNING: Failed to save initial frame (imwrite returned {success})")
            except Exception as e:
                print(f"Error creating/verifying directories: {str(e)}")
                import traceback
                traceback.print_exc()
            
            # Enable tracking
            self.tracking_enabled = True
            
            # Set up tracking parameters
            update_interval = 0.05  # seconds
            # Reduced from 0.5 to 0.3 for more responsive movements
            smoothing_factor = 0.3  # Lower for more responsive movements
            end_time = time.time() + duration if duration else float('inf')
            
            # For tracking statistics
            frame_count = 0
            frame_processed_count = 0
            face_detected_count = 0
            consecutive_failures = 0
            
            # Create tracking history for visualization
            tracking_history = []
            max_history_points = 30  # Number of previous positions to show in tracking history
            
            print(f"Running face tracking mode {'for ' + str(duration) + ' seconds' if duration else 'indefinitely'}...")
            
            # Test image write capability to determine best format
            best_image_format, format_test_results = self.test_image_write_capability()
            # Use for saving frames
            visual_file_ext = best_image_format
            
            while time.time() < end_time:
                # Get the current frame
                frame = None
                try:
                    # Make a copy to prevent threading issues
                    if terminal.current_frame is not None:
                        frame = terminal.current_frame.copy()
                except Exception as e:
                    print(f"Error copying frame: {str(e)}")
                    time.sleep(0.1)
                    continue
                
                if frame is None:
                    print("Warning: No frame available, waiting...")
                    time.sleep(0.1)
                    consecutive_failures += 1
                    continue
                
                frame_count += 1
                
                # Create a copy for visualization
                display_frame = frame.copy()
                
                # Draw crosshair at center of frame for reference
                h, w = frame.shape[:2]
                frame_center_x = w // 2
                frame_center_y = h // 2
                cv2.line(display_frame, (frame_center_x - 20, frame_center_y), 
                        (frame_center_x + 20, frame_center_y), (0, 255, 0), 2)
                cv2.line(display_frame, (frame_center_x, frame_center_y - 20), 
                        (frame_center_x, frame_center_y + 20), (0, 255, 0), 2)
                
                # Detect faces
                faces = self.detect_faces(frame)
                
                if len(faces) == 0:
                    consecutive_failures += 1
                    # If no face detected for a while, log it and continue
                    if consecutive_failures % 10 == 0:
                        print(f"No face detected for {consecutive_failures} consecutive frames")
                        # Save debug frame occasionally
                        try:
                            cv2.imwrite(f"{debug_dir}/no_face_{consecutive_failures}.jpg", display_frame)
                        except Exception as e:
                            print(f"Error saving no-face debug frame: {str(e)}")
                    
                    time.sleep(update_interval)
                    continue
                
                # Reset failure counter
                consecutive_failures = 0
                face_detected_count += 1
                
                # Get the center of the largest face
                face_center = self.get_largest_face_center(faces)
                
                if face_center is None:
                    print("Warning: Could not determine face center, continuing...")
                    time.sleep(update_interval)
                    continue
                
                # Add point to tracking history
                tracking_history.append(face_center)
                # Keep history to a manageable size
                if len(tracking_history) > max_history_points:
                    tracking_history = tracking_history[-max_history_points:]
                
                # Draw the face on the debug frame
                x, y, w, h = max(faces, key=lambda face: face[2] * face[3])
                cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.circle(display_frame, face_center, 5, (0, 0, 255), -1)
                
                # Create a visual tracking frame with tracking history
                visual_frame = display_frame.copy()
                
                # Draw tracking path (history points with fading intensity)
                for i, point in enumerate(tracking_history):
                    # Calculate color intensity based on age (newer = brighter)
                    intensity = int(255 * (i + 1) / len(tracking_history))
                    color = (0, intensity, 255)  # Green with intensity based on age
                    size = 2 + (i * 8 // len(tracking_history))  # Size also increases with age
                    cv2.circle(visual_frame, point, size, color, -1)
                
                # Draw a line from center to face
                cv2.line(visual_frame, (frame_center_x, frame_center_y), 
                        face_center, (255, 0, 0), 2)
                
                # Draw servo position indicator
                # Create a small visualization of servo positions
                servo_viz_size = 100
                servo_viz = np.zeros((servo_viz_size, servo_viz_size, 3), dtype=np.uint8)
                
                # Calculate normalized servo positions
                # For pan: 0 = left edge, 1000 = right edge of visualization
                # For tilt: 0 = top edge, 1000 = bottom edge of visualization
                norm_pan = current_pan / 1000.0  # 0.0 to 1.0 (left to right)
                norm_tilt = current_tilt / 1000.0  # 0.0 to 1.0 (top to bottom)
                
                # Convert to pixel coordinates
                servo_x = int(norm_pan * (servo_viz_size - 20)) + 10
                servo_y = int(norm_tilt * (servo_viz_size - 20)) + 10
                
                # Draw the servo position grid
                cv2.rectangle(servo_viz, (5, 5), (servo_viz_size-5, servo_viz_size-5), (50, 50, 50), 1)
                cv2.line(servo_viz, (servo_viz_size//2, 5), (servo_viz_size//2, servo_viz_size-5), (70, 70, 70), 1)
                cv2.line(servo_viz, (5, servo_viz_size//2), (servo_viz_size-5, servo_viz_size//2), (70, 70, 70), 1)
                
                # Draw the current servo position
                cv2.circle(servo_viz, (servo_x, servo_y), 8, (0, 255, 255), -1)  # Yellow dot
                cv2.circle(servo_viz, (servo_x, servo_y), 8, (0, 0, 0), 1)
                
                # Add labels for clarity
                cv2.putText(servo_viz, "L", (5, servo_viz_size//2 - 5), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
                cv2.putText(servo_viz, "R", (servo_viz_size - 15, servo_viz_size//2 - 5), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
                cv2.putText(servo_viz, "U", (servo_viz_size//2 - 5, 15), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
                cv2.putText(servo_viz, "D", (servo_viz_size//2 - 5, servo_viz_size - 10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
                
                # Add servo position to corner of the main display
                if visual_frame.shape[0] >= servo_viz_size and visual_frame.shape[1] >= servo_viz_size:
                    visual_frame[visual_frame.shape[0]-servo_viz_size:, 0:servo_viz_size] = servo_viz
                
                # Add text information
                cv2.putText(visual_frame, f"Face: {face_center}", 
                          (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(visual_frame, f"Pan: {int(current_pan)}, Tilt: {int(current_tilt)}", 
                          (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(visual_frame, f"Frame: {frame_count}", 
                          (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                # Save frames periodically for visualization
                # Save more frames at the beginning and be more selective later
                should_save = (frame_count <= 20) or (frame_count % 5 == 0)
                if should_save:
                    try:
                        # Add frame counter to filename - use the best detected format
                        save_path = f"{visual_dir}/face_track_{frame_count:04d}{visual_file_ext}"
                        success = cv2.imwrite(save_path, visual_frame)
                        
                        # Verify the file was actually saved
                        if success and os.path.exists(save_path):
                            # Periodically log that we're saving frames
                            if frame_count % 20 == 0 or frame_count <= 5:
                                file_size = os.path.getsize(save_path) if os.path.exists(save_path) else 0
                                print(f"Saved frame #{frame_count} to {save_path} (size: {file_size} bytes)")
                        else:
                            print(f"WARNING: Failed to save frame {frame_count} to {save_path} (cv2.imwrite returned {success})")
                            
                            # Try alternative format if the best format failed
                            alt_ext = '.png' if visual_file_ext != '.png' else '.bmp'
                            alt_path = f"{visual_dir}/face_track_{frame_count:04d}{alt_ext}"
                            print(f"Trying alternative format {alt_ext}...")
                            alt_success = cv2.imwrite(alt_path, visual_frame)
                            if alt_success and os.path.exists(alt_path):
                                print(f"Successfully saved frame using {alt_ext} format to {alt_path}")
                                visual_file_ext = alt_ext  # Switch to this format for subsequent saves
                    except Exception as e:
                        print(f"Error saving tracking frame {frame_count}: {str(e)}")
                        import traceback
                        traceback.print_exc()
                
                # Calculate error from center
                error_x = face_center[0] - frame_center_x
                error_y = face_center[1] - frame_center_y
                
                # Get pan/tilt adjustments using tracking algorithm
                pan_adjustment, tilt_adjustment = self.update_tracking(error_x, error_y)
                
                # Reduced threshold from 0.1 to 0.05 for more sensitivity to small errors
                if abs(pan_adjustment) > 0.05 or abs(tilt_adjustment) > 0.05:
                    # Calculate new positions with smoothing
                    new_pan = center_pos + pan_adjustment
                    new_tilt = center_pos + tilt_adjustment
                    
                    # Apply smoothing between current and new positions
                    current_pan = (smoothing_factor * current_pan) + ((1-smoothing_factor) * new_pan)
                    current_tilt = (smoothing_factor * current_tilt) + ((1-smoothing_factor) * new_tilt)
                    
                    # Ensure values are within valid range
                    # Allow full range of motion in all directions
                    # For pan: 0-500 is left of center, 500-1000 is right of center
                    # For tilt: 0-500 is above center, 500-1000 is below center
                    current_pan = max(0, min(current_pan, 1000))
                    current_tilt = max(0, min(current_tilt, 1000))
                    
                    # Set servo positions
                    pixy.set_servos(int(current_pan), int(current_tilt))
                    frame_processed_count += 1
                
                # Debug output (less frequently to avoid console flooding)
                if frame_count % 10 == 0:
                    print(f"Processed frame {frame_count}: "
                          f"Face at: ({face_center[0]}, {face_center[1]}), "
                          f"Error: ({error_x}, {error_y}), " 
                          f"Servos: ({int(current_pan)}, {int(current_tilt)})")
                
                # Wait before next update
                time.sleep(update_interval)
            
            # Return to center position
            print("Face tracking complete. Returning to center position.")
            pixy.set_servos(int(center_pos), int(center_pos))
            
            # Create a video from the collected images if ffmpeg is available
            try:
                import subprocess
                import glob
                
                # Check for frames with the format we used for saving
                saved_frames = glob.glob(f"{visual_dir}/face_track_*{visual_file_ext}")
                if not saved_frames:
                    print(f"WARNING: No frames found with {visual_file_ext} extension in {visual_dir}")
                    # Try to detect what image format was actually used
                    for ext in ['.jpg', '.png', '.bmp']:
                        if ext != visual_file_ext:  # Only check other formats
                            alt_frames = glob.glob(f"{visual_dir}/face_track_*{ext}")
                            if alt_frames:
                                print(f"Found {len(alt_frames)} frames with {ext} extension instead")
                                saved_frames = alt_frames
                                visual_file_ext = ext
                                break
                    
                    # If still no frames, check for any files
                    if not saved_frames:
                        # List all files in the directory for debugging
                        all_files = os.listdir(visual_dir) if os.path.exists(visual_dir) else []
                        print(f"Files in {visual_dir}: {all_files}")
                else:
                    print(f"Found {len(saved_frames)} saved frames with {visual_file_ext} extension for video creation")
                    
                if saved_frames:
                    # Get the extension from the first frame
                    file_ext = os.path.splitext(saved_frames[0])[1]  # Get extension (.jpg or .png)
                    input_pattern = f"{visual_dir}/face_track_*{file_ext}"
                        
                    # Try to create a video from the saved frames
                    video_file = f"{visual_dir}/face_tracking.mp4"
                    ffmpeg_cmd = [
                        "ffmpeg", "-y", "-framerate", "20", "-pattern_type", "glob", 
                        "-i", input_pattern, "-c:v", "libx264", 
                        "-pix_fmt", "yuv420p", video_file
                    ]
                    
                    print(f"Creating face tracking visualization video with command: {' '.join(ffmpeg_cmd)}")
                    result = subprocess.run(ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    
                    if result.returncode != 0:
                        stderr = result.stderr.decode('utf-8')
                        print(f"Error creating video: {stderr}")
                        
                        # Try a more compatible ffmpeg command as fallback
                        fallback_cmd = [
                            "ffmpeg", "-y", "-framerate", "10", "-pattern_type", "glob", 
                            "-i", input_pattern, "-c:v", "libx264", "-preset", "ultrafast",
                            "-pix_fmt", "yuv420p", video_file
                        ]
                        print(f"Trying fallback ffmpeg command: {' '.join(fallback_cmd)}")
                        fallback_result = subprocess.run(fallback_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                        
                        if fallback_result.returncode == 0:
                            print(f"Successfully created video with fallback method: {video_file}")
                        else:
                            fallback_stderr = fallback_result.stderr.decode('utf-8')
                            print(f"Fallback video creation also failed: {fallback_stderr}")
                    else:
                        print(f"Face tracking video created successfully: {video_file}")
                else:
                    print("WARNING: No frames found for video creation. Check if frames are being saved correctly.")
            
            except Exception as e:
                print(f"Could not create video from frames: {str(e)}")
                import traceback
                traceback.print_exc()
                print(f"Check if individual frames are available in the {visual_dir} directory")
            
            # Save a final debug summary
            try:
                with open(f"{debug_dir}/face_tracking_summary.txt", "w") as f:
                    f.write(f"Face Tracking Summary\n")
                    f.write(f"--------------------\n")
                    f.write(f"Total frames received: {frame_count}\n")
                    f.write(f"Frames with faces detected: {face_detected_count}\n")
                    f.write(f"Frames processed for servo control: {frame_processed_count}\n")
                    f.write(f"Final servo positions: Pan={int(current_pan)}, Tilt={int(current_tilt)}\n")
                    f.write(f"Image format used: {visual_file_ext}\n")
                    f.write(f"Visualization frames saved to: {visual_dir}\n")
                    
                    # Count frames actually saved
                    saved_frames = glob.glob(f"{visual_dir}/face_track_*{visual_file_ext}")
                    f.write(f"Frames saved: {len(saved_frames)}\n")
                    
                    if os.path.exists(f"{visual_dir}/face_tracking.mp4"):
                        f.write(f"Video created: {visual_dir}/face_tracking.mp4\n")
            except Exception as e:
                print(f"Error writing tracking summary: {str(e)}")
                import traceback
                traceback.print_exc()
            
            # Disable tracking
            self.tracking_enabled = False
            return True
            
        except Exception as e:
            print(f"Error during face tracking: {str(e)}")
            import traceback
            traceback.print_exc()
            # Make sure tracking is disabled
            self.tracking_enabled = False
            return False 

    def test_face_detection(self, test_image_path):
        """
        Test face detection with different parameters to optimize for detecting faces in challenging conditions.
        
        Args:
            test_image_path: Path to the test image
            
        Returns:
            Tuple containing (best_params, detected_faces) where best_params is a dict of the parameters
            that worked best and detected_faces is the list of detected faces using those parameters.
        """
        try:
            # Load the test image
            print(f"Loading test image from {test_image_path}")
            test_image = cv2.imread(test_image_path)
            
            if test_image is None:
                print(f"Error: Could not load test image from {test_image_path}")
                return None, []
                
            # Create a copy for visualization
            display_image = test_image.copy()
            h, w = test_image.shape[:2]
            print(f"Image loaded successfully. Dimensions: {w}x{h}")
            
            # First try with current parameters
            current_params = {
                'scaleFactor': 1.1,
                'minNeighbors': 5,
                'minSize': (self.min_face_size, self.min_face_size),
                'cascade': 'default'
            }
            
            # Convert to grayscale
            gray = cv2.cvtColor(test_image, cv2.COLOR_BGR2GRAY)
            
            # Try current detection method
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=current_params['scaleFactor'],
                minNeighbors=current_params['minNeighbors'],
                minSize=current_params['minSize']
            )
            
            print(f"Current parameters detected {len(faces)} faces")
            
            # If faces were detected, draw them on the image
            result_image = display_image.copy()
            if len(faces) > 0:
                for (x, y, w, h) in faces:
                    cv2.rectangle(result_image, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.putText(result_image, f"Current params", (x, y-10), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                # Save the result
                result_path = "face_detection_current_params.jpg"
                cv2.imwrite(result_path, result_image)
                print(f"Saved detection result with current parameters to {result_path}")
            
            # If no faces detected or we want to try to improve detection, test different parameters
            best_result = (len(faces), current_params, faces)
            
            if len(faces) == 0 or True:  # Always try to improve
                print("Testing alternative parameters for improved face detection...")
                
                # Try different combinations of parameters
                scale_factors = [1.05, 1.1, 1.15, 1.2]
                min_neighbors_values = [1, 2, 3, 5]
                min_face_sizes = [(30, 30), (60, 60), (80, 80), (100, 100)]
                
                # Try alternative cascades
                cascades = {
                    'default': self.face_cascade,
                    'alt': cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt.xml'),
                    'alt2': cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml'),
                    'profileface': cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')
                }
                
                # Create a directory for the test results
                result_dir = "face_detection_tests"
                os.makedirs(result_dir, exist_ok=True)
                
                # Test all combinations
                total_tests = len(scale_factors) * len(min_neighbors_values) * len(min_face_sizes) * len(cascades)
                print(f"Testing {total_tests} parameter combinations...")
                
                test_counter = 0
                
                for cascade_name, cascade in cascades.items():
                    for scale_factor in scale_factors:
                        for min_neighbors in min_neighbors_values:
                            for min_size in min_face_sizes:
                                test_counter += 1
                                if test_counter % 10 == 0:
                                    print(f"Running test {test_counter}/{total_tests}")
                                
                                # Skip invalid combinations
                                if cascade is None or not cascade.empty():
                                    try:
                                        # Try detection with these parameters
                                        test_faces = cascade.detectMultiScale(
                                            gray,
                                            scaleFactor=scale_factor,
                                            minNeighbors=min_neighbors,
                                            minSize=min_size
                                        )
                                        
                                        params = {
                                            'scaleFactor': scale_factor,
                                            'minNeighbors': min_neighbors,
                                            'minSize': min_size,
                                            'cascade': cascade_name
                                        }
                                        
                                        # If this is better than our current best result, update it
                                        if len(test_faces) > best_result[0]:
                                            best_result = (len(test_faces), params, test_faces)
                                            
                                            # Save an image of this detection
                                            if len(test_faces) > 0:
                                                result_img = display_image.copy()
                                                for (x, y, w, h) in test_faces:
                                                    cv2.rectangle(result_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
                                                
                                                param_text = f"SF:{scale_factor}, MN:{min_neighbors}, MS:{min_size[0]}, C:{cascade_name}"
                                                cv2.putText(result_img, param_text, (10, 30), 
                                                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                                                
                                                result_path = f"{result_dir}/detection_{len(test_faces)}_faces_{cascade_name}_{scale_factor}_{min_neighbors}_{min_size[0]}.jpg"
                                                cv2.imwrite(result_path, result_img)
                                    
                                    except Exception as e:
                                        print(f"Error testing parameters: {str(e)}")
                
                # After testing all combinations, report the best result
                print(f"\nBest detection parameters found:")
                print(f"Number of faces detected: {best_result[0]}")
                print(f"Parameters: {best_result[1]}")
                
                # Create a final result with the best parameters
                if best_result[0] > 0:
                    final_result = display_image.copy()
                    for (x, y, w, h) in best_result[2]:
                        cv2.rectangle(final_result, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    
                    # Add parameters text
                    params = best_result[1]
                    param_text = f"Best params: SF:{params['scaleFactor']}, MN:{params['minNeighbors']}, MS:{params['minSize'][0]}, C:{params['cascade']}"
                    cv2.putText(final_result, param_text, (10, 30), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.putText(final_result, f"Detected {best_result[0]} faces", (10, 60), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
                    # Save the final result
                    final_path = "face_detection_best_params.jpg"
                    cv2.imwrite(final_path, final_result)
                    print(f"Saved best detection result to {final_path}")
            
            return best_result[1], best_result[2]
            
        except Exception as e:
            print(f"Error in face detection test: {str(e)}")
            import traceback
            traceback.print_exc()
            return None, []
    
    def update_detection_parameters(self, params):
        """
        Update the face detection parameters with the ones that worked best in testing.
        
        Args:
            params: Dictionary containing optimal detection parameters
        """
        if params is None:
            print("Cannot update parameters: None provided")
            return False
            
        try:
            print(f"Updating face detection parameters to {params}")
            
            # Update cascade if needed
            if 'cascade' in params:
                if params['cascade'] == 'alt2':
                    # Use the alt2 cascade as the primary detection method
                    self.face_cascade = self.alt2_face_cascade
                    print(f"Updated primary cascade to use alt2")
                elif params['cascade'] == 'profileface':
                    # Prioritize the profile face cascade
                    self.use_profile_cascade = True
                    print(f"Enabled profile face detection priority")
                elif params['cascade'] != 'default':
                    cascade_path = cv2.data.haarcascades + f'haarcascade_{params["cascade"]}.xml'
                    self.face_cascade = cv2.CascadeClassifier(cascade_path)
                    print(f"Updated cascade to {params['cascade']}")
            
            # Store the optimal parameters for use in detect_faces
            self.detection_scale_factor = params.get('scaleFactor', 1.05)
            self.detection_min_neighbors = params.get('minNeighbors', 3)
            
            if 'minSize' in params:
                self.min_face_size = params['minSize'][0]
                print(f"Updated minimum face size to {self.min_face_size}")
            
            # Update the detect_faces method to use these optimized parameters
            print("Face detection parameters updated successfully")
            return True
            
        except Exception as e:
            print(f"Error updating detection parameters: {str(e)}")
            return False 