import cv2
import numpy as np
from typing import Optional, Tuple, List
import logging
import time
import os

logger = logging.getLogger(__name__)

class FaceTracker:
    def __init__(self, config: dict, servo_interface=None):
        """Initialize the face tracker with configuration parameters."""
        self.logger = logging.getLogger(f"{__name__}.FaceTracker")
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Store servo interface for tracking
        self.servo_interface = servo_interface
        
        # Get config values with defaults
        self.frame_width = config.get('camera_width', 320)
        self.frame_height = config.get('camera_height', 240)
        self.frame_center = (self.frame_width // 2, self.frame_height // 2)
        
        face_config = config.get('face_tracking', {})
        self.min_face_size = face_config.get('min_face_size', 100)
        self.tracking_gain = face_config.get('tracking_gain', 0.5)
        self.max_pan_angle = face_config.get('max_pan_angle', 90)
        self.max_tilt_angle = face_config.get('max_tilt_angle', 60)
        
        self.tracking_enabled = False
        self.last_face_center: Optional[Tuple[int, int]] = None

        self.logger.info("Initializing FaceTracker with config:")
        self.logger.info(f" - Frame size: {self.frame_width}x{self.frame_height}")
        self.logger.info(f" - Min face size: {self.min_face_size}px")
        self.logger.info(f" - Tracking gain: {self.tracking_gain}")

        # Add debug logging for tracking enable/disable
        self.logger.debug(f"Face tracking initialized with config: {face_config}")
        self.logger.debug(f"Max pan/tilt angles: {self.max_pan_angle}/{self.max_tilt_angle}")

    def detect_faces(self, frame) -> List[Tuple[int, int, int, int]]:
        """Detect faces in the frame using Haar cascade classifier."""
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
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(self.min_face_size, self.min_face_size)
            )
            
            self.logger.debug(f"Detected {len(faces)} faces in {frame.shape} frame")
            return faces if len(faces) > 0 else []
        except Exception as e:
            self.logger.error(f"Critical face detection error: {str(e)}", exc_info=True)
            return []

    def get_largest_face_center(self, faces: List[Tuple[int, int, int, int]]) -> Optional[Tuple[int, int]]:
        """Get the center coordinates of the largest detected face."""
        if not faces:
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
        x_error = max(min(x_error * self.tracking_gain, 1.0), -1.0)
        y_error = max(min(y_error * self.tracking_gain, 1.0), -1.0)
        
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
            if abs(norm_error_x) < 0.01 and abs(norm_error_y) < 0.01:
                self.logger.debug(f"Error too small, skipping adjustment. Error: ({error_x}, {error_y})")
                return 0.0, 0.0
            
            # Apply tracking gain and invert for correct servo direction
            tracking_gain = 0.8  # Higher for more responsive movement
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
            if not os.path.exists(debug_dir):
                os.makedirs(debug_dir)
            if not os.path.exists(visual_dir):
                os.makedirs(visual_dir)
            
            # Save initial frame
            cv2.imwrite(f"{debug_dir}/initial_frame.jpg", terminal.current_frame)
            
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
                    cv2.imwrite(f"{visual_dir}/track_{frame_count:04d}.jpg", visual_frame)
                    cv2.imwrite(f"{visual_dir}/bright_{frame_count:04d}.jpg", bright_viz_color)
                    cv2.imwrite(f"{visual_dir}/blend_{frame_count:04d}.jpg", blended_viz)
                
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
                # Try to create a video from the saved frames
                video_file = f"{visual_dir}/brightness_tracking.mp4"
                ffmpeg_cmd = [
                    "ffmpeg", "-framerate", "20", "-pattern_type", "glob", 
                    "-i", f"{visual_dir}/track_*.jpg", "-c:v", "libx264", 
                    "-pix_fmt", "yuv420p", video_file
                ]
                
                print("Creating tracking visualization video...")
                subprocess.run(ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                
                # Also create a video for the brightness visualization
                bright_video = f"{visual_dir}/brightness_map.mp4"
                ffmpeg_cmd = [
                    "ffmpeg", "-framerate", "20", "-pattern_type", "glob", 
                    "-i", f"{visual_dir}/bright_*.jpg", "-c:v", "libx264", 
                    "-pix_fmt", "yuv420p", bright_video
                ]
                
                subprocess.run(ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                
                # Create a blended visualization video
                blend_video = f"{visual_dir}/blended_visualization.mp4"
                ffmpeg_cmd = [
                    "ffmpeg", "-framerate", "20", "-pattern_type", "glob", 
                    "-i", f"{visual_dir}/blend_*.jpg", "-c:v", "libx264", 
                    "-pix_fmt", "yuv420p", blend_video
                ]
                
                subprocess.run(ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                
                print(f"Visualization videos created:")
                print(f"1. Tracking path: {video_file}")
                print(f"2. Brightness map: {bright_video}")
                print(f"3. Blended visualization: {blend_video}")
                
            except Exception as e:
                print(f"Could not create video from frames: {str(e)}")
                print("Individual frames are still available in the visual_tracking directory")
            
            # Save a final debug summary
            with open(f"{debug_dir}/brightness_tracking_summary.txt", "w") as f:
                f.write(f"Brightness Tracking Test Summary\n")
                f.write(f"-------------------------------\n")
                f.write(f"Total frames received: {frame_count}\n")
                f.write(f"Frames processed for servo control: {frame_processed_count}\n")
                f.write(f"Debug frames saved: {frame_count}\n")
                f.write(f"Last brightest point: {brightest_point if 'brightest_point' in locals() else 'Unknown'}\n")
                f.write(f"Final servo positions: Pan={int(current_pan)}, Tilt={int(current_tilt)}\n")
            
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
            
            # Create a directory for debug frames
            debug_dir = "debug_frames"
            if not os.path.exists(debug_dir):
                os.makedirs(debug_dir)
            
            # Enable tracking
            self.tracking_enabled = True
            
            # Set up tracking parameters
            update_interval = 0.05  # seconds
            smoothing_factor = 0.5  # Lower for more responsive movements
            end_time = time.time() + duration if duration else float('inf')
            
            # For tracking statistics
            frame_count = 0
            frame_processed_count = 0
            face_detected_count = 0
            consecutive_failures = 0
            
            print(f"Running face tracking mode {'for ' + str(duration) + ' seconds' if duration else 'indefinitely'}...")
            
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
                
                if not faces:
                    consecutive_failures += 1
                    # If no face detected for a while, log it and continue
                    if consecutive_failures % 10 == 0:
                        print(f"No face detected for {consecutive_failures} consecutive frames")
                        # Save debug frame occasionally
                        cv2.imwrite(f"{debug_dir}/no_face_{consecutive_failures}.jpg", display_frame)
                    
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
                
                # Draw the face on the debug frame
                x, y, w, h = max(faces, key=lambda face: face[2] * face[3])
                cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.circle(display_frame, face_center, 5, (0, 0, 255), -1)
                
                # Draw a line from center to face
                cv2.line(display_frame, (frame_center_x, frame_center_y), 
                        face_center, (255, 0, 0), 2)
                
                # Save debug frames periodically
                if frame_count % 30 == 0:
                    cv2.putText(display_frame, f"Face: {face_center}", 
                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.putText(display_frame, f"Pan: {int(current_pan)}, Tilt: {int(current_tilt)}", 
                              (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
                    cv2.imwrite(f"{debug_dir}/face_tracking_{frame_count}.jpg", display_frame)
                
                # Calculate error from center
                error_x = face_center[0] - frame_center_x
                error_y = face_center[1] - frame_center_y
                
                # Get pan/tilt adjustments using tracking algorithm
                pan_adjustment, tilt_adjustment = self.update_tracking(error_x, error_y)
                
                # Only update if there's a significant adjustment
                if abs(pan_adjustment) > 0.1 or abs(tilt_adjustment) > 0.1:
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
            
            # Save a final debug summary
            with open(f"{debug_dir}/face_tracking_summary.txt", "w") as f:
                f.write(f"Face Tracking Summary\n")
                f.write(f"--------------------\n")
                f.write(f"Total frames received: {frame_count}\n")
                f.write(f"Frames with faces detected: {face_detected_count}\n")
                f.write(f"Frames processed for servo control: {frame_processed_count}\n")
                f.write(f"Final servo positions: Pan={int(current_pan)}, Tilt={int(current_tilt)}\n")
            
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