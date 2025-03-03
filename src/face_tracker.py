import cv2
import numpy as np
from typing import Optional, Tuple, List
import logging
import time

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

    def update_tracking(self, error_x: float, error_y: float) -> None:
        """
        Update servo positions based on tracking errors.
        
        Args:
            error_x: The horizontal error from the center (positive = right, negative = left)
            error_y: The vertical error from the center (positive = down, negative = up)
        """
        if not self.tracking_enabled:
            self.logger.debug("Tracking is disabled, ignoring update request")
            return
            
        try:
            # Normalize errors to the range [-1, 1]
            frame_half_width = self.frame_width / 2
            frame_half_height = self.frame_height / 2
            
            norm_error_x = max(min(error_x / frame_half_width, 1.0), -1.0) 
            norm_error_y = max(min(error_y / frame_half_height, 1.0), -1.0)
            
            # Apply tracking gain and invert for correct servo direction
            pan_adjustment = -norm_error_x * self.tracking_gain * self.max_pan_angle
            tilt_adjustment = -norm_error_y * self.tracking_gain * self.max_tilt_angle
            
            # Log the servo adjustments
            self.logger.debug(f"Face tracking adjustments - Pan: {pan_adjustment:.2f}°, Tilt: {tilt_adjustment:.2f}°")
            
            # Apply the adjustments to servo positions
            # Note: This assumes a higher-level function will handle the actual servo control
            # based on these calculated adjustments
            
            # Here we just calculate the values; actual servo control is done by the caller
            # The servo controllers should be updated with these calculated adjustments
            
            # If implemented in a child class or somewhere else in the code:
            # self.set_servo_positions(pan_adjustment, tilt_adjustment)
            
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