"""
Textual-based terminal UI handler for video servo interface.
"""

import os
import cv2
import climage
import threading
import time
import traceback
from textual.app import App
from textual.containers import Container, Horizontal, Vertical
from textual.widgets import Static, Header, Footer, Label
from textual import events
from textual.reactive import reactive
from datetime import datetime
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.align import Align
import numpy as np
from video_servo_interface import ensure_output_dir, combine_audio_video, CONFIG

# Create a console for rich output
console = Console()

class PreviewWidget(Static):
    """Widget to display image preview."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.frame = None
        self.preview_mode = "terminal"
        self.frames_processed = 0
        
    def update_frame(self, frame):
        """Update the frame to be displayed."""
        try:
            self.frame = frame
            self.frames_processed += 1
            
            if self.frames_processed % 30 == 0:  # Every 30 frames
                logging.info(f"PreviewWidget received frame: shape={frame.shape}, dtype={frame.dtype}, min={frame.min()}, max={frame.max()}")
            
            # Ensure frame is in BGR format for OpenCV compatibility
            if len(frame.shape) == 2:  # Single channel (grayscale)
                logging.debug("Converting single channel frame to BGR")
                self.frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            elif frame.shape[2] == 3:
                # Already a 3-channel image, assume it's BGR (OpenCV format)
                # No conversion needed as we expect BGR from the frame provider
                self.frame = frame
            
            # Force refresh to update the display
            self.refresh()
        except Exception as e:
            logging.error(f"Error in update_frame: {e}")
            import traceback
            logging.error(traceback.format_exc())
    
    def set_preview_mode(self, mode):
        """Set the preview mode."""
        self.preview_mode = mode
        self.refresh()
    
    def render(self):
        """Render the preview widget."""
        import logging
        import time
        
        # Log the current preview mode
        if self.frames_processed % 100 == 0:  # Every 100 frames
            logging.debug(f"PreviewWidget render: mode={self.preview_mode}, frame={'None' if self.frame is None else self.frame.shape}")
        
        # Check if we have a frame and preview is enabled
        if self.frame is None or self.preview_mode == "off":
            return Panel("No preview available", border_style="red")
        
        # Handle terminal preview mode
        if self.preview_mode == "terminal":
            try:
                # Convert frame to RGB for terminal display
                # First check if frame is BGR (OpenCV format) and convert to RGB
                if len(self.frame.shape) == 3 and self.frame.shape[2] == 3:
                    # Convert BGR to RGB for terminal display
                    frame_rgb = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)
                    logging.debug("Converted BGR frame to RGB for terminal display")
                elif len(self.frame.shape) == 2:
                    # Convert grayscale to RGB
                    frame_rgb = cv2.cvtColor(self.frame, cv2.COLOR_GRAY2RGB)
                    logging.debug("Converted grayscale frame to RGB for terminal display")
                else:
                    # Use as is
                    frame_rgb = self.frame
                
                # Get terminal size for appropriate resizing
                try:
                    import shutil
                    terminal_width, terminal_height = shutil.get_terminal_size()
                    # Adjust for panel borders and other UI elements
                    max_width = max(10, terminal_width - 10)
                    
                    # Ensure we never subtract more than (terminal_height - 4) to keep at least 4 rows
                    ui_overhead = min(10, terminal_height - 4)
                    max_height = max(4, terminal_height - ui_overhead)
                    
                    # Log terminal and preview dimensions for debugging
                    logging.info(f"Terminal size: {terminal_width}x{terminal_height}, using preview size: {max_width}x{max_height}")
                except Exception as e:
                    logging.debug(f"Error getting terminal size: {e}, using defaults")
                    max_width, max_height = 60, 20
                
                # Log original and target dimensions
                logging.info(f"Original frame shape: {frame_rgb.shape}")
                
                # Calculate aspect ratio and resize
                aspect_ratio = frame_rgb.shape[1] / frame_rgb.shape[0]
                # Ensure new_height is always positive
                new_height = min(max_height, frame_rgb.shape[0])
                new_width = min(max_width, int(new_height * aspect_ratio))
                
                # Ensure minimum size
                new_width = max(4, new_width)
                new_height = max(4, new_height)
                
                # Additional safety check to ensure positive dimensions
                if new_width <= 0 or new_height <= 0:
                    logging.warning(f"Invalid dimensions calculated: {new_width}x{new_height}, using minimum values")
                    new_width = max(4, new_width)
                    new_height = max(4, new_height)
                
                # Log final dimensions before resize
                logging.info(f"Resizing frame to: {new_width}x{new_height}")
                
                # Resize the frame
                resized_frame = cv2.resize(frame_rgb, (new_width, new_height))
                logging.debug(f"Resized frame shape: {resized_frame.shape}")
                
                # Ensure we have an even number of rows for unicode conversion
                if resized_frame.shape[0] % 2 != 0:
                    logging.info(f"Adjusting frame with odd number of rows ({resized_frame.shape[0]}) to even")
                    # FIX: Create a new frame with an even number of rows by duplicating the last row
                    # instead of resizing from the original frame
                    even_rows = resized_frame.shape[0] + 1
                    # Create a new frame with one more row
                    even_frame = np.zeros((even_rows, new_width, 3), dtype=np.uint8)
                    # Copy the existing content
                    even_frame[:resized_frame.shape[0], :, :] = resized_frame
                    # Duplicate the last row
                    even_frame[resized_frame.shape[0], :, :] = resized_frame[resized_frame.shape[0]-1, :, :]
                    resized_frame = even_frame
                    logging.debug(f"Adjusted frame shape: {resized_frame.shape}")
                
                # Convert to ASCII/ANSI art
                import climage
                try:
                    # FIX: Use non-unicode mode to avoid escape code issues
                    output_string = climage.convert_array(
                        resized_frame, 
                        is_unicode=False,  # Use ASCII mode instead of Unicode
                        is_truecolor=True,  # Use true color for better quality
                        is_256color=False,
                        is_8color=False
                    )
                    
                    # FIX: Create a Rich Text object with markup disabled to prevent escaping
                    from rich.text import Text
                    output_text = Text.from_ansi(output_string)
                    
                    # Return the panel with the image
                    return Panel(output_text, title="Preview", border_style="green")
                except ValueError as e:
                    logging.error(f"Error in climage conversion: {e}")
                    # Fallback to even simpler mode if conversion fails
                    try:
                        output_string = climage.convert_array(
                            resized_frame, 
                            is_unicode=False,
                            is_truecolor=False,
                            is_256color=True,
                            is_8color=False
                        )
                        output_text = Text.from_ansi(output_string)
                        return Panel(output_text, title="Preview (256 color fallback)", border_style="yellow")
                    except Exception as e2:
                        logging.error(f"Fallback conversion also failed: {e2}")
                        return Panel(f"Error rendering preview: {e}", border_style="red")
                
            except Exception as e:
                logging.error(f"Error rendering preview: {e}")
                import traceback
                logging.error(traceback.format_exc())
                return Panel(f"Error rendering preview: {e}", border_style="red")
        
        # Handle unsupported preview modes
        logging.warning(f"Unsupported preview mode: {self.preview_mode}")
        return Panel(f"Unsupported preview mode: {self.preview_mode}", border_style="yellow")

class StatusWidget(Static):
    """Widget to display status information."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.status_lines = []
        
    def update_status(self, status_lines):
        """Update the status lines."""
        self.status_lines = status_lines
        self.refresh()
    
    def render(self):
        """Render the status information."""
        status_text = Text("\n".join(self.status_lines))
        return Panel(
            status_text,
            title="Status",
            border_style="blue"
        )

class ControlsWidget(Static):
    """Widget to display controls with active key highlighting."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.active_keys = set()
        
    def activate_key(self, key):
        """Highlight an active key."""
        self.active_keys.add(key)
        self.refresh()
    
    def deactivate_key(self, key):
        """Remove highlighting from a key."""
        if key in self.active_keys:
            self.active_keys.remove(key)
            self.refresh()
    
    def render(self):
        """Render the controls with active key highlighting."""
        controls = [
            self._format_key("a", "Pan left"),
            self._format_key("d", "Pan right"),
            self._format_key("w", "Tilt up"),
            self._format_key("s", "Tilt down"),
            self._format_key("c", "Center servos"),
            self._format_key("r", "Toggle recording"),
            self._format_key("p", "Toggle preview mode"),
            self._format_key("q", "Quit")
        ]
        
        return Panel(
            "\n".join(controls),
            title="Controls",
            border_style="blue"
        )
    
    def _format_key(self, key, description):
        """Format a key with highlighting if active."""
        if key in self.active_keys:
            return f"[bold white on green]{key}[/] : {description}"
        else:
            return f"[bold]{key}[/] : {description}"

class ServoApp(App):
    """Textual app for the video servo interface."""
    
    CSS = """
    Screen {
        layout: grid;
        grid-size: 2;
        grid-rows: 3fr 5fr 1fr;
        grid-columns: 2fr 1fr;
        grid-gutter: 1;
    }
    
    #header {
        column-span: 2;
        height: 3;
        content-align: center middle;
        background: $primary;
        color: $text;
    }
    
    #controls {
        row-span: 1;
        column-span: 2;
        height: 7;
        min-height: 7;
        padding: 0 1;
        background: $panel;
        color: $text;
        border: solid $primary;
    }
    
    #preview {
        height: 100%;
        min-height: 12;
        background: $panel;
        color: $text;
        border: solid $primary;
        overflow-y: auto;
    }
    
    #status {
        height: 100%;
        min-height: 12;
        background: $panel;
        color: $text;
        border: solid $primary;
        overflow-y: auto;
    }
    """
    
    # Define key bindings
    BINDINGS = [
        ("a", "pan_left", "Pan Left"),
        ("d", "pan_right", "Pan Right"),
        ("w", "tilt_up", "Tilt Up"),
        ("s", "tilt_down", "Tilt Down"),
        ("c", "center", "Center"),
        ("r", "toggle_recording", "Record"),
        ("p", "toggle_preview", "Preview"),
        ("q", "quit", "Quit"),
    ]
    
    def __init__(self, components=None):
        super().__init__()
        self.components = components or {}
        self.recording = False
        self.preview_mode = "terminal"
        self.handler = None
        self.running = True
        self.out = None
        
    def compose(self):
        """Create app layout"""
        yield Header("Pixy2 Video Servo Control")
        yield ControlsWidget(id="controls")
        yield PreviewWidget(id="preview")
        yield StatusWidget(id="status")
    
    def on_mount(self):
        """Called when the app is mounted"""
        # Display initial status
        self.query_one(StatusWidget).update_status([
            "Starting Textual UI...",
            "Press 'q' to quit"
        ])
        
        # Initialize components if available
        if self.components:
            self.initialize_components()
        else:
            # Create test pattern if no components
            self.create_test_pattern()
    
    def initialize_components(self):
        """Initialize components for servo control."""
        # Update status to show initialization
        self.query_one(StatusWidget).update_status(["Initializing components..."])
        
        # Log component information for debugging
        import logging
        logging.info(f"Components available: {list(self.components.keys())}")
        
        if 'frame_buffer' in self.components:
            logging.info("Frame buffer found in components")
        else:
            logging.warning("No frame buffer in components!")
        
        if 'pan_controller' in self.components and 'tilt_controller' in self.components:
            logging.info("Servo controllers found in components")
        else:
            logging.warning("Servo controllers missing from components!")
        
        # Start a background worker to handle servo updates
        self.start_capture_loop()
    
    def create_test_pattern(self):
        """Create a test pattern for preview."""
        # Create a simple test pattern
        width, height = 320, 240
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Draw a colorful test pattern
        for y in range(height):
            for x in range(width):
                frame[y, x, 0] = x % 256  # Blue
                frame[y, x, 1] = y % 256  # Green
                frame[y, x, 2] = (x + y) % 256  # Red
        
        # Draw text on the image
        cv2.putText(
            frame, 
            "Textual UI Test Pattern", 
            (20, 30), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.7, 
            (255, 255, 255), 
            2
        )
        
        # Update the preview widget
        self.query_one(PreviewWidget).update_frame(frame)
        
        # Update status
        self.query_one(StatusWidget).update_status([
            "Test Pattern Mode",
            "No servo components available",
            "Press keys to see controls highlight",
            "Press 'p' to toggle preview mode",
            "Press 'q' to quit"
        ])
    
    def start_capture_loop(self):
        """Start the main capture and control loop in a worker"""
        if not self.components:
            return
            
        # Start the capture loop in a separate thread
        self.capture_thread = threading.Thread(target=self._capture_loop)
        self.capture_thread.daemon = True
        self.capture_thread.start()
    
    def _capture_loop(self):
        """Main capture and control loop running in a separate thread"""
        import time
        import cv2
        import numpy as np
        import logging
        
        try:
            # Skip if components aren't available
            if not self.components:
                return
            
            # Unpack components if they exist
            if 'frame_buffer' in self.components:
                frame_buffer = self.components['frame_buffer']
                FRAME_WIDTH = self.components.get('FRAME_WIDTH', 320)
                FRAME_HEIGHT = self.components.get('FRAME_HEIGHT', 240)
                
                # Get other components
                pan_controller = self.components.get('pan_controller')
                tilt_controller = self.components.get('tilt_controller')
                
                # Initialize loop variables
                last_update = time.time()
                frames_processed = 0
                last_error_time = 0
                error_count = 0
                
                # Import pixy with suppression if available
                try:
                    from video_servo_interface import pixy, suppress_pixy_output, init_pixy_with_suppression
                    has_pixy = True
                    
                    # CRITICAL: Properly initialize Pixy camera for video capture
                    logging.info("Initializing Pixy camera for video capture")
                    try:
                        # Set debug level to false
                        pixy.set_debug(False)
                        logging.info("Set pixy debug to False")
                        
                        # Initialize Pixy2 with all debug suppressed
                        logging.info("Initializing Pixy2...")
                        init_result = init_pixy_with_suppression()
                        if init_result < 0:
                            logging.error(f"Failed to initialize Pixy2 with error code: {init_result}")
                            raise Exception(f"Pixy2 initialization failed with code: {init_result}")
                        
                        logging.info(f"Pixy2 initialized successfully with result: {init_result}")
                        
                        # Switch to video mode
                        logging.info("Switching Pixy to video mode")
                        with suppress_pixy_output():
                            program_result = pixy.change_prog("video")
                            if program_result < 0:
                                logging.error(f"Failed to switch to video mode: {program_result}")
                                raise Exception(f"Failed to switch to video mode: {program_result}")
                        
                        # Stop any running program to ensure clean state
                        logging.info("Stopping current Pixy program")
                        with suppress_pixy_output():
                            pixy.stop()
                        
                        # Get frame dimensions
                        with suppress_pixy_output():
                            FRAME_WIDTH = pixy.get_raw_frame_width()
                            FRAME_HEIGHT = pixy.get_raw_frame_height()
                            logging.info(f"Frame dimensions: {FRAME_WIDTH}x{FRAME_HEIGHT}")
                            
                        # Create frame buffer
                        frame_buffer = pixy.RawFrame(FRAME_WIDTH * FRAME_HEIGHT)
                        logging.info("Created frame buffer")
                        
                        # Small delay to ensure camera is ready
                        time.sleep(0.1)
                    except Exception as init_error:
                        logging.error(f"Error initializing Pixy camera: {init_error}")
                        import traceback
                        logging.error(traceback.format_exc())
                        has_pixy = False
                        self.create_test_pattern()
                        
                except ImportError:
                    has_pixy = False
                    logging.warning("Pixy module not available, using test pattern instead")
                    self.create_test_pattern()
                
                # Main capture loop
                while self.running:
                    try:
                        if has_pixy:
                            # Capture a raw frame
                            with suppress_pixy_output():
                                frame_result = pixy.get_raw_frame(frame_buffer)
                                
                            if frame_result < 0:
                                # Log error but not too frequently
                                current_time = time.time()
                                if current_time - last_error_time > 1.0:
                                    logging.error(f"Error getting raw frame: {frame_result}")
                                    last_error_time = current_time
                                    error_count += 1
                                
                                # Try to re-initialize if error persists
                                if error_count > 5 and frame_result == -10:  # Connection error
                                    logging.warning("Multiple frame errors, attempting to reinitialize Pixy")
                                    try:
                                        with suppress_pixy_output():
                                            pixy.stop()
                                            time.sleep(0.1)
                                            pixy.change_prog("video")
                                            time.sleep(0.1)
                                    except Exception as reinit_error:
                                        logging.error(f"Error reinitializing Pixy: {reinit_error}")
                                    error_count = 0
                                
                                time.sleep(0.1)  # Short delay before retry
                                continue
                            
                            # Reset error count on success
                            error_count = 0
                            
                            # Convert raw frame to RGB using bayer_to_rgb
                            try:
                                # Import bayer_to_rgb function if available
                                try:
                                    from video_servo_interface import bayer_to_rgb
                                    # Convert directly from RawFrame to RGB
                                    frame_rgb = bayer_to_rgb(frame_buffer, FRAME_WIDTH, FRAME_HEIGHT)
                                    # Convert to BGR for OpenCV compatibility
                                    frame_rgb = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                                    logging.debug("Successfully converted frame using bayer_to_rgb")
                                except ImportError:
                                    logging.warning("bayer_to_rgb function not available, using fallback method")
                                    # Fallback to manual conversion
                                    frame_np = np.zeros(FRAME_WIDTH * FRAME_HEIGHT, dtype=np.uint8)
                                    for i in range(min(FRAME_WIDTH * FRAME_HEIGHT, len(frame_np))):
                                        try:
                                            frame_np[i] = frame_buffer[i]
                                        except Exception as e:
                                            logging.error(f"Error accessing RawFrame at index {i}: {e}")
                                            break
                                    # Reshape to 2D
                                    frame_np = frame_np.reshape((FRAME_HEIGHT, FRAME_WIDTH))
                                    # Convert to BGR for OpenCV compatibility
                                    frame_rgb = cv2.cvtColor(frame_np, cv2.COLOR_GRAY2BGR)
                            except Exception as e:
                                logging.error(f"Error converting frame buffer: {e}")
                                logging.error(f"Frame buffer type: {type(frame_buffer)}")
                                logging.error(f"Frame buffer attributes: {dir(frame_buffer)}")
                                time.sleep(0.1)  # Short delay before retry
                                continue
                            
                            # Log occasional frame details for debugging
                            frames_processed += 1
                            if frames_processed % 30 == 0:  # Log every 30 frames
                                logging.info(f"Frame details: shape={frame_rgb.shape}, dtype={frame_rgb.dtype}, frames_processed={frames_processed}")
                            
                            # Process servo control (update servo positions)
                            current_pan = self.components.get('current_pan', 500)
                            current_tilt = self.components.get('current_tilt', 500)
                            target_pan = self.components.get('target_pan', 500)
                            target_tilt = self.components.get('target_tilt', 500)
                            
                            # Calculate new servo positions using PID controllers
                            new_pan = int(pan_controller.update()) if pan_controller else current_pan
                            new_tilt = int(tilt_controller.update()) if tilt_controller else current_tilt
                            
                            # Update positions if they've changed
                            if new_pan != current_pan or new_tilt != current_tilt:
                                try:
                                    with suppress_pixy_output():
                                        pixy.set_servos(new_pan, new_tilt)
                                    
                                    # Update stored positions
                                    self.components['current_pan'] = new_pan
                                    self.components['current_tilt'] = new_tilt
                                    
                                    # Update movement state if available
                                    try:
                                        from video_servo_interface import movement_state
                                        movement_state['pan']['last_position'] = new_pan
                                        movement_state['pan']['last_update'] = time.time()
                                        movement_state['tilt']['last_position'] = new_tilt
                                        movement_state['tilt']['last_update'] = time.time()
                                    except (ImportError, KeyError):
                                        pass
                                except Exception as e:
                                    logging.error(f"Error setting servo positions: {e}")
                            
                            # Prepare status lines for display
                            status_lines = [
                                f"Pan: {new_pan}/1000 (target: {target_pan})",
                                f"Tilt: {new_tilt}/1000 (target: {target_tilt})",
                                f"FPS: {1.0 / max(0.001, time.time() - last_update):.1f}",
                                f"Recording: {'Yes' if self.recording else 'No'}"
                            ]
                            
                            # Update the UI with the frame and status - use call_from_thread for thread safety
                            try:
                                self.call_from_thread(
                                    self.query_one(PreviewWidget).update_frame,
                                    frame_rgb
                                )
                                
                                self.call_from_thread(
                                    self.query_one(StatusWidget).update_status,
                                    status_lines
                                )
                            except Exception as ui_error:
                                logging.error(f"Error updating UI: {ui_error}")
                            
                            # Handle recording if active
                            if self.recording and hasattr(self, 'out') and self.out:
                                try:
                                    self.out.write(frame_rgb)
                                except Exception as rec_error:
                                    logging.error(f"Error writing to video: {rec_error}")
                            
                            # Update timing variables
                            last_update = time.time()
                        else:
                            # No Pixy module, just update with test pattern periodically
                            time.sleep(0.1)
                            
                    except Exception as e:
                        logging.error(f"Error in capture loop iteration: {e}")
                        import traceback
                        logging.error(traceback.format_exc())
                        time.sleep(0.1)  # Short delay before retry
            else:
                # No frame buffer, use test pattern instead
                self.create_test_pattern()
                
        except Exception as e:
            # Update status with error
            logging.error(f"Fatal error in capture loop: {e}")
            import traceback
            logging.error(traceback.format_exc())
            
            self.call_from_thread(
                self.query_one(StatusWidget).update_status,
                [f"ERROR: Capture loop failed: {str(e)}"]
            )
    
    def on_key(self, event: events.Key) -> None:
        """Handle raw key events for servo control and highlighting active keys."""
        # Get the controls widget
        controls = self.query_one(ControlsWidget)
        
        # Highlight the key when pressed
        if event.key in "awsdcrpq":
            controls.activate_key(event.key)
            
            # Schedule removal of highlighting after a short delay
            def remove_highlight():
                controls.deactivate_key(event.key)
            
            # Schedule the removal after 0.2 seconds
            self.set_timer(0.2, remove_highlight)
        
        # Direct servo control for the movement keys
        try:
            # Get current positions
            current_pan = self.components.get('current_pan', 500)
            current_tilt = self.components.get('current_tilt', 500)
            
            # Calculate new positions based on key
            new_pan, new_tilt = current_pan, current_tilt
            step = 20  # Movement step size
            
            # Process key and calculate new positions
            if event.key == "a":  # Pan left
                new_pan = max(0, current_pan - step)
                status_message = f"Pan left: {current_pan} -> {new_pan}"
            elif event.key == "d":  # Pan right
                new_pan = min(1000, current_pan + step)
                status_message = f"Pan right: {current_pan} -> {new_pan}"
            elif event.key == "w":  # Tilt up
                new_tilt = max(0, current_tilt - step)
                status_message = f"Tilt up: {current_tilt} -> {new_tilt}"
            elif event.key == "s":  # Tilt down
                new_tilt = min(1000, current_tilt + step)
                status_message = f"Tilt down: {current_tilt} -> {new_tilt}"
            elif event.key == "c":  # Center
                new_pan, new_tilt = 500, 500
                status_message = "Centered servos"
            else:
                # No servo movement for other keys
                return
            
            # Import pixy with suppression if needed
            if not hasattr(self, '_has_pixy_checked'):
                try:
                    from video_servo_interface import pixy, suppress_pixy_output
                    self._has_pixy = True
                    self._pixy = pixy
                    self._suppress_pixy_output = suppress_pixy_output
                except ImportError:
                    self._has_pixy = False
                self._has_pixy_checked = True
            
            # Apply to servos directly if pixy is available
            if hasattr(self, '_has_pixy') and self._has_pixy:
                with self._suppress_pixy_output():
                    result = self._pixy.set_servos(int(new_pan), int(new_tilt))
                    
                    # Update component states
                    self.components['current_pan'] = new_pan
                    self.components['current_tilt'] = new_tilt
                    self.components['target_pan'] = new_pan
                    self.components['target_tilt'] = new_tilt
                    
                    # Update status
                    self.query_one(StatusWidget).update_status([
                        status_message,
                        f"Applied servo positions: pan={new_pan}, tilt={new_tilt}"
                    ])
            else:
                # Update status even in test mode
                self.query_one(StatusWidget).update_status([
                    status_message + " (Test Mode)",
                    "Pixy module not available for direct servo control"
                ])
                
        except Exception as e:
            # Log error and update status
            import traceback
            traceback.print_exc()
            self.query_one(StatusWidget).update_status([
                f"Error controlling servo: {str(e)}",
                "Check connections and try again"
            ])
    
    # Action handlers for key bindings
    def action_pan_left(self):
        """Pan the camera left."""
        if 'pan_controller' in self.components:
            pan_controller = self.components['pan_controller']
            current_pan = self.components.get('target_pan', 500)
            new_target = max(current_pan - 20, 0)
            self.components['target_pan'] = new_target
            pan_controller.set_target(new_target)
            
            # Update status
            self.query_one(StatusWidget).update_status([
                f"Pan Left: {self.components['target_pan']}",
                f"Tilt: {self.components.get('target_tilt', 500)}"
            ])
        else:
            self.query_one(StatusWidget).update_status(["Pan Left (Test Mode)"])
    
    def action_pan_right(self):
        """Pan the camera right."""
        if 'pan_controller' in self.components:
            pan_controller = self.components['pan_controller']
            current_pan = self.components.get('target_pan', 500)
            new_target = min(current_pan + 20, 1000)
            self.components['target_pan'] = new_target
            pan_controller.set_target(new_target)
            
            # Update status
            self.query_one(StatusWidget).update_status([
                f"Pan Right: {self.components['target_pan']}",
                f"Tilt: {self.components.get('target_tilt', 500)}"
            ])
        else:
            self.query_one(StatusWidget).update_status(["Pan Right (Test Mode)"])
    
    def action_tilt_up(self):
        """Tilt the camera up."""
        if 'tilt_controller' in self.components:
            tilt_controller = self.components['tilt_controller']
            current_tilt = self.components.get('target_tilt', 500)
            new_target = max(current_tilt - 20, 0)
            self.components['target_tilt'] = new_target
            tilt_controller.set_target(new_target)
            
            # Update status
            self.query_one(StatusWidget).update_status([
                f"Pan: {self.components.get('target_pan', 500)}",
                f"Tilt Up: {self.components['target_tilt']}"
            ])
        else:
            self.query_one(StatusWidget).update_status(["Tilt Up (Test Mode)"])
    
    def action_tilt_down(self):
        """Tilt the camera down."""
        if 'tilt_controller' in self.components:
            tilt_controller = self.components['tilt_controller']
            current_tilt = self.components.get('target_tilt', 500)
            new_target = min(current_tilt + 20, 1000)
            self.components['target_tilt'] = new_target
            tilt_controller.set_target(new_target)
            
            # Update status
            self.query_one(StatusWidget).update_status([
                f"Pan: {self.components.get('target_pan', 500)}",
                f"Tilt Down: {self.components['target_tilt']}"
            ])
        else:
            self.query_one(StatusWidget).update_status(["Tilt Down (Test Mode)"])
    
    def action_center(self):
        """Center the camera."""
        if 'pan_controller' in self.components and 'tilt_controller' in self.components:
            # Get the center position
            center_position = 500  # Default center position
            
            # Set both controllers to center
            self.components['target_pan'] = center_position
            self.components['target_tilt'] = center_position
            self.components['pan_controller'].set_target(center_position)
            self.components['tilt_controller'].set_target(center_position)
            
            # Update status
            self.query_one(StatusWidget).update_status([
                "Servos centered",
                f"Pan: {center_position}",
                f"Tilt: {center_position}"
            ])
        else:
            self.query_one(StatusWidget).update_status(["Center (Test Mode)"])
    
    def action_toggle_recording(self):
        """Toggle recording state."""
        self.recording = not self.recording
        
        if self.recording:
            self.query_one(StatusWidget).update_status(["Recording started"])
            # Actual recording logic would go here
        else:
            self.query_one(StatusWidget).update_status(["Recording stopped"])
    
    def action_toggle_preview(self):
        """Toggle preview mode."""
        # Cycle through modes: normal -> terminal -> off -> normal
        modes = ["normal", "terminal", "off"]
        current_idx = modes.index(self.preview_mode) if self.preview_mode in modes else 0
        next_idx = (current_idx + 1) % len(modes)
        self.preview_mode = modes[next_idx]
        
        # Update preview widget
        self.query_one(PreviewWidget).set_preview_mode(self.preview_mode)
        
        # Update status
        self.query_one(StatusWidget).update_status([f"Preview mode: {self.preview_mode}"])
    
    def action_quit(self):
        """Quit the application."""
        self.running = False
        self.exit()

class TextualTerminalHandler:
    """Textual-based terminal handler for the video servo interface."""
    
    def __init__(self, initialized_components=None):
        """Initialize the Textual-based terminal handler."""
        # Store pre-initialized components if provided
        self.components = initialized_components or {}
        
        # Use safer import with fallback
        try:
            from video_servo_interface import CONFIG
            self.config = CONFIG
        except (ImportError, AttributeError):
            # Fallback configuration if import fails
            self.config = {
                'terminal': {
                    'refresh_rate': 2,
                    'quality': {
                        'default_level': 'low',
                        'target_fps': 10,
                        'adaptive': True
                    }
                }
            }
        
        self.app = None
        self.status_line = ""
        self.interface_shown = False
        self._suppress_output = False
        self.last_preview_frame = None
        self.preview_mode = "terminal"
        self.log_file_name = ""
        
        # Performance tracking
        self.last_render_time = 0
        self.processing_times = []  # Track last 10 frames for rolling average
        self.last_terminal_update = 0
        
        # Quality settings
        self.quality_level = "low"  # Start with low quality for safety
        self.target_fps = 10.0
        
        # Frame skipping for optimization
        self.skip_frames = False
        self.frame_count = 0
        
        # Terminal detection
        self.is_ghostty = 'GHOSTTY_RESOURCES_DIR' in os.environ
        if self.is_ghostty:
            self.target_fps = 12.0  # Can handle higher FPS
        
        # Get refresh rate from config
        self.refresh_rate = self.config.get('terminal', {}).get('refresh_rate', 2)
        
        # Setup app definition but don't start it yet
        self._setup_app()
    
    def _setup_app(self):
        """Set up the Textual app."""
        try:
            # Store a reference to the ServoApp class
            self.AppClass = ServoApp
            
            # Store the component references for later use
            self.app_components = self.components
            
        except Exception as e:
            import logging
            import traceback
            logging.error(f"Error setting up Textual app: {e}")
            logging.error(traceback.format_exc())
            self.AppClass = None
    
    def get_quality_params(self):
        """Get rendering parameters based on quality level"""
        if self.quality_level == "low":
            return {
                "width": 40, "height": 20,
                "is_unicode": False, "is_8color": True,
                "is_256color": False, "is_truecolor": False
            }
        elif self.quality_level == "high":
            return {
                "width": 80, "height": 40,
                "is_unicode": True, "is_8color": False,
                "is_256color": False, "is_truecolor": True
            }
        else:  # medium
            return {
                "width": 60, "height": 30,
                "is_unicode": True, "is_8color": False,
                "is_256color": True, "is_truecolor": False
            }
    
    def suppress_output(self, suppress=True):
        """Control whether output is displayed."""
        self._suppress_output = suppress
    
    def clear_screen(self):
        """Clear the terminal screen."""
        self.interface_shown = False
        if self.app:
            try:
                self.app.exit()
                self.app = None
            except Exception:
                pass
    
    def show_interface(self, log_file):
        """Show the initial interface."""
        import logging
        self.log_file_name = log_file  # Store for later use
        
        # Debug components before showing interface
        self.debug_components()
        
        if not self.interface_shown and not self._suppress_output:
            try:
                if self.AppClass:
                    # Create app instance with components
                    try:
                        self.app = self.AppClass(components=self.app_components)
                        self.app.handler = self
                        
                        # Set interface as shown before running to prevent multiple starts
                        self.interface_shown = True
                        logging.info("Starting Textual UI...")
                        
                        # Run the app in the main thread - this will block until app exits
                        self.app.run()
                    except Exception as e:
                        logging.error(f"Error creating or running Textual app: {e}")
                        import traceback
                        logging.error(traceback.format_exc())
                        self.interface_shown = False
                else:
                    logging.error("App class not available, cannot show interface")
            except Exception as e:
                logging.error(f"Error in show_interface: {e}")
                import traceback
                logging.error(traceback.format_exc())
    
    def _query_widget_with_retry(self, widget_selector, max_retries=3, retry_delay=0.2):
        """Query a widget with retries if not found."""
        if not self.app or not hasattr(self.app, "query_one"):
            return None
        
        for i in range(max_retries):
            try:
                # Try to query by class name if a class is provided, otherwise by ID
                if isinstance(widget_selector, str):
                    widget = self.app.query_one(f"#{widget_selector}")
                else:
                    widget = self.app.query_one(widget_selector)
                return widget
            except Exception:
                import time
                import logging
                if i < max_retries - 1:  # Don't wait on the last attempt
                    logging.debug(f"Widget {widget_selector} not found, retrying... ({i+1}/{max_retries})")
                    time.sleep(retry_delay)
                else:
                    logging.warning(f"Widget {widget_selector} not found after {max_retries} attempts")
        
        return None
    
    def update_status(self, status):
        """Update the status line."""
        if not self._suppress_output:
            self.status_line = status
            
            # Use retry mechanism for widget query
            status_widget = self._query_widget_with_retry("status")
            if status_widget:
                try:
                    status_widget.update(status)
                except Exception:
                    pass
    
    def show_message(self, message):
        """Show a temporary message without disturbing status."""
        if not self._suppress_output:
            # Temporarily show message in status area
            status_widget = self._query_widget_with_retry("status")
            if status_widget:
                try:
                    current_status = status_widget.renderable
                    status_widget.update(f"{message}\n\n{current_status}")
                    
                    # Use a timer to restore the original status after 2 seconds
                    def restore_status():
                        status_widget = self._query_widget_with_retry("status")
                        if status_widget:
                            try:
                                status_widget.update(self.status_line)
                            except Exception:
                                pass
                    
                    threading.Timer(2.0, restore_status).start()
                except Exception:
                    pass
    
    def set_preview_mode(self, mode):
        """Set the preview mode."""
        self.preview_mode = mode
        
        if self.app:
            try:
                # Update the preview widget
                preview_widget = self._query_widget_with_retry(PreviewWidget)
                if preview_widget:
                    preview_widget.set_preview_mode(mode)
                    
                # Also update status widget
                status_widget = self._query_widget_with_retry(StatusWidget)
                if status_widget:
                    status_widget.update_status([f"Preview mode changed to: {mode}"])
            except Exception as e:
                import logging
                logging.error(f"Error setting preview mode: {e}")
                import traceback
                logging.error(traceback.format_exc())

    def set_performance_mode(self, enabled=True):
        """Set performance mode (minimal terminal output)"""
        if enabled != getattr(self, 'performance_mode', False):
            self.performance_mode = enabled
            # Adjust refresh rate and quality based on performance mode
            if enabled:
                self.refresh_rate = 1  # Reduce refresh rate
                self.quality_level = "low"  # Use low quality rendering
            else:
                self.refresh_rate = self.config.get('terminal', {}).get('refresh_rate', 2)
                self.quality_level = self.config.get('terminal', {}).get('quality', {}).get('default_level', 'medium')

    def render_preview(self, frame, status_lines):
        """Render the preview frame and status info to the terminal."""
        if not self.interface_shown or self._suppress_output:
            return
        
        import logging
        import time
        
        # Store the frame for later use
        self.last_preview_frame = frame
        
        # Track processing time
        start_time = time.time()
        
        # Don't render too frequently to avoid terminal flickering
        if time.time() - self.last_terminal_update < (1.0 / self.refresh_rate):
            return
        
        # Update app widgets if possible
        if self.app and frame is not None:
            try:
                # Update the preview widget with the new frame
                preview_widget = self._query_widget_with_retry(PreviewWidget)
                if preview_widget:
                    preview_widget.update_frame(frame)
                
                # Update status widget with the status lines
                status_widget = self._query_widget_with_retry(StatusWidget)
                if status_widget:
                    status_widget.update_status(status_lines)
                
                # Update timestamp for rate limiting
                self.last_terminal_update = time.time()
                
                # Track performance
                render_time = time.time() - start_time
                self.processing_times.append(render_time)
                if len(self.processing_times) > 10:
                    self.processing_times.pop(0)
                
            except Exception as e:
                logging.error(f"Error updating Textual UI: {e}")
                import traceback
                logging.error(traceback.format_exc())
        
        # Handle inactive preview modes
        if self.preview_mode in ["normal", "off"] and self.last_preview_frame is not None:
            try:
                # Show inactive preview for other modes
                gray_frame = cv2.cvtColor(self.last_preview_frame, cv2.COLOR_BGR2GRAY)
                rgb_gray = cv2.cvtColor(gray_frame, cv2.COLOR_GRAY2RGB)
                resized_frame = cv2.resize(rgb_gray, (60, 30))
                
                # Convert with lower quality for performance
                output = climage.convert_array(
                    resized_frame,
                    is_unicode=False,
                    is_8color=True,
                    is_256color=False,
                    is_truecolor=False
                )
                
                # Add [INACTIVE] to the status content
                inactive_status = f"{status_lines[0]} [INACTIVE]"
                
                # Update preview and status widgets
                preview_widget = self._query_widget_with_retry("preview")
                status_widget = self._query_widget_with_retry("status")
                
                if preview_widget:
                    try:
                        preview_widget.update(output)
                    except Exception as e:
                        import logging
                        logging.error(f"Error updating inactive preview: {str(e)}")
                        
                if status_widget:
                    try:
                        status_widget.update(inactive_status)
                    except Exception as e:
                        import logging
                        logging.error(f"Error updating inactive status: {str(e)}")
            except Exception as e:
                import logging
                logging.error(f"Inactive preview render error: {str(e)}")

    def debug_components(self):
        """Log debug information about available components."""
        import logging
        
        logging.info("=== TextualTerminalHandler Debug Info ===")
        logging.info(f"Interface shown: {self.interface_shown}")
        logging.info(f"App initialized: {self.app is not None}")
        logging.info(f"Preview mode: {self.preview_mode}")
        
        if hasattr(self, 'app_components'):
            logging.info(f"Components available: {list(self.app_components.keys())}")
            
            if 'frame_buffer' in self.app_components:
                logging.info("Frame buffer found")
                
                # Check if frame buffer is valid
                try:
                    frame_buffer = self.app_components['frame_buffer']
                    buffer_size = len(frame_buffer)
                    logging.info(f"Frame buffer size: {buffer_size}")
                except Exception as e:
                    logging.error(f"Error accessing frame buffer: {e}")
            
            if 'pan_controller' in self.app_components:
                logging.info("Pan controller found")
                try:
                    target = self.app_components['pan_controller'].target
                    logging.info(f"Pan target: {target}")
                except Exception as e:
                    logging.error(f"Error accessing pan controller: {e}")
        else:
            logging.warning("No app_components available!")
        
        logging.info("=======================================") 