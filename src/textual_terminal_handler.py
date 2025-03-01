"""
Textual-based terminal UI handler for video servo interface.
"""

import os
import cv2
import climage
import threading
import time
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
        
    def update_frame(self, frame):
        """Update the frame to display."""
        if frame is not None:
            self.frame = frame.copy()
            self.refresh()
    
    def set_preview_mode(self, mode):
        """Set the preview mode."""
        self.preview_mode = mode
        self.refresh()
    
    def render(self):
        """Render the current frame."""
        if self.frame is None or self.preview_mode == "off":
            return Panel(
                Align.center("[No preview available]", vertical="middle"),
                title="Preview",
                border_style="blue"
            )
        
        if self.preview_mode == "terminal":
            try:
                # Convert frame to RGB
                rgb_frame = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)
                
                # Get terminal size for appropriate sizing
                try:
                    term_width, term_height = os.get_terminal_size()
                    width = min(60, term_width - 20)
                    height = min(30, term_height - 15)
                except (OSError, AttributeError):
                    # Fallback if terminal size can't be determined
                    width, height = 40, 20
                
                # Resize the frame
                resized_frame = cv2.resize(rgb_frame, (width, height))
                
                # Convert to ASCII/ANSI art
                output_str = climage.convert_array(
                    resized_frame,
                    is_unicode=True,
                    is_8color=False,
                    is_256color=True,
                    is_truecolor=False
                )
                
                return Panel(
                    output_str,
                    title="Preview",
                    border_style="green"
                )
            except Exception as e:
                return Panel(
                    f"Error rendering preview: {str(e)}",
                    title="Preview Error",
                    border_style="red"
                )
        else:
            return Panel(
                Align.center(f"Preview mode: {self.preview_mode}", vertical="middle"),
                title="Preview",
                border_style="yellow"
            )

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
        
    def compose(self):
        """Create app layout"""
        yield Header("Pixy2 Video Servo Control")
        yield ControlsWidget(id="controls")
        yield PreviewWidget(id="preview")
        yield StatusWidget(id="status")
    
    def on_mount(self):
        """Called when the app is mounted"""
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
                
                # Import pixy with suppression if available
                try:
                    from video_servo_interface import pixy, suppress_pixy_output
                    has_pixy = True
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
                                logging.error(f"Error getting raw frame: {frame_result}")
                                time.sleep(0.1)  # Short delay before retry
                                continue
                            
                            # Convert raw frame to NumPy array and reshape to 2D
                            frame_np = np.frombuffer(frame_buffer, dtype=np.uint8)
                            frame_np = frame_np[:FRAME_WIDTH * FRAME_HEIGHT].reshape((FRAME_HEIGHT, FRAME_WIDTH))
                            
                            # Convert to RGB format (repeat the grayscale channel for RGB)
                            frame_rgb = cv2.cvtColor(frame_np, cv2.COLOR_GRAY2BGR)
                            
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
                            
                            # Update the UI with the frame and status
                            self.call_from_thread(
                                self.query_one(PreviewWidget).update_frame,
                                frame_rgb
                            )
                            
                            self.call_from_thread(
                                self.query_one(StatusWidget).update_status,
                                status_lines
                            )
                            
                            # Handle recording if active
                            if self.recording and hasattr(self, 'out') and self.out:
                                self.out.write(frame_rgb)
                            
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
        """Handle raw key events for highlighting active keys."""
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
    
    # Action handlers for key bindings
    def action_pan_left(self):
        """Pan the camera left."""
        if 'pan_controller' in self.components:
            pan_controller = self.components['pan_controller']
            self.components['target_pan'] = max(self.components.get('target_pan', 500) - 20, 0)
            pan_controller.set_target(self.components['target_pan'])
            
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
            self.components['target_pan'] = min(self.components.get('target_pan', 500) + 20, 1000)
            pan_controller.set_target(self.components['target_pan'])
            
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
            self.components['target_tilt'] = max(self.components.get('target_tilt', 500) - 20, 0)
            tilt_controller.set_target(self.components['target_tilt'])
            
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
            self.components['target_tilt'] = min(self.components.get('target_tilt', 500) + 20, 1000)
            tilt_controller.set_target(self.components['target_tilt'])
            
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
        """Set up and start the Textual app in a separate thread."""
        try:
            # Define the Textual app class internally
            class ServoApp(App):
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
                
                # Store handler reference for updating content
                handler = None
                
                # Store references to program components
                servo_components = None
                
                # Store recording state
                recording = False
                audio_path = None
                video_path = None
                out = None
                
                def compose(self):
                    """Create app layout"""
                    try:
                        yield Static("=== Pixy2 Video Servo Control ===", id="header")
                        
                        controls_text = (
                            "Controls (work in both terminal and video window):\n"
                            "  a/d : Pan left/right\n"
                            "  w/s : Tilt up/down\n"
                            "  c   : Center servos\n"
                            "  r   : Toggle recording\n"
                            "  p   : Toggle preview (normal > terminal > off)\n"
                            "  q   : Quit"
                        )
                        yield Static(controls_text, id="controls")
                        
                        yield Static("Preview will appear here", id="preview")
                        yield Static("Status information will appear here", id="status")
                    except Exception as e:
                        import logging
                        logging.error(f"Error in compose: {e}")
                        # Fallback minimal UI
                        yield Static("ERROR: Failed to create UI", id="header")
                
                def on_mount(self):
                    """Called when the app is mounted"""
                    import logging
                    logging.info("ServoApp mounted successfully")
                    
                    # Start device initialization in background worker
                    self.initialize_devices()
                
                async def initialize_devices(self):
                    """Initialize all devices in background worker"""
                    import logging
                    from functools import partial
                    import threading
                    import asyncio
                    
                    # Update status to show initialization is in progress
                    status_widget = self.query_one("#status", Static)
                    status_widget.update("Initializing devices...")
                    
                    try:
                        # Run device initialization in a separate thread to not block UI
                        loop = asyncio.get_event_loop()
                        
                        # Create a future to track when initialization is complete
                        self.init_complete = asyncio.Future()
                        
                        # Run device initialization in thread pool
                        await loop.run_in_executor(None, self._initialize_devices_thread)
                        
                        # Wait for initialization to complete
                        await self.init_complete
                        
                        # Setup keyboard event handlers
                        self.setup_key_handlers()
                        
                        # Start the main capture and control loop
                        self.start_capture_loop()
                        
                        logging.info("Device initialization complete")
                        status_widget.update("Ready - all devices initialized")
                        
                    except Exception as e:
                        logging.error(f"Error initializing devices: {e}")
                        import traceback
                        logging.error(traceback.format_exc())
                        status_widget.update(f"ERROR: Failed to initialize devices: {str(e)}")
                
                def _initialize_devices_thread(self):
                    """Run device initialization in a separate thread"""
                    import logging
                    import traceback
                    from video_servo_interface import (
                        ensure_output_dir, ensure_audio_permissions, select_audio_device, 
                        AudioRecorder, MediaTimestampGenerator, SynchronizedMediaHandler,
                        CONFIG, pixy, suppress_pixy_output, PID_Controller, init_pixy_with_suppression,
                        PIXY_RCS_CENTER_POSITION, movement_state
                    )
                    import time
                    import asyncio
                    
                    try:
                        # Use pre-initialized components if available
                        if self.components:
                            logging.info("Using pre-initialized components")
                            self.servo_components = self.components
                            
                            # Signal that initialization is complete
                            loop = asyncio.new_event_loop()
                            asyncio.set_event_loop(loop)
                            loop.run_until_complete(self._set_init_complete())
                            return
                        
                        # If no pre-initialized components, proceed with original initialization
                        logging.info("No pre-initialized components found, performing initialization")
                        
                        # Create a dict to store all components
                        components = {}
                        
                        # Ensure output directory exists
                        ensure_output_dir()
                        
                        # Initialize audio component early to avoid permission issues
                        audio_recorder = None
                        if CONFIG.get('audio', {}).get('enabled', True):
                            try:
                                ensure_audio_permissions()
                                audio_device = select_audio_device(CONFIG)
                                
                                # Update audio config with selected device
                                if audio_device is not None:
                                    CONFIG['audio']['device_index'] = audio_device
                                
                                audio_recorder = AudioRecorder(CONFIG)
                                logging.info(f"Audio recorder initialized with device {audio_device}")
                                components['audio_recorder'] = audio_recorder
                            except Exception as e:
                                logging.error(f"Error initializing audio: {e}")
                                logging.error(traceback.format_exc())
                                audio_recorder = None
                        
                        # Initialize timestamp generator
                        timestamp_gen = MediaTimestampGenerator()
                        synchronized_media = SynchronizedMediaHandler(timestamp_gen)
                        components['timestamp_gen'] = timestamp_gen
                        components['synchronized_media'] = synchronized_media
                        
                        # Explicitly check for audio permissions BEFORE any Pixy2 initialization
                        if CONFIG.get('audio', {}).get('enabled', False):
                            ensure_audio_permissions()
                        
                        # Disable debug output from Pixy2
                        pixy.set_debug(False)
                        
                        # Initialize Pixy2 with all debug suppressed
                        init_result = init_pixy_with_suppression()
                        if init_result < 0:
                            self.app.call_from_thread(
                                self._handle_init_error, 
                                f"Failed to initialize Pixy2 (code: {init_result})"
                            )
                            return
                            
                        # Switch to video mode
                        with suppress_pixy_output():
                            prog_result = pixy.change_prog("video")
                        if prog_result < 0:
                            self.app.call_from_thread(
                                self._handle_init_error, 
                                f"Failed to switch to video mode (code: {prog_result})"
                            )
                            return
                            
                        # Stop current program to allow raw frame capture
                        with suppress_pixy_output():
                            pixy.stop()
                            
                        # Get frame dimensions
                        with suppress_pixy_output():
                            FRAME_WIDTH = pixy.get_raw_frame_width()
                            FRAME_HEIGHT = pixy.get_raw_frame_height()
                        components['FRAME_WIDTH'] = FRAME_WIDTH
                        components['FRAME_HEIGHT'] = FRAME_HEIGHT
                        
                        self.app.call_from_thread(
                            self._update_status,
                            f"Frame dimensions: {FRAME_WIDTH}x{FRAME_HEIGHT}"
                        )
                            
                        # Allocate raw frame buffer
                        try:
                            frame_buffer = pixy.RawFrame(FRAME_WIDTH * FRAME_HEIGHT)
                            components['frame_buffer'] = frame_buffer
                        except Exception as e:
                            self.app.call_from_thread(
                                self._handle_init_error, 
                                f"Error allocating raw frame buffer: {str(e)}"
                            )
                            return
                            
                        # Initialize the PID controllers for pan and tilt
                        pan_controller = PID_Controller(
                            CONFIG.get('servo', {}).get('pan_gain', 400),
                            0, 0, True)
                        tilt_controller = PID_Controller(
                            CONFIG.get('servo', {}).get('tilt_gain', 500),
                            0, 0, True)
                        
                        components['pan_controller'] = pan_controller
                        components['tilt_controller'] = tilt_controller
                        
                        # Set initial servo positions
                        pan_controller.set_target(PIXY_RCS_CENTER_POSITION)
                        tilt_controller.set_target(PIXY_RCS_CENTER_POSITION)
                        
                        # Initialize positions
                        current_pan = PIXY_RCS_CENTER_POSITION
                        current_tilt = PIXY_RCS_CENTER_POSITION
                        target_pan = PIXY_RCS_CENTER_POSITION
                        target_tilt = PIXY_RCS_CENTER_POSITION
                        
                        components['current_pan'] = current_pan
                        components['current_tilt'] = current_tilt
                        components['target_pan'] = target_pan
                        components['target_tilt'] = target_tilt
                        
                        # Initialize movement state
                        movement_state['pan']['last_position'] = current_pan
                        movement_state['pan']['last_update'] = time.time()
                        movement_state['tilt']['last_position'] = current_tilt
                        movement_state['tilt']['last_update'] = time.time()
                        
                        # Set initial positions
                        self.app.call_from_thread(
                            self._update_status,
                            "Setting initial servo positions..."
                        )
                        
                        try:
                            pixy.set_servos(int(current_pan), int(current_tilt))
                            logging.info("Servos initialized successfully!")
                        except Exception as e:
                            self.app.call_from_thread(
                                self._handle_init_error, 
                                f"Error: Failed to set initial servo positions: {str(e)}"
                            )
                            return
                            
                        # Store all components for use in the app
                        self.servo_components = components
                        
                        # Signal that initialization is complete
                        loop = asyncio.new_event_loop()
                        asyncio.set_event_loop(loop)
                        loop.run_until_complete(self._set_init_complete())
                        
                    except Exception as e:
                        logging.error(f"Device initialization thread error: {e}")
                        logging.error(traceback.format_exc())
                        self.app.call_from_thread(
                            self._handle_init_error, 
                            f"Unexpected error during initialization: {str(e)}"
                        )
                
                async def _set_init_complete(self):
                    """Helper to set the initialization complete future"""
                    self.init_complete.set_result(True)
                
                def _handle_init_error(self, error_msg):
                    """Handle initialization errors"""
                    import logging
                    logging.error(error_msg)
                    
                    # Update status widget with error
                    status_widget = self.query_one("#status", Static)
                    status_widget.update(f"ERROR: {error_msg}")
                
                def _update_status(self, message):
                    """Update status from worker thread"""
                    status_widget = self.query_one("#status", Static)
                    status_widget.update(message)
                
                def setup_key_handlers(self):
                    """Set up keyboard event handlers"""
                    import logging
                    logging.info("Setting up key handlers")
                    # Key handlers will be auto-registered by Textual
                
                def on_key(self, event: events.Key) -> None:
                    """Handle key press events"""
                    import logging
                    import os
                    import cv2
                    from datetime import datetime
                    from video_servo_interface import ensure_output_dir, combine_audio_video, CONFIG
                    
                    # Skip if initialization isn't complete or components aren't available
                    if not hasattr(self, 'init_complete') or not self.init_complete.done() or not self.servo_components:
                        return
                    
                    key = event.key
                    logging.info(f"Key pressed: {key}")
                    
                    # Get components
                    components = self.servo_components
                    
                    # Handle key presses
                    if key == 'q':
                        # Quit application
                        self.running = False  # Stop the capture loop
                        self.exit()
                    elif key == 'a':
                        # Pan left
                        components['target_pan'] = max(components['target_pan'] - 20, 0)
                        components['pan_controller'].set_target(components['target_pan'])
                        self._update_status(f"Pan Left: {components['target_pan']}")
                    elif key == 'd':
                        # Pan right
                        components['target_pan'] = min(components['target_pan'] + 20, 1000)
                        components['pan_controller'].set_target(components['target_pan'])
                        self._update_status(f"Pan Right: {components['target_pan']}")
                    elif key == 'w':
                        # Tilt up
                        components['target_tilt'] = max(components['target_tilt'] - 20, 0)
                        components['tilt_controller'].set_target(components['target_tilt'])
                        self._update_status(f"Tilt Up: {components['target_tilt']}")
                    elif key == 's':
                        # Tilt down
                        components['target_tilt'] = min(components['target_tilt'] + 20, 1000)
                        components['tilt_controller'].set_target(components['target_tilt'])
                        self._update_status(f"Tilt Down: {components['target_tilt']}")
                    elif key == 'c':
                        # Center servos
                        from video_servo_interface import PIXY_RCS_CENTER_POSITION
                        components['target_pan'] = PIXY_RCS_CENTER_POSITION
                        components['target_tilt'] = PIXY_RCS_CENTER_POSITION
                        components['pan_controller'].set_target(components['target_pan'])
                        components['tilt_controller'].set_target(components['target_tilt'])
                        self._update_status("Servos centered")
                    elif key == 'r':
                        # Toggle recording
                        self.recording = not self.recording
                        
                        # Start new recording
                        if self.recording:
                            try:
                                # Generate timestamps for video and audio
                                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                                
                                # Create video file
                                self.video_path = os.path.join(ensure_output_dir(), f'video_servo_{timestamp}.mp4')
                                FRAME_WIDTH = components['FRAME_WIDTH']
                                FRAME_HEIGHT = components['FRAME_HEIGHT']
                                
                                self.out = cv2.VideoWriter(
                                    self.video_path, 
                                    cv2.VideoWriter_fourcc(*CONFIG['video']['codec']), 
                                    CONFIG['video']['fps'], 
                                    (FRAME_WIDTH, FRAME_HEIGHT)
                                )
                                
                                # Reset timestamp generator
                                if 'timestamp_gen' in components:
                                    components['timestamp_gen'].reset()
                                if 'synchronized_media' in components:
                                    components['synchronized_media'].clear()
                                
                                # Start audio recording if available
                                audio_recorder = components.get('audio_recorder')
                                if audio_recorder and CONFIG.get('audio', {}).get('enabled', False):
                                    self.audio_path = os.path.join(ensure_output_dir(), f'audio_servo_{timestamp}.wav')
                                    audio_recorder.start_recording(self.audio_path)
                                    self._update_status(f"Started recording to: {os.path.basename(self.video_path)} with audio")
                                else:
                                    self._update_status(f"Started recording to: {os.path.basename(self.video_path)}")
                            except Exception as e:
                                logging.error(f"Error starting recording: {e}")
                                self._update_status(f"Error starting recording: {str(e)}")
                                self.recording = False
                        else:
                            # Stop recording
                            try:
                                if self.out:
                                    self.out.release()
                                
                                # Stop audio recording if available
                                audio_recorder = components.get('audio_recorder')
                                if audio_recorder and audio_recorder.is_recording:
                                    audio_recorder.stop_recording()
                                    
                                    # Check audio file and combine
                                    if self.audio_path and os.path.exists(self.audio_path):
                                        audio_size = os.path.getsize(self.audio_path)
                                        self._update_status(f"Audio file created: {os.path.basename(self.audio_path)} ({audio_size} bytes)")
                                        
                                        # Combine audio and video
                                        combined_path = combine_audio_video(self.video_path, self.audio_path)
                                        if combined_path:
                                            self._update_status(f"Created combined video with audio: {os.path.basename(combined_path)}")
                                            
                                            # Clean up original files based on config
                                            if not CONFIG.get('debug', {}).get('keep_audio_files', False):
                                                try:
                                                    os.remove(self.audio_path)
                                                    os.remove(self.video_path)
                                                except Exception as e:
                                                    logging.error(f"Could not clean up original files: {e}")
                                    else:
                                        self._update_status(f"WARNING: Audio file not found after recording")
                                
                                self._update_status(f"Stopped recording: {os.path.basename(self.video_path) if self.video_path else 'unknown'}")
                            except Exception as e:
                                logging.error(f"Error stopping recording: {e}")
                                self._update_status(f"Error stopping recording: {str(e)}")
                    elif key == 'p':
                        # Toggle preview mode
                        if self.handler:
                            # Cycle through modes: normal -> terminal -> off -> normal
                            modes = ["normal", "terminal", "off"]
                            current_mode = self.handler.preview_mode
                            
                            try:
                                current_idx = modes.index(current_mode)
                                next_idx = (current_idx + 1) % len(modes)
                                next_mode = modes[next_idx]
                            except ValueError:
                                next_mode = modes[0]
                                
                            self.handler.set_preview_mode(next_mode)
                            self._update_status(f"Preview mode: {next_mode}")
                
                def handle_exception(self, exception: Exception) -> None:
                    """Override to handle exceptions more gracefully"""
                    import logging
                    import traceback
                    
                    # Log the exception
                    logging.error(f"ServoApp exception: {str(exception)}")
                    logging.error(traceback.format_exc())
                    
                    # Don't quit on exception, just log and continue
                    try:
                        # Try to update the status with the error
                        status_widget = self.query_one("status", Static)
                        status_widget.update(f"ERROR: {str(exception)}")
                    except Exception as e:
                        logging.error(f"Error updating status with exception: {str(e)}")
                    
                    # Continue running instead of crashing
                    return None
            
            # Store the app class
            self.AppClass = ServoApp
            self.app = None
        except Exception as e:
            import logging
            logging.error(f"Error in _setup_app: {e}")
            import traceback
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
        
        if not self.interface_shown and not self._suppress_output:
            try:
                if not self.app and self.AppClass:
                    # Create app instance in the main thread
                    try:
                        self.app = self.AppClass()
                        self.app.handler = self
                        
                        # Run the app in the main thread - this will block until app exits
                        self.app.run()
                        
                        self.interface_shown = True
                    except Exception as e:
                        logging.error(f"Error creating or running Textual app: {e}")
                        import traceback
                        logging.error(traceback.format_exc())
            except Exception as e:
                logging.error(f"Error in show_interface: {e}")
                import traceback
                logging.error(traceback.format_exc())
    
    def _query_widget_with_retry(self, widget_id, max_retries=3, retry_delay=0.2):
        """Query a widget with retries if not found."""
        if not self.app or not hasattr(self.app, "query_one"):
            return None
        
        for i in range(max_retries):
            try:
                widget = self.app.query_one(widget_id)
                return widget
            except Exception:
                # If we failed to find the widget, wait and try again
                if i < max_retries - 1:
                    time.sleep(retry_delay)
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
        """Set the current preview mode: 'normal', 'terminal', or 'off'"""
        self.preview_mode = mode
        if self.app:
            try:
                preview_widget = self._query_widget_with_retry("preview")
                if preview_widget:
                    preview_widget.update("Preview mode: " + mode)
            except Exception:
                pass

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
        """Render preview in terminal."""
        if not self._suppress_output:
            try:
                # Increment frame counter
                self.frame_count += 1
                
                # Start performance timing
                start_time = time.time()
                
                # Skip frames if enabled
                if self.skip_frames and self.frame_count % 2 != 0:
                    return
                
                # Store current frame
                if frame is not None:
                    self.last_preview_frame = frame.copy()
                
                # Join status lines into a single string with line breaks
                status_content = "\n".join(status_lines)
                
                # Only proceed if we have a frame and app
                if self.preview_mode == "terminal" and frame is not None and self.app:
                    try:
                        # Convert frame to RGB
                        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        
                        # Get quality parameters
                        params = self.get_quality_params()
                        
                        # Adjust rendering width/height based on terminal size
                        try:
                            term_width, term_height = os.get_terminal_size()
                            params["width"] = min(params["width"], term_width - 50)
                            params["height"] = min(params["height"], term_height - 25)
                            
                            if params["width"] < 20 or params["height"] < 10:
                                params["width"] = 20
                                params["height"] = 10
                            
                            # Ghostty-specific optimizations
                            if self.is_ghostty and self.quality_level in ["medium", "high"]:
                                params["is_unicode"] = True
                                params["width"] = min(60, term_width - 50)
                                params["height"] = min(30, term_height - 25)
                        except (OSError, AttributeError):
                            params["width"] = 40
                            params["height"] = 20
                        
                        # Make sure size is always at least 20x10
                        params["width"] = max(20, params["width"])
                        params["height"] = max(10, params["height"])
                        
                        # Resize the frame with the adjusted parameters
                        resized_frame = cv2.resize(rgb_frame, (params["width"], params["height"]))
                        
                        # Convert to ASCII/ANSI art
                        output_str = climage.convert_array(
                            resized_frame,
                            is_unicode=params["is_unicode"],
                            is_8color=params["is_8color"],
                            is_256color=params["is_256color"],
                            is_truecolor=params["is_truecolor"]
                        )
                        
                        # Update preview panel with the ASCII art
                        preview_widget = self._query_widget_with_retry("preview")
                        if preview_widget:
                            try:
                                preview_widget.update(output_str)
                            except Exception as e:
                                import logging
                                logging.error(f"Error updating preview: {str(e)}")
                    except Exception as e:
                        error_message = f"Preview rendering error: {str(e)}"
                        preview_widget = self._query_widget_with_retry("preview")
                        if preview_widget:
                            try:
                                preview_widget.update(error_message)
                            except Exception:
                                pass
                
                # Update status widget with performance metrics
                try:
                    # Calculate average processing time
                    avg_time = sum(self.processing_times) / max(1, len(self.processing_times))
                    fps = 1.0 / max(0.001, avg_time)
                    
                    # Add performance metrics to status
                    perf_text = f"\nFPS: {fps:.1f} | Process Time: {avg_time*1000:.1f}ms"
                    
                    # Add quality indicator
                    quality_indicators = {
                        "low": "■□□",
                        "medium": "■■□",
                        "high": "■■■"
                    }
                    quality_text = f"\nQuality: {quality_indicators.get(self.quality_level, '□□□')}"
                    
                    # Add frame skipping status
                    skip_text = " [SKIPPING FRAMES]" if self.skip_frames else ""
                    
                    # Full status content
                    full_status = f"{status_content}{perf_text}{quality_text}{skip_text}"
                    
                    # Update status widget
                    status_widget = self._query_widget_with_retry("status")
                    if status_widget:
                        try:
                            status_widget.update(full_status)
                        except Exception:
                            pass
                except Exception as e:
                    error_message = f"Status panel error: {str(e)}"
                    status_widget = self._query_widget_with_retry("status")
                    if status_widget:
                        try:
                            status_widget.update(error_message)
                        except Exception:
                            pass
                
                # Store last update time
                self.last_terminal_update = time.time()
                
                # End performance timing
                render_time = time.time() - start_time
                
                # Add to processing times list (keep last 10)
                self.processing_times.append(render_time)
                if len(self.processing_times) > 10:
                    self.processing_times.pop(0)
                
                # Adaptive quality and frame skipping based on performance
                if len(self.processing_times) >= 5:
                    avg_time = sum(self.processing_times) / len(self.processing_times)
                    target_time = 1.0 / self.target_fps
                    
                    if avg_time > target_time * 1.5:
                        # Much too slow - enable frame skipping and lower quality
                        self.skip_frames = True
                        if self.quality_level == "medium":
                            self.quality_level = "low"
                        elif self.quality_level == "high":
                            self.quality_level = "medium"
                    elif avg_time > target_time * 1.2:
                        # Too slow - just enable frame skipping
                        self.skip_frames = True
                    elif avg_time < target_time * 0.5:
                        # Fast enough - can increase quality
                        self.skip_frames = False
                        if self.quality_level == "low":
                            self.quality_level = "medium"
                        elif self.quality_level == "medium":
                            self.quality_level = "high"
                    elif avg_time < target_time * 0.8:
                        # Good performance - disable frame skipping
                        self.skip_frames = False
                        
            except Exception as e:
                import logging
                logging.error(f"Terminal render error: {str(e)}")
                try:
                    preview_widget = self._query_widget_with_retry("preview")
                    if preview_widget:
                        preview_widget.update(f"Render error: {str(e)}")
                except Exception:
                    pass
        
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
                inactive_status = f"{status_content} [INACTIVE]"
                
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