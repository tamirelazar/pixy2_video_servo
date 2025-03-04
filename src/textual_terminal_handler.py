"""
Textual-based terminal UI handler for video servo interface.
"""

import os
import cv2
import climage
import threading
import time
import traceback
import logging
import psutil  # Add import for memory tracking
from textual.app import App, ComposeResult  # Update ComposeResult import
from textual.containers import Container, Horizontal, Vertical
from textual.widgets import Static, Header, Footer, Label
from textual import events
from textual.reactive import reactive
from datetime import datetime
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.align import Align
from rich.box import DOUBLE  # Import specific box styles directly
import numpy as np
from video_servo_interface import ensure_output_dir, combine_audio_video, CONFIG
from widgets.analog_gauge import AnalogGauge  # Relative import for AnalogGauge
from widgets.control_panel import ControlPanel  # Import ControlPanel from widgets directory
from PIL import Image  # Add PIL.Image import for textual-imageview
import gc
import queue
# Import the AnalogGauge widget
from widgets.analog_gauge import AnalogGauge
from widgets.control_panel import ControlPanel  # Import the ControlPanel widget

# Create a console for rich output
console = Console()

# Import the textual-imageview components
from textual_imageview.viewer import ImageViewer
from textual_imageview.img import ImageView

# Add frame timing tracking
frame_times = []
def track_frame_timing():
    frame_times.append(time.time())
    if len(frame_times) > 100:
        intervals = [frame_times[i+1] - frame_times[i] for i in range(len(frame_times)-1)]
        logging.info(f"Frame timing stats: avg={sum(intervals)/len(intervals):.3f}s, min={min(intervals):.3f}s, max={max(intervals):.3f}s")
        frame_times.clear()

def log_memory_usage():
    """Log current memory usage of the process"""
    process = psutil.Process(os.getpid())
    logging.info(f"Memory usage: {process.memory_info().rss / 1024 / 1024:.2f} MB")

class PreviewWidget(Static):
    """Widget to display image preview with analog computing-inspired styling."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.frame = None
        self.preview_mode = "terminal"
        self.frames_processed = 0
        self.image_viewer = None  # Will store the ImageViewer when in normal mode
        self.pil_image = None  # Will store the PIL Image for normal mode
        self.show_graticule = True  # Enable graticule overlay by default
        
    def update_frame(self, frame):
        """Update the frame to be displayed."""
        try:
            # Log memory usage before frame processing
            log_memory_usage()
            
            self.frame = frame
            self.frames_processed += 1
            
            # Add detailed frame logging
            if frame is not None:
                logging.info(f"Frame received - Shape: {frame.shape}, Type: {frame.dtype}, Range: [{frame.min()}, {frame.max()}]")
                logging.info(f"Frame channels: {frame.shape[2] if len(frame.shape) > 2 else 1}")
                logging.info(f"Frame memory size: {frame.nbytes / 1024:.2f} KB")
            
            if self.frames_processed % 30 == 0:  # Every 30 frames
                logging.info(f"PreviewWidget received frame: shape={frame.shape if frame is not None else 'None'}, dtype={frame.dtype if frame is not None else 'None'}, min={frame.min() if frame is not None else 'None'}, max={frame.max() if frame is not None else 'None'}")
            
            # Check if frame is None and log it
            if frame is None:
                logging.warning("PreviewWidget received None frame")
                self.refresh()
                return
                
            # Ensure frame is in BGR format for OpenCV compatibility
            if len(frame.shape) == 2:  # Single channel (grayscale)
                logging.debug("Converting single channel frame to BGR")
                self.frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                logging.info(f"Converted grayscale frame to BGR: shape={self.frame.shape}")
            elif frame.shape[2] == 3:
                # Already a 3-channel image, assume it's BGR (OpenCV format)
                logging.debug("Frame already in BGR format")
                self.frame = frame
            
            # For normal mode, also create a PIL image
            if self.preview_mode == "normal" and self.frame is not None:
                try:
                    # Log pre-conversion stats
                    logging.info(f"Pre-conversion frame stats: min={frame.min()}, max={frame.max()}")
                    
                    # Convert BGR to RGB for PIL
                    rgb_frame = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)
                    logging.info(f"RGB conversion successful: shape={rgb_frame.shape}")
                    
                    # Create PIL Image
                    self.pil_image = Image.fromarray(rgb_frame)
                    logging.debug(f"Created PIL image: size={self.pil_image.size}, mode={self.pil_image.mode}")
                    
                    # Create or update ImageViewer
                    if self.image_viewer is None:
                        logging.debug("Creating new ImageViewer")
                        self.image_viewer = ImageViewer(self.pil_image)
                        self.mount(self.image_viewer)
                        logging.debug("ImageViewer mounted")
                    else:
                        # We need to create a new ImageViewer for each frame
                        logging.debug("Updating existing ImageViewer")
                        self.image_viewer.remove()
                        self.image_viewer = ImageViewer(self.pil_image)
                        self.mount(self.image_viewer)
                        logging.debug("ImageViewer updated and remounted")
                        
                    # Log widget state
                    logging.info(f"Widget state - mounted: {self.image_viewer is not None}")
                    logging.info(f"Widget update count: {self.frames_processed}")
                    
                except Exception as e:
                    logging.error(f"Error creating PIL image: {e}")
                    logging.error(traceback.format_exc())
                    self.pil_image = None
            
            # Track frame timing
            track_frame_timing()
            
            # Log memory usage after frame processing
            log_memory_usage()
            
            # Force refresh to update the display
            self.refresh()
            
        except Exception as e:
            logging.error(f"Error in update_frame: {e}")
            logging.error(traceback.format_exc())
            
            # Additional error context
            if frame is not None:
                logging.error(f"Frame info during error: shape={frame.shape}, dtype={frame.dtype}")
            logging.error(f"Preview mode during error: {self.preview_mode}")
            logging.error(f"Frames processed before error: {self.frames_processed}")
    
    def set_preview_mode(self, mode):
        """Set the preview mode."""
        old_mode = self.preview_mode
        self.preview_mode = mode
        
        # If switching to normal mode, initialize the ImageViewer if we have a frame
        if mode == "normal" and old_mode != "normal" and self.frame is not None:
            try:
                # Convert BGR to RGB for PIL
                rgb_frame = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)
                # Create PIL Image
                self.pil_image = Image.fromarray(rgb_frame)
                # Create ImageViewer and mount it
                if self.image_viewer is not None:
                    self.image_viewer.remove()
                self.image_viewer = ImageViewer(self.pil_image)
                self.mount(self.image_viewer)
            except Exception as e:
                logging.error(f"Error initializing ImageViewer: {e}")
                self.image_viewer = None
                self.pil_image = None
        # If switching away from normal mode, unmount the ImageViewer
        elif mode != "normal" and old_mode == "normal" and self.image_viewer is not None:
            try:
                self.image_viewer.remove()
                self.image_viewer = None
            except Exception as e:
                logging.error(f"Error removing ImageViewer: {e}")
        
        self.refresh()
    
    def toggle_graticule(self):
        """Toggle the graticule overlay display."""
        self.show_graticule = not self.show_graticule
        self.refresh()
        return self.show_graticule
    
    def render(self):
        """Render the preview widget."""
        import logging
        import time
        
        # Log the current preview mode
        if self.frames_processed % 100 == 0:  # Every 100 frames
            logging.debug(f"PreviewWidget render: mode={self.preview_mode}, frame={'None' if self.frame is None else self.frame.shape}")
        
        # Check if we have a frame and preview is enabled
        if self.frame is None or self.preview_mode == "off":
            # If we have an image viewer mounted, unmount it
            if self.image_viewer is not None:
                try:
                    self.image_viewer.remove()
                    self.image_viewer = None
                except Exception as e:
                    logging.error(f"Error removing ImageViewer: {e}")
            
            return Panel(
                "No preview available", 
                title="Video Preview", 
                border_style="red", 
                box=DOUBLE
            )
        
        # Handle normal preview mode using textual-imageview
        if self.preview_mode == "normal":
            # The actual rendering is handled by the mounted ImageViewer widget
            # We just return an empty container to allow the ImageViewer to be seen
            if self.image_viewer is None:
                return Panel(
                    "Initializing normal preview...", 
                    title="Video Preview", 
                    border_style="yellow", 
                    box=DOUBLE
                )
            else:
                # Return an empty panel - the ImageViewer is already mounted
                return ""
        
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
                
                # Create graticule overlay if enabled
                graticule_text = None
                if self.show_graticule:
                    from rich.text import Text
                    graticule = Text()
                    
                    # Calculate grid dimensions - simplified version
                    h_lines = max(2, new_height // 4)  # Horizontal lines
                    
                    # Create simple horizontal grid lines
                    for i in range(h_lines):
                        y_pos = i * (new_height // h_lines)
                        # Simple horizontal line with measurement
                        h_line = f"──── {i * 100 // h_lines:03d} ────"
                        # Ensure line spans the width
                        h_line = h_line.ljust(new_width, '─')
                        graticule.append(h_line + "\n", style="yellow dim")
                    
                    # Add simple frame counter in oscilloscope style
                    frame_count = f"FRAME: {self.frames_processed:08d}"
                    timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                    graticule.append(f"\n⚡ {frame_count} ⚡ T: {timestamp}", style="green bold")
                    
                    graticule_text = graticule
                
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
                    
                    # Create a compound renderble with the image and optional graticule
                    from rich.console import Group
                    from rich.align import Align
                    
                    elements = [output_text]
                    if graticule_text:
                        elements.append(Align(graticule_text, align="center"))
                    
                    group = Group(*elements)
                    
                    # Calculate current time for display
                    current_time = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                    
                    # Return the panel with the image and oscilloscope-style border - simplified styling
                    return Panel(
                        group, 
                        title=f"[bold yellow]OSCILLOSCOPE MONITOR[/bold yellow]", 
                        subtitle=f"[dim]TIME: {current_time} | SWEEP: {self.frames_processed // 10}[/dim]",
                        border_style="bright_blue", 
                        box=DOUBLE,
                        padding=(0, 1)
                    )
                    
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
                        return Panel(
                            output_text, 
                            title="[yellow]Preview (256 color fallback)[/yellow]", 
                            border_style="yellow", 
                            box=DOUBLE
                        )
                    except Exception as e2:
                        logging.error(f"Fallback conversion also failed: {e2}")
                        return Panel(f"Error rendering preview: {e}", border_style="red")
            except Exception as e:
                logging.error(f"Error in terminal preview rendering: {e}")
                import traceback
                logging.error(traceback.format_exc())
                return Panel(f"Error: {e}", border_style="red")
        
        # Handle unsupported preview modes
        logging.warning(f"Unsupported preview mode: {self.preview_mode}")
        return Panel(
            f"Unsupported preview mode: {self.preview_mode}", 
            border_style="yellow", 
            box=DOUBLE
        )

class StatusLED(Static):
    """LED-style indicator for system status."""
    
    def __init__(self, status="inactive", id=None, classes=None):
        """
        Initialize the LED indicator.
        
        Args:
            status: initial status ('active', 'inactive', 'error', 'warning')
            id: optional widget ID
            classes: optional CSS classes
        """
        super().__init__("●", id=id, classes=classes)
        self.status = status
        self._update_appearance()
    
    def set_status(self, status):
        """Update the LED status."""
        self.status = status
        self._update_appearance()
    
    def _update_appearance(self):
        """Update the LED appearance based on status."""
        # Remove any existing status classes
        self.remove_class("-active")
        self.remove_class("-inactive")
        self.remove_class("-warning")
        self.remove_class("-error")
        
        # Add the appropriate class
        if self.status == "active":
            self.add_class("-active")
        elif self.status == "inactive":
            self.add_class("-inactive")
        elif self.status == "warning":
            self.add_class("-warning")
        elif self.status == "error":
            self.add_class("-error")

class StatusWidget(Static):
    """Instrument cluster style status display for video servo interface."""
    
    # Reactive properties for real-time updates
    pan_position = reactive(500)
    tilt_position = reactive(500)
    recording_active = reactive(False)
    camera_active = reactive(False)
    servo_active = reactive(False)
    fps = reactive(0.0)
    memory_usage = reactive(0)
    
    def __init__(self, *args, **kwargs):
        """Initialize the widget and set up logging."""
        super().__init__(*args, **kwargs)
        self.log_initialized = False
        try:
            import logging
            self.logger = logging.getLogger("StatusWidget")
            self.log_initialized = True
            self.logger.info("StatusWidget initialized")
        except ImportError:
            pass
    
    def on_mount(self) -> None:
        """Called when widget is mounted in the DOM."""
        try:
            import logging
            logging.info("StatusWidget mounted in the DOM!")
            print("StatusWidget mounted in the DOM!")
            
            # Log parent information
            if self.parent:
                logging.info(f"StatusWidget parent: {self.parent}")
                print(f"StatusWidget parent: {self.parent}")
            else:
                logging.info("StatusWidget has no parent!")
                print("StatusWidget has no parent!")
                
            # Log siblings information
            if hasattr(self, 'siblings') and self.siblings:
                logging.info(f"StatusWidget siblings: {self.siblings}")
                print(f"StatusWidget siblings: {self.siblings}")
            else:
                logging.info("StatusWidget has no siblings!")
                print("StatusWidget has no siblings!")
            
            # Initialize the widget state here
            self.camera_active = True  # Set initial state
            self.servo_active = True   # Set initial state
            
            # Force a refresh to ensure the widget is rendered
            self.refresh()
        except Exception as e:
            import traceback
            logging.error(f"Error in StatusWidget.on_mount: {e}")
            logging.error(traceback.format_exc())
            print(f"Error in StatusWidget.on_mount: {e}")
            print(traceback.format_exc())
    
    def compose(self) -> ComposeResult:
        """Create the instrument cluster layout."""
        import logging
        logging.debug("StatusWidget compose() called")
        
        # Create a container with explicit height and width to ensure visibility
        with Container(classes="instrument-cluster", id="instrument-cluster"):
            # Status LED indicators section
            with Container(id="status-leds", classes="cluster-section"):
                yield Static("SYSTEM STATUS", classes="status-title")
                
                # Recording status row
                with Horizontal(classes="led-row"):
                    yield StatusLED(id="recording-led", classes="status-led")
                    yield Static("Recording", classes="led-label")
                
                # Camera status row
                with Horizontal(classes="led-row"):
                    yield StatusLED(id="camera-led", classes="status-led")
                    yield Static("Camera", classes="led-label")
                
                # Servo status row
                with Horizontal(classes="led-row"):
                    yield StatusLED(id="servo-led", classes="status-led")
                    yield Static("Servo", classes="led-label")
            
            # Servo position gauges section
            with Container(id="servo-positions", classes="cluster-section"):
                yield Static("SERVO POSITIONS", classes="status-title")
                yield AnalogGauge("Pan", value=self.pan_position, min_value=0, max_value=1000, id="pan-gauge")
                yield AnalogGauge("Tilt", value=self.tilt_position, min_value=0, max_value=1000, id="tilt-gauge")
            
            # Performance metrics section
            with Container(id="performance-metrics", classes="cluster-section"):
                yield Static("SYSTEM METRICS", classes="status-title")
                with Horizontal():
                    yield Static("FPS: 0.0", id="fps-display", classes="metric-value")
                with Horizontal():
                    yield Static("Memory: 0MB", id="memory-display", classes="metric-value")

            # Status text container is now at the same level as other sections
            # to allow it to span across the grid properly
            with Container(id="status-text-container", classes="cluster-section"):
                yield Static("STATUS MESSAGES", classes="status-title")
                yield Static(id="status-text", classes="status-text")
                
        logging.debug("StatusWidget compose() completed")
    
    def update_status(self, status_lines):
        """Update the status lines."""
        import logging
        logging.debug(f"StatusWidget.update_status called with {len(status_lines)} lines")
        self.status_lines = status_lines
        try:
            status_text = self.query_one("#status-text", Static)
            status_text.update("\n".join(self.status_lines))
        except Exception as e:
            logging.error(f"Error updating status text: {e}")
    
    def update_servo_position(self, servo_type, position):
        """Update the position of a servo gauge."""
        import logging
        logging.debug(f"StatusWidget.update_servo_position called with {servo_type}={position}")
        try:
            if servo_type.lower() == 'pan':
                self.pan_position = position
                gauge = self.query_one("#pan-gauge", AnalogGauge)
                gauge.update_value(position)
            elif servo_type.lower() == 'tilt':
                self.tilt_position = position
                gauge = self.query_one("#tilt-gauge", AnalogGauge)
                gauge.update_value(position)
        except Exception as e:
            logging.error(f"Error updating servo position: {e}")
    
    def watch_recording_active(self, recording: bool) -> None:
        """Watch for changes in recording state."""
        import logging
        logging.debug(f"StatusWidget.watch_recording_active: {recording}")
        try:
            led = self.query_one("#recording-led", StatusLED)
            led.set_status("active" if recording else "inactive")
        except Exception as e:
            logging.error(f"Error updating recording LED: {e}")
    
    def watch_camera_active(self, active: bool) -> None:
        """Watch for changes in camera state."""
        import logging
        logging.debug(f"StatusWidget.watch_camera_active: {active}")
        try:
            led = self.query_one("#camera-led", StatusLED)
            led.set_status("active" if active else "inactive")
        except Exception as e:
            logging.error(f"Error updating camera LED: {e}")
    
    def watch_servo_active(self, active: bool) -> None:
        """Watch for changes in servo state."""
        import logging
        logging.debug(f"StatusWidget.watch_servo_active: {active}")
        try:
            led = self.query_one("#servo-led", StatusLED)
            led.set_status("active" if active else "inactive")
        except Exception as e:
            logging.error(f"Error updating servo LED: {e}")
    
    def watch_fps(self, fps: float) -> None:
        """Watch for changes in FPS."""
        import logging
        logging.debug(f"StatusWidget.watch_fps: {fps}")
        try:
            display = self.query_one("#fps-display", Static)
            display.update(f"FPS: {fps:.1f}")
        except Exception as e:
            logging.error(f"Error updating FPS display: {e}")
    
    def watch_memory_usage(self, memory: float) -> None:
        """Watch for changes in memory usage."""
        import logging
        logging.debug(f"StatusWidget.watch_memory_usage: {memory}")
        try:
            display = self.query_one("#memory-display", Static)
            display.update(f"Memory: {memory:.0f}MB")
        except Exception as e:
            logging.error(f"Error updating memory display: {e}")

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
            self._format_key("g", "Toggle graticule"),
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
    """Main application class for the video servo interface."""
    
    CSS_PATH = "servo_ui.tcss"  # Add this line
    
    # Define key bindings
    BINDINGS = [
        ("q", "quit", "Quit"),
        ("a", "pan_left", "Pan Left"),
        ("d", "pan_right", "Pan Right"),
        ("w", "tilt_up", "Tilt Up"),
        ("s", "tilt_down", "Tilt Down"),
        ("c", "center", "Center"),
        ("r", "toggle_recording", "Record"),
        ("p", "toggle_preview", "Preview"),
        ("g", "toggle_graticule", "Toggle Graticule"),
        ("f", "toggle_face_tracking", "Face Tracking"),
    ]
    
    def __init__(self, components=None):
        super().__init__()
        self.components = components or {}
        self.recording = False
        self.preview_mode = "terminal"
        self.handler = None
        self.running = True
        self.out = None
        self.capture_thread = None
        self.frame_queue = queue.Queue(maxsize=2)  # Initialize queue here
        self.frame_count = 0
        self.start_time = time.time()
        self.fps = 0
        self.current_frame = None
        self.last_frame_time = time.time()
        
    def compose(self):
        """Create app layout with proper containers for each UI section"""
        # Create containers for each UI section
        with Container(id="header-container"):
            yield Header("Pixy2 Video Servo Control")
        
        # Main container with grid layout for preview and status
        with Container(id="main-container"):
            with Container(id="preview-container"):
                yield PreviewWidget(id="preview")
            
            with Container(id="status-container"):
                yield StatusWidget(id="status")
        
        # Controls at the bottom
        with Container(id="controls-container"):
            yield ControlPanel(id="controls")
    
    async def on_mount(self):
        """Event handler called when app is mounted."""
        # Set up initial UI state
        self.title = "Video Servo Interface"
        self.sub_title = "Analog Computing Edition"
        
        try:
            # Initialize components first
            self.initialize_components()
            
            # Configure preview widget with current settings
            preview_widget = self.query_one(PreviewWidget)
            if preview_widget:
                preview_widget.set_preview_mode("terminal")
                # Create initial test pattern if no components
                if not self.components:
                    self.create_test_pattern("A")
            
            # Set up status widget with initial data
            status_widget = self.query_one(StatusWidget)
            if status_widget:
                # Explicitly set reactive properties
                status_widget.camera_active = True
                status_widget.servo_active = True
                status_widget.recording_active = self.recording
                status_widget.fps = 0.0
                status_widget.memory_usage = 0
                
                # Update status text
                status_widget.update_status([
                    "System Status: Ready",
                    f"Record Mode: {'Active' if self.recording else 'Standby'}",
                    "Servo Position: Center",
                    "Preview Mode: Terminal"
                ])
                
                # Initialize servo position gauges to center
                status_widget.update_servo_position("pan", 500)
                status_widget.update_servo_position("tilt", 500)
                
                # Force a refresh to ensure the widget is rendered
                status_widget.refresh()
                logging.info("StatusWidget initialized in ServoApp")
            else:
                logging.error("Failed to find StatusWidget in the DOM")
            
            # Start the capture loop only if we have components
            if self.components:
                self.start_capture_loop()
            
            # Set up a periodic timer to sync UI state with app state
            async def periodic_sync():
                await self.sync_ui_state()
            self.set_interval(1.0, periodic_sync)
            
        except Exception as e:
            logging.error(f"Error in ServoApp.on_mount: {e}")
            import traceback
            logging.error(traceback.format_exc())
    
    def initialize_components(self):
        """Initialize components for servo control."""
        try:
            # Log component information for debugging
            logging.info(f"Components available: {list(self.components.keys())}")
            
            if 'frame_buffer' in self.components:
                logging.info("Frame buffer found in components")
            else:
                logging.warning("No frame buffer in components!")
            
            if 'pan_controller' in self.components and 'tilt_controller' in self.components:
                logging.info("Servo controllers found in components")
            else:
                logging.warning("Servo controllers missing from components!")
                
        except Exception as e:
            logging.error(f"Error initializing components: {e}")
            logging.error(traceback.format_exc())
            raise
    
    def create_test_pattern(self, pattern_type="A"):
        """Create a test pattern for preview.
        
        Pattern types:
        - "A": No components available (called from on_mount)
        - "B": Pixy module import error
        - "C": Pixy camera initialization error
        - "D": No frame buffer available
        """
        # Create a simple test pattern
        width, height = 320, 240
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Different patterns for each type
        if pattern_type == "A":
            # Pattern A: Red with white horizontal stripes
            frame[:, :, 2] = 180  # Red channel base
            # Add horizontal stripes
            for y in range(0, height, 20):
                frame[y:y+10, :, :] = 255  # White stripes
            message = "Test Pattern A: No Components"
            color = (0, 0, 0)  # Black text
            
        elif pattern_type == "B":
            # Pattern B: Green with checkerboard pattern
            frame[:, :, 1] = 180  # Green channel base
            # Create checkerboard
            square_size = 40
            for y in range(0, height, square_size):
                for x in range(0, width, square_size):
                    if (x // square_size + y // square_size) % 2 == 0:
                        frame[y:min(y+square_size, height), x:min(x+square_size, width), :] = 255  # White squares
            message = "Test Pattern B: Pixy Import Error"
            color = (0, 0, 0)  # Black text
            
        elif pattern_type == "C":
            # Pattern C: Blue with white vertical stripes
            frame[:, :, 0] = 180  # Blue channel base
            # Add vertical stripes
            for x in range(0, width, 40):
                frame[:, x:x+20, :] = 255  # White stripes
            message = "Test Pattern C: Pixy Init Error"
            color = (0, 0, 0)  # Black text
            
        elif pattern_type == "D":
            # Pattern D: Yellow with diagonal pattern
            frame[:, :, 1] = 180  # Green channel 
            frame[:, :, 2] = 180  # Red channel (creates yellow)
            # Add diagonal lines
            for i in range(-height, width+height, 20):
                # Draw diagonal line
                for j in range(height):
                    x = i + j
                    if 0 <= x < width:
                        frame[j, x, :] = 0  # Black diagonal lines
            message = "Test Pattern D: No Frame Buffer"
            color = (0, 0, 255)  # Red text
            
        else:
            # Default pattern: Gradient
            for y in range(height):
                for x in range(width):
                    frame[y, x, 0] = x * 255 // width  # Blue gradient
                    frame[y, x, 1] = y * 255 // height  # Green gradient
                    frame[y, x, 2] = ((x + y) * 255) // (width + height)  # Red gradient
            message = f"Test Pattern: {pattern_type}"
            color = (255, 255, 255)  # White text
        
        # Draw the pattern type as a large letter in the center
        font_scale = 8.0
        thickness = 8
        text_size = cv2.getTextSize(pattern_type, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
        text_x = (width - text_size[0]) // 2
        text_y = (height + text_size[1]) // 2
        
        # Add black background for the letter to make it stand out
        cv2.putText(
            frame,
            pattern_type,
            (text_x+3, text_y+3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),  # Black shadow
            thickness+4
        )
        
        # Draw the letter
        cv2.putText(
            frame,
            pattern_type,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),  # White for all letters to ensure visibility
            thickness
        )
        
        # Draw explanatory text with a background box for better readability
        # First draw a semi-transparent background rect
        text_bg = frame.copy()
        cv2.rectangle(text_bg, (10, 10), (width-10, 50), (0, 0, 0), -1)  # Black background
        frame = cv2.addWeighted(text_bg, 0.7, frame, 0.3, 0)  # Blend
        
        # Draw the message text
        cv2.putText(
            frame, 
            message, 
            (20, 35), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.8, 
            (255, 255, 255),  # White text
            2
        )
        
        # Update the preview widget
        self.query_one(PreviewWidget).update_frame(frame)
        
        # Update status
        self.query_one(StatusWidget).update_status([
            f"Test Pattern {pattern_type} Mode",
            message,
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
        
        # Flag to track UI readiness
        ui_ready = False
        last_ui_check = 0
        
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
                        # Log initial state
                        logging.info("Starting Pixy video mode sequence")
                        log_memory_usage()
                        
                        # Set debug level to false
                        pixy.set_debug(False)
                        logging.info("Set pixy debug to False")
                        
                        # SKIP INITIALIZATION since the device is already connected for servos
                        logging.info("Device already connected for servos, skipping initialization")
                        
                        # Switch directly to video mode
                        logging.info("Switching Pixy to video mode")
                        with suppress_pixy_output():
                            program_result = pixy.change_prog("video")
                            if program_result < 0:
                                logging.error(f"Failed to switch to video mode: {program_result}")
                                logging.error("This may indicate that the Pixy2 firmware doesn't support video mode")
                                logging.error("Try updating the Pixy2 firmware to the latest version")
                                raise Exception(f"Failed to switch to video mode: {program_result}")
                            else:
                                logging.info(f"Successfully switched to video mode with result: {program_result}")
                        
                        # Stop any running program to ensure clean state
                        logging.info("Stopping current Pixy program")
                        with suppress_pixy_output():
                            stop_result = pixy.stop()
                            logging.info(f"Stop result: {stop_result}")
                        
                        # Get frame dimensions and log them
                        with suppress_pixy_output():
                            FRAME_WIDTH = pixy.get_raw_frame_width()
                            FRAME_HEIGHT = pixy.get_raw_frame_height()
                            logging.info(f"Frame dimensions: {FRAME_WIDTH}x{FRAME_HEIGHT}")
                            logging.info(f"Expected frame buffer size: {FRAME_WIDTH * FRAME_HEIGHT} bytes")
                            
                        # Create frame buffer
                        frame_buffer = pixy.RawFrame(FRAME_WIDTH * FRAME_HEIGHT)
                        logging.info(f"Created frame buffer with size: {FRAME_WIDTH * FRAME_HEIGHT}")
                        
                        # Log memory usage after initialization
                        log_memory_usage()
                        
                        # Small delay to ensure camera is ready
                        time.sleep(0.1)
                        logging.info("Video mode sequence completed successfully")
                    except Exception as init_error:
                        logging.error(f"Error initializing Pixy camera: {init_error}")
                        import traceback
                        logging.error(traceback.format_exc())
                        has_pixy = False
                        frame = self.create_test_pattern("C")  # Pattern C for initialization error
                        
                except ImportError:
                    has_pixy = False
                    logging.warning("Pixy module not available, using test pattern instead")
                    frame = self.create_test_pattern("B")  # Pattern B for import error
                
                # Allow time for UI to be fully mounted before starting main loop
                time.sleep(1.0)
                
                # Main capture loop
                while self.running:
                    try:
                        # Check if UI is ready (do this check once per second)
                        current_time = time.time()
                        if not ui_ready and (current_time - last_ui_check > 1.0):
                            last_ui_check = current_time
                            # Use call_from_thread to safely check UI readiness
                            def check_ui_ready():
                                nonlocal ui_ready
                                try:
                                    # Try to query widgets to see if they're mounted
                                    try:
                                        preview = self.query_one(PreviewWidget)
                                        status = self.query_one(StatusWidget)
                                        ui_ready = True
                                        logging.info("UI is now ready for updates")
                                    except Exception:
                                        logging.debug("UI widgets not yet mounted")
                                        ui_ready = False
                                except Exception as e:
                                    logging.debug(f"UI not yet ready: {e}")
                                    ui_ready = False
                            
                            try:
                                # Safely check UI readiness from the main thread
                                self.call_from_thread(check_ui_ready)
                            except Exception as e:
                                logging.debug(f"Error checking UI readiness: {e}")
                        
                        if has_pixy:
                            # Capture a raw frame
                            with suppress_pixy_output():
                                logging.debug("Attempting to capture raw frame...")
                                frame_result = pixy.get_raw_frame(frame_buffer)
                                logging.debug(f"Raw frame capture result: {frame_result}")
                                
                            if frame_result < 0:
                                # Log error but not too frequently
                                current_time = time.time()
                                if current_time - last_error_time > 5.0:  # Limit error logging to once per 5 seconds
                                    error_msg = f"Error capturing frame: {frame_result}"
                                    logging.error(error_msg)
                                    
                                    # More detailed error information
                                    if frame_result == -1:
                                        logging.error("Error code -1: Communication failure with device")
                                        logging.error("This could indicate the video mode is not active")
                                    elif frame_result == -2:
                                        logging.error("Error code -2: Timeout waiting for frame")
                                    elif frame_result == -3:
                                        logging.error("Error code -3: Device busy")
                                        
                                    last_error_time = current_time
                                    error_count += 1
                                    
                                    # After several consecutive errors, try to restore video mode
                                    if error_count > 5:
                                        logging.warning("Multiple frame capture errors, attempting to restore video mode")
                                        try:
                                            with suppress_pixy_output():
                                                pixy.change_prog("video")
                                                pixy.stop()
                                                time.sleep(0.2)  # Give device time to switch
                                            error_count = 0  # Reset counter after recovery attempt
                                        except Exception as e:
                                            logging.error(f"Failed to restore video mode: {e}")
                                
                                # Create a test pattern on error
                                if 'frame' not in locals() or frame is None:
                                    frame = self.create_test_pattern("E")  # Pattern E for frame capture error
                            else:
                                # Reset error count on success
                                error_count = 0
                                
                                # Process the raw frame from Buffer to proper image format
                                try:
                                    # Import bayer_to_rgb if not already imported
                                    try:
                                        from video_servo_interface import bayer_to_rgb
                                    except ImportError:
                                        logging.error("Could not import bayer_to_rgb function")
                                        # Define a simple fallback function
                                        def bayer_to_rgb(buffer, width, height):
                                            """Simple fallback conversion"""
                                            return np.zeros((height, width, 3), dtype=np.uint8)
                                    
                                    # Convert raw Bayer data to RGB image
                                    logging.debug("Converting Bayer to RGB...")
                                    frame = bayer_to_rgb(frame_buffer, FRAME_WIDTH, FRAME_HEIGHT)
                                    
                                    if frame is None or frame.size == 0:
                                        logging.error("Bayer conversion produced empty frame")
                                        frame = self.create_test_pattern("B")  # Pattern B for bad conversion
                                    else:
                                        # Log successful frame acquisition
                                        frames_processed += 1
                                        if frames_processed % 100 == 0:
                                            logging.info(f"Successfully processed {frames_processed} frames")
                                        
                                        # Calculate FPS if you want to track it
                                        current_time = time.time()
                                        if current_time - last_update > 1.0:  # Update every second
                                            fps = frames_processed / (current_time - last_update)
                                            frames_processed = 0
                                            last_update = current_time
                                            logging.debug(f"Frame rate: {fps:.1f} FPS")
                                except Exception as conv_error:
                                    logging.error(f"Error processing frame: {conv_error}")
                                    logging.error(traceback.format_exc())
                                    frame = self.create_test_pattern("P")  # Pattern P for processing error
                                
                                # Log occasional frame details for debugging
                                if frames_processed % 30 == 0:  # Log every 30 frames
                                    logging.info(f"Frame details: shape={frame.shape}, dtype={frame.dtype}, frames_processed={frames_processed}")
                                
                                # Process servo control (update servo positions)
                                current_pan = self.components.get('current_pan', 500)
                                current_tilt = self.components.get('current_tilt', 500)
                                target_pan = self.components.get('target_pan', 500)
                                target_tilt = self.components.get('target_tilt', 500)
                                
                                # Calculate new servo positions using PID controllers
                                # Calculate error (difference between target and current position)
                                pan_error = target_pan - current_pan
                                tilt_error = target_tilt - current_tilt
                                
                                # Pass the error to the update method
                                new_pan = int(pan_controller.update(pan_error)) if pan_controller else current_pan
                                new_tilt = int(tilt_controller.update(tilt_error)) if tilt_controller else current_tilt
                                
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
                                
                                # Only update UI if it's ready
                                if ui_ready:
                                    # Update the UI with the frame and status - use call_from_thread for thread safety
                                    try:
                                        # Safely update preview widget with frame
                                        def update_preview(frame=frame):
                                            nonlocal ui_ready
                                            try:
                                                try:
                                                    preview = self.query_one(PreviewWidget)
                                                    preview.update_frame(frame)
                                                except Exception as e:
                                                    logging.debug(f"PreviewWidget not found or error: {e}")
                                                    # UI might have been unmounted, mark as not ready
                                                    ui_ready = False
                                            except Exception as e:
                                                logging.debug(f"Error updating preview: {e}")
                                                # UI might have been unmounted, mark as not ready
                                                ui_ready = False
                                        
                                        # Safely update status widget
                                        def update_status(status_lines=status_lines):
                                            nonlocal ui_ready
                                            try:
                                                try:
                                                    logging.debug(f"Attempting to query StatusWidget, ui_ready={ui_ready}")
                                                    status = self.query_one(StatusWidget)
                                                    logging.debug(f"StatusWidget found, updating with {len(status_lines)} lines")
                                                    status.update_status(status_lines)
                                                    
                                                    # Also update reactive properties
                                                    logging.debug("Updating StatusWidget reactive properties")
                                                    process = psutil.Process()  # Get current process
                                                    status.camera_active = self.components.get('camera_active', True)
                                                    status.servo_active = self.components.get('servo_active', True)
                                                    status.recording_active = self.components.get('recording', False)
                                                    status.fps = self.components.get('fps', 0.0)
                                                    status.memory_usage = process.memory_info().rss / 1024 / 1024
                                                except Exception as e:
                                                    logging.debug(f"StatusWidget not found or error: {e}")
                                                    logging.debug(f"Error details: {traceback.format_exc()}")
                                                    # UI might have been unmounted, mark as not ready
                                                    ui_ready = False
                                            except Exception as e:
                                                logging.debug(f"Error updating status: {e}")
                                                logging.debug(f"Error details: {traceback.format_exc()}")
                                                # UI might have been unmounted, mark as not ready
                                                ui_ready = False
                                        
                                        # Call both updates from the main thread
                                        self.call_from_thread(update_preview)
                                        self.call_from_thread(update_status)
                                    except Exception as ui_error:
                                        logging.error(f"Error updating UI: {ui_error}")
                                        ui_ready = False  # Mark UI as not ready if we encounter errors
                                
                                # Handle recording if active
                                if self.recording and hasattr(self, 'out') and self.out:
                                    try:
                                        self.out.write(frame)
                                    except Exception as rec_error:
                                        logging.error(f"Error writing to video: {rec_error}")
                        
                        # Small delay to prevent excessive CPU usage
                        time.sleep(0.01)
                    
                    except Exception as e:
                        logging.error(f"Error in capture loop: {e}")
                        logging.error(traceback.format_exc())
                        time.sleep(0.5)  # Pause briefly on error
            else:
                # No frame buffer available
                logging.warning("No frame buffer available, can't run capture loop")
                self.create_test_pattern("D")  # Create test pattern for missing frame buffer
        
        except Exception as e:
            logging.error(f"Fatal error in capture loop: {e}")
            logging.error(traceback.format_exc())
    
    def on_key(self, event: events.Key) -> None:
        """Handle raw key events for servo control and highlighting active keys."""
        # Get the control panel widget
        control_panel = self.query_one(ControlPanel)
        
        # Highlight the key when pressed using the ControlPanel's method
        if event.key in "awsdcrpgq":
            control_panel.highlight_key(event.key, duration=0.2)
        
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
            status_widget = self.query_one(StatusWidget)
            status_widget.update_status([
                f"Pan Left: {self.components['target_pan']}",
                f"Tilt: {self.components.get('target_tilt', 500)}"
            ])
            # Update the gauge
            status_widget.update_servo_position('pan', new_target)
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
            status_widget = self.query_one(StatusWidget)
            status_widget.update_status([
                f"Pan Right: {self.components['target_pan']}",
                f"Tilt: {self.components.get('target_tilt', 500)}"
            ])
            # Update the gauge
            status_widget.update_servo_position('pan', new_target)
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
            status_widget = self.query_one(StatusWidget)
            status_widget.update_status([
                f"Pan: {self.components.get('target_pan', 500)}",
                f"Tilt Up: {self.components['target_tilt']}"
            ])
            # Update the gauge
            status_widget.update_servo_position('tilt', new_target)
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
            status_widget = self.query_one(StatusWidget)
            status_widget.update_status([
                f"Pan: {self.components.get('target_pan', 500)}",
                f"Tilt Down: {self.components['target_tilt']}"
            ])
            # Update the gauge
            status_widget.update_servo_position('tilt', new_target)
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
            status_widget = self.query_one(StatusWidget)
            status_widget.update_status([
                "Servos centered",
                f"Pan: {center_position}",
                f"Tilt: {center_position}"
            ])
            
            # Update both gauges
            status_widget.update_servo_position('pan', center_position)
            status_widget.update_servo_position('tilt', center_position)
        else:
            self.query_one(StatusWidget).update_status(["Center (Test Mode)"])
    
    def action_toggle_recording(self):
        """Toggle recording state."""
        self.recording = not self.recording
        self.log.info(f"Recording {'started' if self.recording else 'stopped'}")
        
        # Update UI to reflect recording state
        try:
            # Update status widget
            status_widget = self.query_one(StatusWidget)
            if status_widget:
                status_widget.update_status([
                    "System Status: Ready",
                    f"Record Mode: {'Active' if self.recording else 'Standby'}",
                    "Servo Position: Custom",
                    f"Preview Mode: {self.query_one(PreviewWidget).preview_mode.capitalize()}"
                ])
            
            # Explicitly update control panel button state
            control_panel = self.query_one(ControlPanel)
            if control_panel:
                control_panel.toggle_button_state("record", self.recording)
        except Exception as e:
            self.log.error(f"Error updating UI for recording state: {e}")
    
    def action_toggle_preview(self):
        """Toggle preview mode between terminal and normal."""
        preview_widget = self.query_one(PreviewWidget)
        new_mode = "normal" if preview_widget.preview_mode == "terminal" else "terminal"
        preview_widget.set_preview_mode(new_mode)
        self.log.info(f"Preview mode set to: {new_mode}")
        
        # Update UI to reflect preview mode
        try:
            # Update status widget
            status_widget = self.query_one(StatusWidget)
            if status_widget:
                status_widget.update_status([
                    "System Status: Ready",
                    f"Record Mode: {'Active' if self.recording else 'Standby'}",
                    "Servo Position: Custom",
                    f"Preview Mode: {new_mode.capitalize()}"
                ])
            
            # Explicitly update control panel button state
            control_panel = self.query_one(ControlPanel)
            if control_panel:
                control_panel.toggle_button_state("preview-mode", new_mode == "normal")
        except Exception as e:
            self.log.error(f"Error updating UI for preview mode: {e}")
    
    def action_toggle_graticule(self):
        """Toggle graticule overlay in preview."""
        preview_widget = self.query_one(PreviewWidget)
        preview_widget.toggle_graticule()
        self.log.info(f"Graticule {'enabled' if preview_widget.show_graticule else 'disabled'}")
        
        # Update control panel button state
        try:
            control_panel = self.query_one(ControlPanel)
            if control_panel:
                control_panel.toggle_button_state("graticule", preview_widget.show_graticule)
        except Exception as e:
            self.log.error(f"Error updating UI for graticule state: {e}")
    
    def action_quit(self):
        """Quit the application."""
        self.running = False
        self.exit()

    def check_camera_health(self):
        """Check if camera is responding and attempt recovery if not"""
        # If we haven't received frames for a while, try recovery
        current_time = time.time()
        if self.frame_count > 0 and (current_time - self.last_frame_time) > 2.0:
            logging.warning("Camera appears unresponsive, attempting recovery")
            
            # Release and re-acquire camera
            if self.camera_lock.locked() and self.camera_lock._is_owned():
                self.camera_lock.release()
            
            # Try to re-initialize
            time.sleep(0.5)  # Short delay
            self.camera_initialized = False
            return self.acquire_camera()
        
        return True

    def process_frame_with_logging(self):
        """Process frame with enhanced logging"""
        try:
            with self.camera_lock:
                frame = self.capture_frame()
                
            if frame is not None:
                self.frame_count += 1
                current_time = time.time()
                
                # Calculate frame rate
                if self.last_frame_time > 0:
                    time_diff = current_time - self.last_frame_time
                    if time_diff > 0:
                        instant_fps = 1.0 / time_diff
                        # Smooth FPS calculation with moving average
                        self.frame_rate = 0.9 * self.frame_rate + 0.1 * instant_fps
                
                self.last_frame_time = current_time
                
                if self.frame_count % 100 == 0:
                    logging.info(f"Processed {self.frame_count} frames, current FPS: {self.frame_rate:.1f}")
                    
                return frame
            else:
                logging.warning("Failed to capture frame")
                return None
            
        except Exception as e:
            logging.error(f"Exception during frame processing: {str(e)}")
            logging.error(traceback.format_exc())
            return None

    def update_ui_safely(self):
        """Update UI with camera feed or fallback to safe mode in a thread-safe manner"""
        # Check if camera is healthy
        if not self.check_camera_health():
            # Switch to fallback mode if camera is unhealthy
            self.switch_to_fallback_mode()
            return
        
        # Try to get a frame
        frame = self.process_frame_with_logging()
        
        # Update UI based on frame availability
        if frame is not None:
            # Update UI with frame safely using call_from_thread
            def update_ui_with_frame(frame=frame):
                try:
                    # Try to get the preview widget with try-except
                    try:
                        preview_widget = self.query_one(PreviewWidget)
                        preview_widget.update_frame(frame)
                        # Reset error counter if successful
                        self.consecutive_errors = 0
                    except Exception:
                        logging.debug("PreviewWidget not found, skipping update")
                except Exception as e:
                    logging.error(f"Error updating UI with frame: {e}")
                    self.consecutive_errors += 1
            
            # Call update from main thread
            try:
                self.call_from_thread(update_ui_with_frame)
            except Exception as e:
                logging.error(f"Error in call_from_thread: {e}")
                self.consecutive_errors += 1
        else:
            # Count consecutive errors
            self.consecutive_errors += 1
            
            # If too many errors, switch to fallback mode
            if self.consecutive_errors > 5:
                self.switch_to_fallback_mode()

    def shutdown_camera(self):
        """Cleanly shut down camera resources"""
        try:
            with self.camera_lock:
                # Stop capture
                with suppress_pixy_output():
                    pixy.stop()
                    
                # Release frame buffer
                if hasattr(self, 'frame_buffer') and self.frame_buffer is not None:
                    self.frame_buffer = None
                    gc.collect()  # Force garbage collection
                    
                self.camera_initialized = False
                logging.info("Camera shut down successfully")
        except Exception as e:
            logging.error(f"Error during camera shutdown: {str(e)}")
            logging.error(traceback.format_exc())

    async def sync_ui_state(self) -> None:
        """
        Synchronize UI state with application state.
        Called periodically to ensure UI reflects current app state.
        """
        try:
            # Update status widget LED states
            try:
                status_widget = self.query_one(StatusWidget)
                if status_widget:
                    # Log that we found the status widget
                    self.log.debug("Found StatusWidget, updating state")
                    
                    # Update reactive properties which will trigger LED updates via watchers
                    status_widget.recording_active = self.recording
                    status_widget.camera_active = hasattr(self, 'camera') and self.camera is not None
                    status_widget.servo_active = hasattr(self, 'servo') and self.servo is not None
                    
                    # Update servo positions if available
                    if hasattr(self, 'pan_position'):
                        status_widget.update_servo_position('pan', self.pan_position)
                    if hasattr(self, 'tilt_position'):
                        status_widget.update_servo_position('tilt', self.tilt_position)
                        
                    # Update performance metrics
                    if hasattr(self, 'fps'):
                        status_widget.fps = self.fps
                    status_widget.memory_usage = psutil.Process().memory_info().rss / (1024 * 1024)  # MB
                    
                    # Update status text
                    status_widget.update_status([
                        "System Status: Active",
                        f"Record Mode: {'Active' if self.recording else 'Standby'}",
                        f"Servo Position: Pan={getattr(self, 'pan_position', 500)}, Tilt={getattr(self, 'tilt_position', 500)}",
                        f"Preview Mode: {self.preview_mode}"
                    ])
                    
                    # Force a refresh to ensure the widget is rendered
                    status_widget.refresh()
                else:
                    self.log.warning("StatusWidget not found in DOM")
            except Exception as status_error:
                self.log.error(f"Error updating status widget: {status_error}")
                import traceback
                self.log.error(traceback.format_exc())
            
            # Update control panel button states if available
            try:
                control_panel = self.query_one(ControlPanel)
                if control_panel:
                    await control_panel.update_button_states_from_app_state()
            except Exception as control_error:
                self.log.error(f"Error updating control panel: {control_error}")
                
            # Log that sync was performed (debug level)
            self.log.debug("UI state synchronized with app state")
            
        except Exception as e:
            self.log.error(f"Error synchronizing UI state: {e}")
            import traceback
            self.log.error(traceback.format_exc())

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
        self.preview_mode = "terminal"  # Starts in terminal mode
        self.use_rich_ui = False  # Add this attribute and set to False
        self.performance_mode = False
        self.suppress_outputs = False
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
        self.suppress_outputs = suppress
    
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
        
        if not self.interface_shown and not self.suppress_outputs:
            try:
                if self.AppClass:
                    # Create app instance with components
                    try:
                        self.app = self.AppClass(components=self.app_components)
                        self.app.handler = self
                        
                        # Set interface as shown before running to prevent multiple starts
                        self.interface_shown = True
                        logging.info("Starting Textual UI...")
                        
                        # Add debug callback to app's on_mount method
                        original_on_mount = self.app.on_mount
                        async def wrapped_on_mount():
                            """Wrapper for on_mount that includes debug logging"""
                            if original_on_mount:
                                await original_on_mount()
                            logging.info("App mounted, debugging widgets...")
                            self.debug_widgets()
                        self.app.on_mount = wrapped_on_mount
                        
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
        """
        Query a widget with retry logic to handle widget access timing issues.
        """
        # Add a small initial delay to give the UI time to render
        time.sleep(0.1)
        
        for attempt in range(max_retries):
            try:
                if self.app and self.app.is_running:
                    # Handle both string selectors and widget class references
                    if isinstance(widget_selector, str):
                        # String ID - add # prefix if not already present
                        if not (widget_selector.startswith('#') or widget_selector.startswith('.')):
                            widget_selector = f"#{widget_selector}"
                        widget = self.app.query_one(widget_selector)
                    else:
                        # Class reference
                        widget = self.app.query_one(widget_selector)
                    return widget
                else:
                    logging.debug(f"App not running, cannot query widget {widget_selector}")
                    return None
            except Exception as e:
                if attempt < max_retries - 1:
                    logging.debug(f"Widget {widget_selector} not found, retrying... ({attempt+1}/{max_retries})")
                    time.sleep(retry_delay)
                else:
                    logging.warning(f"Widget {widget_selector} not found after {max_retries} attempts")
                    return None
        return None
    
    def update_status(self, status):
        """Update the status line."""
        if not self.suppress_outputs:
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
        if not self.suppress_outputs:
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
        if not self.interface_shown or self.suppress_outputs:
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
                    
                    # Update servo position gauges if components are available
                    if hasattr(self, 'components') and self.components:
                        # Get current servo positions
                        pan_position = self.components.get('target_pan', 500)
                        tilt_position = self.components.get('target_tilt', 500)
                        
                        # Update the gauges
                        status_widget.update_servo_position('pan', pan_position)
                        status_widget.update_servo_position('tilt', tilt_position)
                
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

    def initialize_camera(self):
        """Robust camera initialization with proper error handling and retries"""
        max_attempts = 3
        for attempt in range(max_attempts):
            try:
                # Clear any existing state
                gc.collect()
                
                # Initialize with proper error capture
                logging.info(f"Initializing camera (attempt {attempt+1}/{max_attempts})...")
                init_result = init_pixy_with_suppression()
                
                if init_result < 0:
                    logging.error(f"Camera initialization failed with code: {init_result}")
                    time.sleep(1)  # Wait before retry
                    continue
                    
                # Mode switching with verification
                with suppress_pixy_output():
                    prog_result = pixy.change_prog("video")
                    
                if prog_result < 0:
                    logging.error(f"Failed to switch to video mode: {prog_result}")
                    time.sleep(1)  # Wait before retry
                    continue
                    
                # Verify frame dimensions are valid
                with suppress_pixy_output():
                    self.frame_width = pixy.get_raw_frame_width()
                    self.frame_height = pixy.get_raw_frame_height()
                    
                if self.frame_width <= 0 or self.frame_height <= 0:
                    logging.error(f"Invalid frame dimensions: {self.frame_width}x{self.frame_height}")
                    time.sleep(1)  # Wait before retry
                    continue
                    
                # Successfully initialized
                logging.info(f"Camera initialized successfully: {self.frame_width}x{self.frame_height}")
                return True
                
            except Exception as e:
                logging.error(f"Exception during camera initialization: {str(e)}")
                logging.error(traceback.format_exc())
                time.sleep(1)  # Wait before retry
                
        # If we get here, all attempts failed
        logging.error("Failed to initialize camera after multiple attempts")
        return False

    def capture_frame(self):
        """Capture frame with proper error handling and recovery"""
        if not hasattr(self, 'frame_buffer') or self.frame_buffer is None:
            try:
                # Re-allocate frame buffer if missing
                self.frame_buffer = pixy.RawFrame(self.frame_width * self.frame_height)
            except Exception as e:
                logging.error(f"Error allocating frame buffer: {str(e)}")
                return None
        
        # Add timeout protection
        start_time = time.time()
        timeout = 0.5  # 500ms timeout
        
        try:
            # Capture frame with suppression and timeout
            ret = -1
            with suppress_pixy_output():
                while time.time() - start_time < timeout:
                    ret = pixy.get_raw_frame(self.frame_buffer)
                    if ret >= 0:
                        break
                    time.sleep(0.01)  # Small delay before retry
            
            if ret < 0:
                logging.warning(f"Frame capture failed with code: {ret}")
                return None
            
            # Convert frame and return
            return bayer_to_rgb(self.frame_buffer, self.frame_width, self.frame_height)
            
        except Exception as e:
            logging.error(f"Exception during frame capture: {str(e)}")
            return None 

    def debug_components(self):
        """Debug the components dictionary."""
        import logging
        logging.info("=== TextualTerminalHandler Debug Info ===")
        logging.info(f"Components: {list(self.components.keys()) if self.components else 'None'}")
        logging.info(f"App initialized: {self.app is not None}")
        logging.info(f"Interface shown: {self.interface_shown}")
        logging.info(f"Preview mode: {self.preview_mode}")
        logging.info(f"Performance mode: {self.performance_mode}")
        logging.info(f"Log file: {self.log_file_name}")
        
    def debug_widgets(self):
        """Debug the widgets in the app."""
        import logging
        if not self.app:
            logging.error("Cannot debug widgets: App not initialized")
            return
            
        try:
            logging.info("=== Widget Debug Info ===")
            
            # Debug StatusWidget
            status_widget = self.app.query_one("#status", expect_type=StatusWidget, default=None)
            if status_widget:
                logging.info("StatusWidget found in DOM")
                logging.info(f"StatusWidget size: {status_widget.size}")
                logging.info(f"StatusWidget visible: {status_widget.visible}")
                logging.info(f"StatusWidget display: {status_widget.display}")
                logging.info(f"StatusWidget styles: {status_widget.styles}")
                
                # Check children
                children = list(status_widget.children)
                logging.info(f"StatusWidget has {len(children)} children")
                for i, child in enumerate(children):
                    logging.info(f"Child {i}: {child.__class__.__name__} (id={child.id})")
            else:
                logging.error("StatusWidget not found in DOM")
                
            # Debug PreviewWidget
            preview_widget = self.app.query_one("#preview", expect_type=PreviewWidget, default=None)
            if preview_widget:
                logging.info("PreviewWidget found in DOM")
                logging.info(f"PreviewWidget size: {preview_widget.size}")
                logging.info(f"PreviewWidget visible: {preview_widget.visible}")
            else:
                logging.error("PreviewWidget not found in DOM")
                
            # Debug containers
            main_container = self.app.query_one("#main-container", default=None)
            if main_container:
                logging.info("Main container found")
                logging.info(f"Main container size: {main_container.size}")
                logging.info(f"Main container children: {len(list(main_container.children))}")
            else:
                logging.error("Main container not found")
                
            status_container = self.app.query_one("#status-container", default=None)
            if status_container:
                logging.info("Status container found")
                logging.info(f"Status container size: {status_container.size}")
                logging.info(f"Status container children: {len(list(status_container.children))}")
            else:
                logging.error("Status container not found")
                
        except Exception as e:
            import traceback
            logging.error(f"Error in debug_widgets: {e}")
            logging.error(traceback.format_exc())

    def action_toggle_face_tracking(self):
        """Toggle face tracking on and off."""
        if not self.handler or not hasattr(self.handler, "face_tracker") or not self.handler.face_tracker:
            self.log.error("Face tracker not available")
            return
        
        # Toggle tracking active flag
        if hasattr(self.handler, "tracking_active"):
            self.handler.tracking_active = not self.handler.tracking_active
            
            # Update face tracker enabled state
            self.handler.face_tracker.tracking_enabled = self.handler.tracking_active
            
            # Toggle manual servo control flag
            if hasattr(self.handler, "disable_main_servo_control"):
                self.handler.disable_main_servo_control = self.handler.tracking_active
            
            # Log the action
            self.log.info(f"Face tracking {'enabled' if self.handler.tracking_active else 'disabled'}")
            
            # Show a status message
            tracking_status = "enabled" if self.handler.tracking_active else "disabled"
            self.handler.show_message(f"Face tracking {tracking_status}")
            
            # Update control panel button state if available
            try:
                control_panel = self.query_one(ControlPanel)
                if control_panel:
                    control_panel.toggle_button_state("face_tracking", self.handler.tracking_active)
            except Exception as e:
                self.log.error(f"Error updating UI for face tracking state: {e}")