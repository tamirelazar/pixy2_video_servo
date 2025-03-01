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

class TextualTerminalHandler:
    """Textual-based terminal handler for the video servo interface."""
    
    def __init__(self):
        """Initialize the Textual-based terminal handler."""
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
        self.preview_mode = "normal"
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
                    # Log successful mounting for debugging
                    import logging
                    logging.info("ServoApp mounted successfully")
                    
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
                        
                        # Start the app in a separate thread to not block the main thread
                        def run_app():
                            try:
                                self.app.run()
                            except Exception as e:
                                logging.error(f"Textual app execution error: {str(e)}")
                                import traceback
                                logging.error(traceback.format_exc())
                        
                        app_thread = threading.Thread(target=run_app, daemon=True)
                        app_thread.start()
                        
                        # Give the app more time to start and fully initialize
                        time.sleep(0.5)
                    except Exception as e:
                        logging.error(f"Error creating or running Textual app: {e}")
                        import traceback
                        logging.error(traceback.format_exc())
                        return
                
                # Add a retry mechanism for widget queries
                def query_widget_with_retry(widget_id, max_retries=3, retry_delay=0.2):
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
                
                # Update header with retry
                header = query_widget_with_retry("header")
                if header:
                    try:
                        header.update(f"=== Pixy2 Video Servo Control ===\nSession log: {os.path.basename(log_file)}")
                    except Exception as e:
                        logging.error(f"Error updating header: {e}")
                
                self.interface_shown = True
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
        """Set the preview mode (normal, terminal, off)."""
        self.preview_mode = mode
        
        # Show a message about the mode change
        mode_messages = {
            "normal": "Preview mode: NORMAL (external window)",
            "terminal": "Preview mode: TERMINAL (in console)",
            "off": "Preview mode: OFF"
        }
        
        # Update UI based on mode
        if self.preview_mode == "terminal":
            # Ensure app is running for terminal preview
            if not self.interface_shown:
                self.show_interface(self.log_file_name)
                
            # Show message about mode change
            self.show_message(mode_messages.get(mode, f"Preview mode: {mode}"))
            
            # Update preview widget with "Preparing preview..." message
            preview_widget = self._query_widget_with_retry("preview")
            if preview_widget:
                try:
                    preview_widget.update("Preparing preview...")
                except Exception:
                    pass
                    
        elif self.preview_mode == "off":
            # For off mode, update the preview widget to show it's disabled
            preview_widget = self._query_widget_with_retry("preview")
            if preview_widget:
                try:
                    preview_widget.update("Preview disabled")
                except Exception:
                    pass
                    
            # Show message about mode change
            self.show_message(mode_messages.get(mode, f"Preview mode: {mode}"))
            
        else:  # normal mode
            # For normal mode, update to show external window is active
            preview_widget = self._query_widget_with_retry("preview")
            if preview_widget:
                try:
                    preview_widget.update("Preview active in external window")
                except Exception:
                    pass
                    
            # Show message about mode change
            self.show_message(mode_messages.get(mode, f"Preview mode: {mode}"))
        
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