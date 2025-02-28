"""
Rich-based terminal UI handler for video servo interface.
"""

import os
import cv2
import climage
import threading
import time
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.text import Text
from rich.ansi import AnsiDecoder

class RichTerminalHandler:
    """Rich-based terminal handler for the video servo interface."""
    
    def __init__(self):
        """Initialize the Rich-based terminal handler."""
        from video_servo_interface import CONFIG
        
        self.console = Console()
        self.live = None
        self.status_line = ""
        self.interface_shown = False
        self._suppress_output = False
        self.last_preview_frame = None
        self.preview_mode = "normal"
        self.log_file_name = ""
        
        # Performance tracking
        self.last_render_time = 0
        self.processing_times = []  # Track last 10 frames for rolling average
        self.last_terminal_update = 0  # Add this to track terminal updates
        
        # Quality settings
        self.quality_level = "medium"  # low, medium, high
        self.target_fps = 10.0
        
        # Frame skipping for optimization
        self.skip_frames = False
        self.frame_count = 0
        
        # Terminal detection
        self.is_ghostty = 'GHOSTTY_RESOURCES_DIR' in os.environ
        if self.is_ghostty:
            # Ghostty has good Unicode support
            self.target_fps = 12.0  # Can handle higher FPS
        
        # Get refresh rate from config
        self.refresh_rate = CONFIG.get('terminal', {}).get('refresh_rate', 10)
        
        # Create the layout
        self.layout = Layout()
        
        # Configure layout structure with explicit minimum sizes
        self.layout.split(
            Layout(name="header", size=3, minimum_size=3),
            Layout(name="controls", size=8, minimum_size=7),  # Increased size
            Layout(name="content", minimum_size=12)  # Ensure minimum size for content
        )
        
        # Split content with more conservative ratio and explicit minimums
        self.layout["content"].split_row(
            Layout(name="preview", ratio=3, minimum_size=30),  # Increased ratio for preview
            Layout(name="status", ratio=2, minimum_size=15)    # Increased ratio for status
        )
    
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
        if not self._suppress_output:
            self.console.clear()
        self.interface_shown = False
    
    def show_interface(self, log_file):
        """Show the initial interface."""
        self.log_file_name = log_file  # Store for later use
        
        if not self.interface_shown and not self._suppress_output:
            # Update header section
            header_content = Text.from_markup(
                f"[bold]=== Pixy2 Video Servo Control ===[/bold]\n"
                f"Session log: {os.path.basename(log_file)}"
            )
            self.layout["header"].update(Panel(header_content, padding=(0, 2)))
            
            # Update controls section
            controls_content = Text.from_markup(
                "Controls (work in both terminal and video window):\n"
                "  [bold]a[/bold]/[bold]d[/bold] : Pan left/right\n"
                "  [bold]w[/bold]/[bold]s[/bold] : Tilt up/down\n"
                "  [bold]c[/bold]   : Center servos\n"
                "  [bold]r[/bold]   : Toggle recording\n"
                "  [bold]p[/bold]   : Toggle preview (normal > terminal > off)\n"
                "  [bold]l[/bold]   : Cycle quality (low > medium > high)\n"
                "  [bold]q[/bold]   : Quit"
            )
            self.layout["controls"].update(Panel(controls_content, title="Controls", padding=(0, 2)))
            
            # Initialize status section with padding to ensure proper containment
            self.layout["status"].update(Panel("Status information will appear here", title="Status", padding=(0, 2)))
            
            # Initialize preview section with padding to ensure proper containment
            self.layout["preview"].update(Panel("Preview will appear here", title="Preview", padding=(0, 2)))
            
            # Start Live display if not already started
            if self.live is None:
                self.live = Live(
                    self.layout, 
                    console=self.console,
                    screen=True,
                    refresh_per_second=self.refresh_rate
                    # Don't use vertical_overflow if not supported in your version
                )
                self.live.start()
            
            self.interface_shown = True
    
    def update_status(self, status):
        """Update the status line."""
        if not self._suppress_output:
            # Convert any ANSI escapes to Rich Text objects
            decoder = AnsiDecoder()
            if '\033[' in status:  # Check if status contains ANSI escapes
                status_text = decoder.decode(status)
            else:
                self.status_line = status
                status_text = status
                
            # If we have a Live display, update the status panel
            if self.live is not None and self.live.is_started:
                self.layout["status"].update(Panel(status_text, title="Status", padding=(0, 2)))
                # No need to call refresh as Live handles updates
    
    def show_message(self, message):
        """Show a temporary message without disturbing status."""
        if not self._suppress_output:
            # Temporarily show message in status area
            if self.live is not None and self.live.is_started:
                combined_text = Text()
                combined_text.append(message)
                combined_text.append("\n\n")
                combined_text.append(self.status_line)
                
                self.layout["status"].update(Panel(combined_text, title="Message"))
                
                # Use a timer to restore the original status after 2 seconds
                def restore_status():
                    if self.live is not None and self.live.is_started:
                        self.layout["status"].update(Panel(self.status_line, title="Status"))
                
                threading.Timer(2.0, restore_status).start()
    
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
            # Ensure live display is started for terminal preview
            if self.live is None or not self.live.is_started:
                self.show_interface(self.log_file_name)
            # Show message about mode change
            self.show_message(mode_messages.get(mode, f"Preview mode: {mode}"))
            
            # Make sure preview panel shows "Preparing preview..." during transition
            if self.live is not None and self.live.is_started:
                self.layout["preview"].update(Panel("Preparing preview...", title="Preview", padding=(0, 2)))
        elif self.preview_mode == "off":
            # For off mode, update the preview panel to show it's disabled
            if self.live is not None and self.live.is_started:
                self.layout["preview"].update(Panel("Preview disabled", title="Preview", padding=(0, 2)))
            # Show message about mode change
            self.show_message(mode_messages.get(mode, f"Preview mode: {mode}"))
        else:  # normal mode
            # For normal mode, update to show external window is active
            if self.live is not None and self.live.is_started:
                self.layout["preview"].update(Panel("Preview active in external window", title="Preview", padding=(0, 2)))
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
                    # Skip every other frame when skip_frames is enabled
                    return
                
                # Store current frame
                if frame is not None:
                    self.last_preview_frame = frame.copy()
                
                # Convert any ANSI escapes in status lines
                decoder = AnsiDecoder()
                clean_status_lines = []
                for line in status_lines:
                    try:
                        if isinstance(line, str):
                            if '\033[' in line:  # Check if line contains ANSI escapes
                                clean_status_lines.append(decoder.decode(line))
                            else:
                                clean_status_lines.append(Text(line))
                        else:
                            clean_status_lines.append(line)
                    except Exception as e:
                        # Handle decoding errors gracefully
                        clean_status_lines.append(Text(f"Status error: {str(e)}"))
                
                # Join status lines into a single Text object with line breaks
                status_content = Text()
                for i, line in enumerate(clean_status_lines):
                    if i > 0:
                        status_content.append("\n")
                    status_content.append(line)
                
                # Only proceed if we have a frame and live display
                if self.preview_mode == "terminal" and frame is not None and self.live is not None:
                    try:
                        # Convert frame to ASCII art
                        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        
                        # Get quality parameters
                        params = self.get_quality_params()
                        
                        # Adjust rendering width/height based on terminal size
                        try:
                            term_width, term_height = os.get_terminal_size()
                            # Increase margins significantly to prevent layout issues
                            params["width"] = min(params["width"], term_width - 50)  # Much larger margin
                            params["height"] = min(params["height"], term_height - 25)  # Increase vertical margin
                            
                            # Add a minimum size check to prevent negative dimensions
                            if params["width"] < 20 or params["height"] < 10:
                                # If terminal is too small, force minimal dimensions
                                params["width"] = 20
                                params["height"] = 10
                            
                            # Ghostty-specific optimizations
                            if self.is_ghostty and self.quality_level in ["medium", "high"]:
                                params["is_unicode"] = True
                                # Ghostty handles higher resolution well with reduced size
                                params["width"] = min(60, term_width - 50)  # Reduce width further for safety
                                params["height"] = min(30, term_height - 25)  # Reduce height for safety
                        except (OSError, AttributeError):
                            # Default if we can't get terminal size
                            # Use very conservative dimensions
                            params["width"] = 40
                            params["height"] = 20
                        
                        # Make sure size is always at least 20x10
                        params["width"] = max(20, params["width"])
                        params["height"] = max(10, params["height"])
                        
                        # Resize the frame with the adjusted parameters
                        resized_frame = cv2.resize(rgb_frame, (params["width"], params["height"]))
                        
                        # Convert to ASCII/ANSI art then to Rich Text to prevent layout issues
                        output_str = climage.convert_array(
                            resized_frame,
                            is_unicode=params["is_unicode"],
                            is_8color=params["is_8color"],
                            is_256color=params["is_256color"],
                            is_truecolor=params["is_truecolor"]
                        )
                        
                        # Convert ANSI output to Rich Text
                        output_text = Text.from_ansi(output_str)
                        
                        # Update preview panel with the ASCII art
                        self.layout["preview"].update(
                            Panel(
                                output_text, 
                                title="Preview",
                                padding=(0, 2)  # Use padding in the panel instead
                            )
                        )
                    except Exception as e:
                        # Fall back to a safe error display if rendering fails
                        error_message = f"Preview rendering error: {str(e)}"
                        self.layout["preview"].update(Panel(error_message, title="Preview Error", padding=(0, 2)))
                
                # Update status panel with safety checks
                try:
                    # Update status panel
                    self.layout["status"].update(
                        Panel(
                            status_content, 
                            title="Status",
                            padding=(0, 2)  # Use padding in the panel instead
                        )
                    )
                except Exception as e:
                    # Fall back to simple text if panel update fails
                    error_message = f"Status panel error: {str(e)}"
                    self.layout["status"].update(Panel(error_message, title="Status Error", padding=(0, 2)))
                
                # Store last update time
                self.last_terminal_update = time.time()
                
                # Add performance metrics to status
                avg_time = sum(self.processing_times) / max(1, len(self.processing_times))
                fps = 1.0 / max(0.001, avg_time)
                perf_text = Text(f"\nFPS: {fps:.1f} | Process Time: {avg_time*1000:.1f}ms")
                status_content.append(perf_text)
                
                # Add quality indicator
                quality_indicators = {
                    "low": "[red]■[/red]□□",
                    "medium": "[yellow]■■[/yellow]□",
                    "high": "[green]■■■[/green]"
                }
                quality_text = Text(f"\nQuality: {quality_indicators.get(self.quality_level, '□□□')}")
                status_content.append(quality_text)
                
                # Add frame skipping status
                if self.skip_frames:
                    status_content.append(Text(" [SKIPPING FRAMES]"))
                
                # Update status panel with status lines
                self.layout["status"].update(Panel(status_content, title="Status"))
                
                # End performance timing
                render_time = time.time() - start_time
                
                # Add to processing times list (keep last 10)
                self.processing_times.append(render_time)
                if len(self.processing_times) > 10:
                    self.processing_times.pop(0)
                
                # Adaptive frame skipping based on performance
                if len(self.processing_times) > 5:  # Need enough data for meaningful average
                    avg_time = sum(self.processing_times) / len(self.processing_times)
                    target_time = 1.0 / self.target_fps  # Target time per frame
                    
                    # Adjust frame skipping based on performance
                    if avg_time > target_time * 1.2:  # If we're 20% slower than target
                        self.skip_frames = True
                    elif avg_time < target_time * 0.8:  # If we're 20% faster than target
                        self.skip_frames = False
            except Exception as e:
                # Global error handler for the entire render method
                import logging
                logging.error(f"Terminal render error: {str(e)}")
                # Try to update the UI with a simple error message
                try:
                    if self.live is not None and self.live.is_started:
                        self.layout["preview"].update(Panel(f"Render error: {str(e)}", title="Error", padding=(0, 2)))
                except Exception:
                    # If even that fails, we can't do much more
                    pass
        if self.preview_mode in ["normal", "off"] and self.last_preview_frame is not None:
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
                    inactive_status = Text()
                    if status_lines:
                        try:
                            if isinstance(status_content, Text):
                                inactive_status = status_content.copy()
                                # Add [INACTIVE] to the first line
                                first_line = Text(" [INACTIVE]")
                                if len(inactive_status.plain) > 0:
                                    # Find the first newline or end of text
                                    newline_pos = inactive_status.plain.find('\n')
                                    if newline_pos == -1:
                                        newline_pos = len(inactive_status.plain)
                                    
                                    # Insert [INACTIVE] at that position
                                    inactive_status.insert_text(newline_pos, first_line)
                            else:
                                # Fallback if status_content is not a Text object
                                inactive_status = Text(str(status_content) + " [INACTIVE]")
                        except Exception as e:
                            # If text processing fails, fall back to simple message
                            inactive_status = Text(f"Status display error: {str(e)}")
                    
                    # Update preview panel with proper error handling
                    try:
                        self.layout["preview"].update(Panel(output, title="Preview [Inactive]"))
                    except Exception as e:
                        self.layout["preview"].update(Panel(f"Preview error: {str(e)}", title="Preview Error"))
                    
                    # Update status panel with proper error handling
                    try:
                        self.layout["status"].update(Panel(inactive_status, title="Status"))
                    except Exception as e:
                        self.layout["status"].update(Panel(f"Status error: {str(e)}", title="Status Error"))
                except Exception as e:
                    # Global error handler for inactive preview rendering
                    logging.error(f"Inactive preview render error: {str(e)}")
                    try:
                        if self.live is not None and self.live.is_started:
                            self.layout["preview"].update(Panel(f"Render error: {str(e)}", title="Error", padding=(0, 2)))
                    except Exception:
                        # If even that fails, we can't do much more
                        pass

# Note: The integration with the main application will require creating a factory function
# and modifying setup_logging() to use it. 
