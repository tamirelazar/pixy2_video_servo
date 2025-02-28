"""
Rich-based terminal UI handler for video servo interface.
This is a template to get started with the implementation.
"""

import os
import cv2
import climage  # Assuming this is your current ASCII art generator
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.text import Text

class RichTerminalHandler:
    """Rich-based terminal handler for the video servo interface."""
    
    def __init__(self):
        """Initialize the Rich-based terminal handler."""
        self.console = Console()
        self.live = None
        self.status_line = ""
        self.interface_shown = False
        self._suppress_output = False
        self.last_preview_frame = None
        self.preview_mode = "normal"
        
        # Create the layout
        self.layout = Layout()
        
        # Configure layout structure
        self.layout.split(
            Layout(name="header", size=3),
            Layout(name="controls", size=7),
            Layout(name="content")
        )
        
        # Split content for preview and status
        self.layout["content"].split_row(
            Layout(name="preview", ratio=2),
            Layout(name="status", ratio=1)
        )
    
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
        if not self.interface_shown and not self._suppress_output:
            # Update header section
            header_content = Text.from_markup(
                f"[bold]=== Pixy2 Video Servo Control ===[/bold]\n"
                f"Session log: {os.path.basename(log_file)}"
            )
            self.layout["header"].update(Panel(header_content))
            
            # Update controls section
            controls_content = Text.from_markup(
                "Controls (work in both terminal and video window):\n"
                "  [bold]a[/bold]/[bold]d[/bold] : Pan left/right\n"
                "  [bold]w[/bold]/[bold]s[/bold] : Tilt up/down\n"
                "  [bold]c[/bold]   : Center servos\n"
                "  [bold]r[/bold]   : Toggle recording\n"
                "  [bold]p[/bold]   : Toggle preview\n"
                "  [bold]q[/bold]   : Quit"
            )
            self.layout["controls"].update(Panel(controls_content, title="Controls"))
            
            # Initialize status section
            self.layout["status"].update(Panel("Status information will appear here", title="Status"))
            
            # Initialize preview section
            self.layout["preview"].update(Panel("Preview will appear here", title="Preview"))
            
            # Start Live display if not already started
            if self.live is None:
                self.live = Live(
                    self.layout, 
                    console=self.console,
                    screen=True,
                    refresh_per_second=5
                )
                self.live.start()
            
            self.interface_shown = True
    
    def update_status(self, status):
        """Update the status line."""
        if not self._suppress_output:
            self.status_line = status
            
            # If we have a Live display, update the status panel
            if self.live is not None and self.live.is_started:
                self.layout["status"].update(Panel(status, title="Status"))
                # No need to call refresh as Live handles updates
    
    def show_message(self, message):
        """Show a temporary message without disturbing status."""
        if not self._suppress_output:
            # Temporarily show message in status area
            if self.live is not None and self.live.is_started:
                self.layout["status"].update(Panel(
                    f"{message}\n\n{self.status_line}", 
                    title="Message"
                ))
                # Restore original status after a brief delay - in a real implementation
                # you might use threading.Timer for this
    
    def set_preview_mode(self, mode):
        """Set the preview mode (normal, terminal, off)."""
        self.preview_mode = mode
        # Update UI based on mode
        if self.preview_mode == "terminal":
            # Ensure live display is started for terminal preview
            if self.live is None or not self.live.is_started:
                self.show_interface("current_log.txt")  # You might need to store log_file name
        
    def render_preview(self, frame, status_lines):
        """Render preview in terminal."""
        if not self._suppress_output:
            # Store current frame
            if frame is not None:
                self.last_preview_frame = frame.copy()
            
            # Only proceed if we have a frame and live display
            if self.preview_mode == "terminal" and frame is not None and self.live is not None:
                # Convert frame to ASCII art (similar to your existing code)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                resized_frame = cv2.resize(rgb_frame, (60, 30))
                output = climage.convert_array(
                    resized_frame, 
                    is_unicode=False, 
                    is_8color=True,
                    is_256color=False, 
                    is_truecolor=False
                )
                
                # Update preview panel
                self.layout["preview"].update(Panel(output, title="Preview"))
                
                # Update status panel with status lines
                status_content = "\n".join(status_lines)
                self.layout["status"].update(Panel(status_content, title="Status"))
                
                # No need to call refresh as Live handles updates
            
            elif self.preview_mode in ["normal", "off"] and self.last_preview_frame is not None:
                # Show inactive preview (you could implement this similarly to your existing code)
                pass

# Note: The integration with the main application will require creating a factory function
# and modifying setup_logging() to use it. 