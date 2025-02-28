# Rich UI Video Feed Improvements - Implementation Checklist

## 1. Performance Measurement (30 minutes)
- [x] Add frame timing measurements to `rich_terminal_handler.py`
  ```python
  # Add to RichTerminalHandler.__init__
  self.last_render_time = 0
  self.processing_times = []  # Track last 10 frames for rolling average
  
  # Add to render_preview() at start
  start_time = time.time()
  
  # Add to render_preview() at end
  self.last_render_time = time.time() - start_time
  self.processing_times.append(self.last_render_time)
  if len(self.processing_times) > 10:
      self.processing_times.pop(0)
  ```
- [x] Display FPS/performance in status area
  ```python
  # Add to status display
  avg_time = sum(self.processing_times) / max(1, len(self.processing_times))
  fps = 1.0 / max(0.001, avg_time)
  status_content += f"\nFPS: {fps:.1f} | Process Time: {avg_time*1000:.1f}ms"
  ```
- [x] Run program to verify metrics display correctly

## 2. Adaptive Quality Settings (45 minutes)
- [x] Add quality level configuration
  ```python
  # Add to RichTerminalHandler.__init__
  self.quality_level = "medium"  # low, medium, high
  self.target_fps = 10.0
  ```
- [x] Implement quality level-based rendering
  ```python
  # Add as new method in RichTerminalHandler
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
  ```
- [x] Update the frame conversion code to use quality params
  ```python
  # Update in render_preview method
  params = self.get_quality_params()
  resized_frame = cv2.resize(rgb_frame, (params["width"], params["height"]))
  output = climage.convert_array(
      resized_frame,
      is_unicode=params["is_unicode"],
      is_8color=params["is_8color"],
      is_256color=params["is_256color"],
      is_truecolor=params["is_truecolor"]
  )
  ```
- [x] Add automatic quality adjustment based on performance
  ```python
  # Add to end of render_preview
  if len(self.processing_times) >= 5:  # Wait for a few frames to get reliable metrics
      avg_time = sum(self.processing_times) / len(self.processing_times)
      target_time = 1.0 / self.target_fps
      
      if avg_time > target_time * 1.2:
          # Too slow - reduce quality
          if self.quality_level == "medium":
              self.quality_level = "low"
          elif self.quality_level == "high":
              self.quality_level = "medium"
      elif avg_time < target_time * 0.5:
          # Fast enough - can increase quality
          if self.quality_level == "low":
              self.quality_level = "medium"
          elif self.quality_level == "medium":
              self.quality_level = "high"
  ```
- [x] Run program to verify quality adjustment works

## 3. Key Command for Quality Control (15 minutes)
- [x] Add key command to manually control quality
  ```python
  # Add to video_servo_interface.py in handle_key_event function
  elif key == ord('l') and is_new_press and terminal:  # Using 'l' for quality since 'q' is already used for quit
      quality_levels = ["low", "medium", "high"]
      current = terminal.quality_level if hasattr(terminal, 'quality_level') else "medium"
      next_index = (quality_levels.index(current) + 1) % len(quality_levels)
      terminal.quality_level = quality_levels[next_index]
      terminal.show_message(f"Quality set to: {terminal.quality_level}")
  ```
- [x] Run program to verify quality can be changed with key command

## 4. Frame Processing Optimization (30 minutes)
- [x] Add frame skipping when CPU usage is high
  ```python
  # Add to RichTerminalHandler.__init__
  self.skip_frames = False
  self.frame_count = 0
  
  # Update render_preview
  self.frame_count += 1
  
  # Near the beginning, after checking last_render_time
  if self.skip_frames and self.frame_count % 2 != 0:
      # Skip every other frame when skip_frames is enabled
      return
      
  # Update quality adjustment code
  if avg_time > target_time * 1.5:
      # Much too slow - enable frame skipping
      self.skip_frames = True
  elif avg_time < target_time * 0.8:
      # Fast enough - disable frame skipping
      self.skip_frames = False
  ```
- [x] Display frame skipping status in UI
  ```python
  # Add to status display
  if self.skip_frames:
      status_content += " [SKIPPING FRAMES]"
  ```
- [x] Run program to verify frame skipping activates under load

## 5. Terminal Size Awareness (20 minutes)
- [x] Add terminal size detection
  ```python
  # Add to render_preview at beginning
  try:
      term_width, term_height = os.get_terminal_size()
      # Adjust rendering width/height based on terminal size
      params = self.get_quality_params()
      params["width"] = min(params["width"], term_width - 20)  # Leave room for status
      params["height"] = min(params["height"], term_height - 15)  # Leave room for UI
  except (OSError, AttributeError):
      # Default if we can't get terminal size
      params = self.get_quality_params()
  ```
- [x] Run program to verify terminal size is respected

## 6. Ghostty Terminal Detection (20 minutes)
- [x] Add terminal detection logic
  ```python
  # Add to RichTerminalHandler.__init__
  self.is_ghostty = 'GHOSTTY_RESOURCES_DIR' in os.environ
  if self.is_ghostty:
      # Ghostty has good Unicode support
      self.target_fps = 12.0  # Can handle higher FPS
  ```
- [x] Add Ghostty-optimized rendering
  ```python
  # In render_preview, if Ghostty is detected, prefer Unicode mode
  if self.is_ghostty and self.quality_level in ["medium", "high"]:
      params["is_unicode"] = True
      # Ghostty handles higher resolution well
      params["width"] = min(100, term_width - 20)
      params["height"] = min(50, term_height - 15)
  ```
- [x] Run program to verify Ghostty optimizations activate

## 7. UI Improvements (20 minutes)
- [x] Add quality indicator to the UI
  ```python
  # Update header or status section
  quality_indicators = {
      "low": "[red]■[/red]□□",
      "medium": "[yellow]■■[/yellow]□",
      "high": "[green]■■■[/green]"
  }
  status_content += f"\nQuality: {quality_indicators.get(self.quality_level, '□□□')}"
  ```
- [x] Run program to verify quality indicator displays correctly

## Final Review
- [x] Verify all features work together
- [x] Check CPU usage and rendering quality
- [x] Document any issues or further improvements needed

## Testing Notes
- After each step, run `python src/video_servo_interface.py`
- If something breaks, revert the last change and debug
- Focus on improving performance while maintaining usable quality