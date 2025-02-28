import time
import logging
import numpy as np
from typing import List, Tuple, Optional, Any, Dict

# Configure logging
logger = logging.getLogger("media_sync")
logger.setLevel(logging.INFO)

class MediaTimestampGenerator:
    """Provides consistent timestamps for both audio and video streams"""
    def __init__(self):
        """Initialize with the current time as the starting point"""
        self.start_time = time.time()
        logger.debug("Initialized MediaTimestampGenerator with start_time=%f", self.start_time)
    
    def get_timestamp(self) -> int:
        """Return elapsed time in milliseconds since recording started"""
        return int((time.time() - self.start_time) * 1000)

    def reset(self):
        """Reset the start time to the current time"""
        self.start_time = time.time()
        logger.debug("Reset MediaTimestampGenerator with new start_time=%f", self.start_time)


class SynchronizedMediaHandler:
    """Manages synchronized access to audio and video streams"""
    def __init__(self, max_buffer_size=30):
        """Initialize with empty buffers
        
        Args:
            max_buffer_size: Maximum number of frames to keep in each buffer
        """
        self.audio_frames: List[Tuple[int, bytes]] = []  # List of (timestamp, audio_data) tuples
        self.video_frames: List[Tuple[int, np.ndarray]] = []  # List of (timestamp, frame) tuples
        self.max_buffer_size = max_buffer_size
        logger.debug("Initialized SynchronizedMediaHandler with max_buffer_size=%d", max_buffer_size)
        
    def add_audio_frame(self, timestamp: int, audio_data: bytes):
        """Add an audio frame with its timestamp to the buffer"""
        self.audio_frames.append((timestamp, audio_data))
        self._trim_buffer(self.audio_frames)
        
    def add_video_frame(self, timestamp: int, frame: np.ndarray):
        """Add a video frame with its timestamp to the buffer"""
        self.video_frames.append((timestamp, frame))
        self._trim_buffer(self.video_frames)
        
    def _trim_buffer(self, buffer: List):
        """Remove oldest frames if buffer exceeds max size"""
        while len(buffer) > self.max_buffer_size:
            buffer.pop(0)
            
    def get_synchronized_frame(self, target_timestamp: Optional[int] = None) -> Tuple[Optional[Tuple[int, bytes]], Optional[Tuple[int, np.ndarray]]]:
        """Get the closest audio and video frames for the given timestamp
        
        Args:
            target_timestamp: Timestamp to sync to, or None to use latest audio timestamp
            
        Returns:
            Tuple of (closest_audio_frame, closest_video_frame)
            Each frame is a tuple of (timestamp, data)
        """
        if not self.audio_frames or not self.video_frames:
            return None, None
            
        # If no timestamp provided, use the latest audio timestamp as reference
        if target_timestamp is None:
            target_timestamp = self.audio_frames[-1][0]
            
        # Find closest audio frame
        closest_audio = min(self.audio_frames, 
                          key=lambda x: abs(x[0] - target_timestamp))
                          
        # Find closest video frame
        closest_video = min(self.video_frames, 
                          key=lambda x: abs(x[0] - target_timestamp))
                          
        return closest_audio, closest_video
    
    def clear(self):
        """Clear all frames from buffers"""
        self.audio_frames.clear()
        self.video_frames.clear()
        
    def get_sync_quality(self) -> Dict[str, Any]:
        """Calculate synchronization quality metrics
        
        Returns:
            Dictionary with sync quality metrics:
            - avg_drift: Average time difference between matched frames (ms)
            - max_drift: Maximum time difference between matched frames (ms)
            - frame_count: Number of frames analyzed
        """
        if not self.audio_frames or not self.video_frames:
            return {"avg_drift": 0, "max_drift": 0, "frame_count": 0}
            
        drifts = []
        # For each audio frame, find the closest video frame and calculate drift
        for audio_ts, _ in self.audio_frames:
            closest_video = min(self.video_frames, key=lambda x: abs(x[0] - audio_ts))
            drift = abs(audio_ts - closest_video[0])
            drifts.append(drift)
            
        return {
            "avg_drift": np.mean(drifts) if drifts else 0,
            "max_drift": max(drifts) if drifts else 0,
            "frame_count": len(drifts)
        }


def align_video_to_audio(video_frames: List[Tuple[int, np.ndarray]], 
                        audio_timestamps: List[int]) -> List[np.ndarray]:
    """Align video frames to audio timestamps
    
    Args:
        video_frames: List of (timestamp, frame) tuples
        audio_timestamps: List of audio timestamps to align with
        
    Returns:
        List of aligned video frames
    """
    aligned_frames = []
    for audio_ts in audio_timestamps:
        # Find closest video frame to each audio timestamp
        if not video_frames:
            # No video frames available
            return []
            
        closest_video = min(video_frames, key=lambda x: abs(x[0] - audio_ts))
        aligned_frames.append(closest_video[1])  # Add the frame
    
    return aligned_frames 