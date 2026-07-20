"""
Frame extraction module for Camera Motion Analyzer.

Handles extraction and saving of frames from video files.
"""

import cv2
from pathlib import Path
from typing import Optional, Callable
import logging

from .video_loader import VideoLoader

logger = logging.getLogger(__name__)


class FrameExtractor:
    """
    Extracts and saves frames from video files.
    
    Attributes:
        video_loader (VideoLoader): VideoLoader instance.
        output_dir (Path): Directory where frames will be saved.
    """
    
    def __init__(
        self,
        video_loader: VideoLoader,
        output_dir: str | Path,
        frame_filename_format: str = "{:06d}.png"
    ) -> None:
        """
        Initialize FrameExtractor.
        
        Args:
            video_loader: VideoLoader instance for the video.
            output_dir: Directory where frames will be saved.
            frame_filename_format: Format string for frame filenames.
                Should include a format placeholder for frame number.
        """
        self.video_loader = video_loader
        self.output_dir = Path(output_dir)
        self.frame_filename_format = frame_filename_format
        
        self._create_output_directory()
    
    def _create_output_directory(self) -> None:
        """
        Create the output directory if it doesn't exist.
        
        Raises:
            RuntimeError: If directory creation fails.
        """
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            raise RuntimeError(
                f"Failed to create output directory {self.output_dir}: {e}"
            )
    
    def extract_all_frames(
        self,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> int:
        """
        Extract all frames from the video and save them.
        
        Args:
            progress_callback: Optional callback function called during extraction.
                Should accept (current_frame, total_frames) as arguments.
        
        Returns:
            Number of frames successfully extracted.
            
        Raises:
            RuntimeError: If frame reading or saving fails.
        """
        metadata = self.video_loader.get_metadata()
        total_frames = metadata["total_frames"]
        
        frame_count = 0
        
        try:
            while True:
                ret, frame = self.video_loader.read_frame()
                
                if not ret:
                    break
                
                frame_count += 1
                
                # Generate filename with zero-padding
                filename = self.frame_filename_format.format(frame_count)
                output_path = self.output_dir / filename
                
                # Save frame as PNG
                success = cv2.imwrite(str(output_path), frame)
                
                if not success:
                    raise RuntimeError(
                        f"Failed to save frame {frame_count} to {output_path}"
                    )
                
                # Call progress callback if provided
                if progress_callback is not None:
                    progress_callback(frame_count, total_frames)
        
        except Exception as e:
            raise RuntimeError(f"Error during frame extraction: {e}")
        
        return frame_count
