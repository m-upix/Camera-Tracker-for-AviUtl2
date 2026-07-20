"""
Video loading module for Camera Motion Analyzer.

Handles video file reading and metadata extraction.
"""

import cv2
from pathlib import Path
from typing import Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class VideoLoader:
    """
    Loads video files and extracts metadata.
    
    Attributes:
        file_path (Path): Path to the video file.
        cap (cv2.VideoCapture): OpenCV video capture object.
        is_opened (bool): Whether the video file is successfully opened.
    """
    
    def __init__(self, file_path: str | Path) -> None:
        """
        Initialize VideoLoader with a video file.
        
        Args:
            file_path: Path to the video file.
            
        Raises:
            FileNotFoundError: If the video file does not exist.
            ValueError: If the file format is not supported.
        """
        self.file_path = Path(file_path)
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_opened = False
        
        self._validate_file()
        self._open_video()
    
    def _validate_file(self) -> None:
        """
        Validate that the video file exists and has a supported format.
        
        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file format is not supported.
        """
        if not self.file_path.exists():
            raise FileNotFoundError(f"Video file not found: {self.file_path}")
        
        suffix = self.file_path.suffix.lower()
        supported_formats = {".mp4", ".mov", ".avi", ".mkv"}
        
        if suffix not in supported_formats:
            raise ValueError(
                f"Unsupported video format: {suffix}. "
                f"Supported formats: {', '.join(supported_formats)}"
            )
    
    def _open_video(self) -> None:
        """
        Open the video file using OpenCV.
        
        Raises:
            RuntimeError: If the video file cannot be opened.
        """
        self.cap = cv2.VideoCapture(str(self.file_path))
        
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {self.file_path}")
        
        self.is_opened = True
    
    def get_metadata(self) -> Dict[str, Any]:
        """
        Extract and return video metadata.
        
        Returns:
            Dictionary containing:
                - filename (str): Name of the video file.
                - resolution (tuple): (width, height) of the video.
                - fps (float): Frames per second.
                - total_frames (int): Total number of frames.
                - duration (float): Duration in seconds.
                - codec (str): Codec name (if available).
        """
        if not self.is_opened or self.cap is None:
            raise RuntimeError("Video is not opened")
        
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Calculate duration
        duration = total_frames / fps if fps > 0 else 0
        
        # Try to get codec information
        fourcc_int = int(self.cap.get(cv2.CAP_PROP_FOURCC))
        codec = self._fourcc_to_codec_name(fourcc_int)
        
        return {
            "filename": self.file_path.name,
            "resolution": (width, height),
            "fps": fps,
            "total_frames": total_frames,
            "duration": duration,
            "codec": codec
        }
    
    @staticmethod
    def _fourcc_to_codec_name(fourcc_int: int) -> str:
        """
        Convert FOURCC integer to codec name string.
        
        Args:
            fourcc_int: FOURCC code as integer.
            
        Returns:
            Codec name string (4 characters), or "Unknown" if not recognized.
        """
        try:
            codec_bytes = bytes(
                [
                    fourcc_int & 0xFF,
                    (fourcc_int >> 8) & 0xFF,
                    (fourcc_int >> 16) & 0xFF,
                    (fourcc_int >> 24) & 0xFF
                ]
            )
            codec = codec_bytes.decode("ascii", errors="ignore").strip()
            return codec if codec else "Unknown"
        except Exception:
            return "Unknown"
    
    def read_frame(self) -> tuple[bool, Optional[Any]]:
        """
        Read the next frame from the video.
        
        Returns:
            Tuple of (success, frame):
                - success (bool): True if frame was read successfully.
                - frame (np.ndarray or None): The frame data, or None if failed.
        """
        if not self.is_opened or self.cap is None:
            return False, None
        
        ret, frame = self.cap.read()
        return ret, frame
    
    def release(self) -> None:
        """Release the video capture object."""
        if self.cap is not None:
            self.cap.release()
            self.is_opened = False
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()
