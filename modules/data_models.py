"""
Data models for Camera Motion Analyzer.

Provides common dataclasses for data exchange between modules.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np


@dataclass
class VideoInfo:
    """Video metadata information."""
    filename: str
    resolution: tuple[int, int]
    fps: float
    total_frames: int
    duration: float
    codec: str


@dataclass
class FrameExtractionResult:
    """Result from frame extraction."""
    success: bool
    frame_count: int
    frames_directory: Path
    error: Optional[Exception] = None


@dataclass
class FeaturePoint:
    """A single feature point with its properties."""
    keypoint: Any  # cv2.KeyPoint
    descriptor: Optional[np.ndarray] = None


@dataclass
class FeatureResult:
    """Result from feature detection."""
    success: bool
    total_images: int
    average_features: float
    min_features: int
    max_features: int
    features_data: List[Dict[str, Any]] = field(default_factory=list)
    features_directory: Optional[Path] = None
    csv_path: Optional[Path] = None
    keypoints_dict: Dict[str, List[Any]] = field(default_factory=dict)
    descriptors_dict: Dict[str, Optional[np.ndarray]] = field(default_factory=dict)
    error: Optional[Exception] = None


@dataclass
class Match:
    """A single feature match between two frames."""
    query_idx: int
    train_idx: int
    distance: float


@dataclass
class TrackingResult:
    """Result from feature tracking/matching."""
    success: bool
    total_pairs: int
    average_matches: float
    min_matches: int
    max_matches: int
    matches_data: List[Dict[str, Any]] = field(default_factory=list)
    tracks_directory: Optional[Path] = None
    csv_path: Optional[Path] = None
    good_matches_dict: Dict[str, List[Any]] = field(default_factory=dict)
    error: Optional[Exception] = None


@dataclass
class CameraPose:
    """Camera pose between two frames."""
    frame1: str
    frame2: str
    rotation_matrix: np.ndarray
    translation_vector: np.ndarray
    inlier_count: int
    match_count: int


@dataclass
class PoseResult:
    """Result from pose estimation."""
    success: bool
    total_pairs: int
    average_inliers: float
    min_inliers: int
    max_inliers: int
    poses_data: List[Dict[str, Any]] = field(default_factory=list)
    poses_directory: Optional[Path] = None
    camera_poses: List[CameraPose] = field(default_factory=list)
    error: Optional[Exception] = None


@dataclass
class PipelineResult:
    """Final result from the entire pipeline."""
    success: bool
    elapsed_time: float
    output_directory: Path

    video_info: Optional[VideoInfo] = None
    frame_result: Optional[FrameExtractionResult] = None
    feature_result: Optional[FeatureResult] = None
    tracking_result: Optional[TrackingResult] = None
    pose_result: Optional[PoseResult] = None

    error: Optional[Exception] = None
    error_stage: Optional[str] = None

    def summary(self) -> Dict[str, Any]:
        """Get a summary of the pipeline results."""
        return {
            "success": self.success,
            "elapsed_time": self.elapsed_time,
            "output_directory": str(self.output_directory),
            "video_info": {
                "filename": self.video_info.filename,
                "resolution": self.video_info.resolution,
                "fps": self.video_info.fps,
                "total_frames": self.video_info.total_frames,
                "duration": self.video_info.duration,
                "codec": self.video_info.codec
            } if self.video_info else None,
            "frames": self.frame_result.frame_count if self.frame_result else 0,
            "features": {
                "total_images": self.feature_result.total_images,
                "average": self.feature_result.average_features
            } if self.feature_result else None,
            "tracking": {
                "total_pairs": self.tracking_result.total_pairs,
                "average_matches": self.tracking_result.average_matches
            } if self.tracking_result else None,
            "poses": {
                "total_pairs": self.pose_result.total_pairs,
                "average_inliers": self.pose_result.average_inliers
            } if self.pose_result else None,
            "error": str(self.error) if self.error else None,
            "error_stage": self.error_stage
        }
