"""
Trajectory builder module for Camera Motion Analyzer.

Builds camera trajectory by accumulating relative poses into world coordinates.
"""

import numpy as np
import json
import csv
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging
from datetime import datetime

from .data_models import PoseResult, CameraPose, TrajectoryResult

logger = logging.getLogger(__name__)


class TrajectoryBuilder:
    """
    Builds camera trajectory in world coordinates from relative pose estimations.

    Accumulates rotation matrices and translation vectors to create
    a world-coordinate trajectory of the camera.

    Attributes:
        output_dir (Path): Directory where trajectory data will be saved.
        camera_poses (List[CameraPose]): List of accumulated camera poses.
        pose_matrix_chain (np.ndarray): Accumulated 4x4 pose matrix.
    """

    def __init__(self, output_dir: str | Path) -> None:
        """
        Initialize TrajectoryBuilder.

        Args:
            output_dir: Directory where trajectory data will be saved.

        Raises:
            RuntimeError: If output directory creation fails.
        """
        self.output_dir = Path(output_dir)
        self.camera_poses: List[CameraPose] = []
        self.pose_matrix_chain = np.eye(4)  # Start with identity matrix

        self._create_output_directory()

    def _create_output_directory(self) -> None:
        """
        Create the output directory if it doesn't exist.

        Raises:
            RuntimeError: If directory creation fails.
        """
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            logger.debug(f"Trajectory output directory ready: {self.output_dir}")
        except Exception as e:
            raise RuntimeError(
                f"Failed to create output directory {self.output_dir}: {e}"
            )

    def _build_pose_matrix(
        self,
        rotation: np.ndarray,
        translation: np.ndarray
    ) -> np.ndarray:
        """
        Build 4x4 homogeneous transformation matrix from R and t.

        Args:
            rotation: 3x3 rotation matrix.
            translation: 3x1 translation vector.

        Returns:
            4x4 homogeneous transformation matrix.

        Raises:
            ValueError: If matrix dimensions are invalid.
        """
        if rotation.shape != (3, 3):
            raise ValueError(f"Expected rotation matrix of shape (3, 3), got {rotation.shape}")

        if translation.shape != (3, 1) and translation.shape != (3,):
            raise ValueError(
                f"Expected translation vector of shape (3,) or (3, 1), got {translation.shape}"
            )

        # Ensure translation is column vector
        if translation.shape == (3,):
            translation = translation.reshape(3, 1)

        # Build 4x4 matrix
        pose_matrix = np.eye(4)
        pose_matrix[0:3, 0:3] = rotation
        pose_matrix[0:3, 3] = translation.flatten()

        return pose_matrix

    def _validate_pose_data(
        self,
        rotation: np.ndarray,
        translation: np.ndarray
    ) -> None:
        """
        Validate rotation matrix and translation vector.

        Args:
            rotation: 3x3 rotation matrix.
            translation: 3x1 or 3 translation vector.

        Raises:
            ValueError: If data is invalid.
        """
        # Check rotation matrix shape
        if rotation.shape != (3, 3):
            raise ValueError(
                f"Invalid rotation matrix shape: expected (3, 3), got {rotation.shape}"
            )

        # Check translation vector shape
        if translation.shape not in [(3,), (3, 1)]:
            raise ValueError(
                f"Invalid translation vector shape: expected (3,) or (3, 1), got {translation.shape}"
            )

        # Check for NaN or Inf
        if np.any(np.isnan(rotation)) or np.any(np.isinf(rotation)):
            raise ValueError("Rotation matrix contains NaN or Inf values")

        if np.any(np.isnan(translation)) or np.any(np.isinf(translation)):
            raise ValueError("Translation vector contains NaN or Inf values")

    def accumulate_pose(
        self,
        frame_index: int,
        rotation: np.ndarray,
        translation: np.ndarray
    ) -> CameraPose:
        """
        Accumulate a relative pose into world coordinates.

        Args:
            frame_index: Index of the frame.
            rotation: 3x3 rotation matrix (relative pose).
            translation: 3x1 or 3 translation vector (relative pose).

        Returns:
            CameraPose in world coordinates.

        Raises:
            ValueError: If pose data is invalid.
            RuntimeError: If accumulation fails.
        """
        try:
            # Validate input
            self._validate_pose_data(rotation, translation)

            # Build relative pose matrix
            relative_pose = self._build_pose_matrix(rotation, translation)

            # Accumulate in world coordinates
            self.pose_matrix_chain = self.pose_matrix_chain @ relative_pose

            # Extract world rotation and translation
            world_rotation = self.pose_matrix_chain[0:3, 0:3]
            world_translation = self.pose_matrix_chain[0:3, 3]

            # Create CameraPose
            camera_pose = CameraPose(
                frame_index=frame_index,
                rotation=world_rotation.copy(),
                translation=world_translation.copy(),
                pose_matrix=self.pose_matrix_chain.copy()
            )

            self.camera_poses.append(camera_pose)

            # Log current state (DEBUG level)
            logger.debug(
                f"Frame {frame_index}: "
                f"Position=[{world_translation[0]:.4f}, {world_translation[1]:.4f}, {world_translation[2]:.4f}]"
            )

            return camera_pose

        except ValueError as e:
            logger.warning(f"Pose skip at frame {frame_index}: {e}")
            raise
        except Exception as e:
            raise RuntimeError(f"Error accumulating pose for frame {frame_index}: {e}")

    def process(self, pose_result: PoseResult) -> TrajectoryResult:
        """
        Process pose estimation result to build trajectory.

        Args:
            pose_result: PoseResult from PoseEstimator.

        Returns:
            TrajectoryResult containing accumulated camera poses.

        Raises:
            ValueError: If pose_result is invalid.
            RuntimeError: If processing fails.
        """
        logger.info("Trajectory Build Started")

        if not pose_result.success or not pose_result.poses_data:
            logger.warning("Pose estimation was not successful or contains no data")
            return TrajectoryResult(
                success=False,
                camera_poses=[],
                frame_count=0,
                output_directory=self.output_dir,
                error=ValueError("Invalid or empty pose_result")
            )

        try:
            # Initialize with first frame at origin
            first_pose = CameraPose(
                frame_index=0,
                rotation=np.eye(3),
                translation=np.zeros(3),
                pose_matrix=np.eye(4)
            )
            self.camera_poses.append(first_pose)

            # Accumulate poses from frame 1 onwards
            for idx, pose_data in enumerate(pose_result.poses_data, start=1):
                try:
                    rotation = pose_data.get("rotation_matrix")
                    translation = pose_data.get("translation_vector")

                    if rotation is None or translation is None:
                        logger.warning(f"Missing rotation or translation at index {idx}")
                        continue

                    # Convert to numpy if needed
                    if not isinstance(rotation, np.ndarray):
                        rotation = np.array(rotation)
                    if not isinstance(translation, np.ndarray):
                        translation = np.array(translation)

                    self.accumulate_pose(idx, rotation, translation)

                except (ValueError, RuntimeError) as e:
                    logger.warning(f"Skipped frame {idx}: {e}")
                    continue

            logger.info(
                f"Trajectory Build Finished: {len(self.camera_poses)} poses accumulated"
            )

            return TrajectoryResult(
                success=True,
                camera_poses=self.camera_poses,
                frame_count=len(self.camera_poses),
                output_directory=self.output_dir
            )

        except Exception as e:
            logger.error(f"Error building trajectory: {e}")
            return TrajectoryResult(
                success=False,
                camera_poses=self.camera_poses,
                frame_count=len(self.camera_poses),
                output_directory=self.output_dir,
                error=e
            )

    def save_trajectory_csv(
        self,
        output_path: Optional[str | Path] = None
    ) -> Path:
        """
        Save trajectory to CSV file.

        Args:
            output_path: Path where CSV will be saved. If None, uses default from output_dir.

        Returns:
            Path to the created CSV file.

        Raises:
            RuntimeError: If save fails.
        """
        if output_path is None:
            output_path = self.output_dir / "trajectory.csv"
        else:
            output_path = Path(output_path)

        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)

            with open(output_path, "w", newline="", encoding="utf-8") as csvfile:
                fieldnames = [
                    "frame", "x", "y", "z",
                    "r00", "r01", "r02",
                    "r10", "r11", "r12",
                    "r20", "r21", "r22"
                ]
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

                writer.writeheader()

                for pose in self.camera_poses:
                    rotation_flat = pose.rotation.flatten().tolist()
                    translation = pose.translation

                    writer.writerow({
                        "frame": pose.frame_index,
                        "x": translation[0],
                        "y": translation[1],
                        "z": translation[2],
                        "r00": rotation_flat[0],
                        "r01": rotation_flat[1],
                        "r02": rotation_flat[2],
                        "r10": rotation_flat[3],
                        "r11": rotation_flat[4],
                        "r12": rotation_flat[5],
                        "r20": rotation_flat[6],
                        "r21": rotation_flat[7],
                        "r22": rotation_flat[8]
                    })

            logger.info(f"Trajectory CSV saved: {output_path}")
            return output_path

        except Exception as e:
            logger.error(f"Error saving trajectory CSV: {e}")
            raise RuntimeError(f"Failed to save trajectory CSV to {output_path}: {e}")

    def save_trajectory_json(
        self,
        output_path: Optional[str | Path] = None
    ) -> Path:
        """
        Save trajectory to JSON file.

        Args:
            output_path: Path where JSON will be saved. If None, uses default from output_dir.

        Returns:
            Path to the created JSON file.

        Raises:
            RuntimeError: If save fails.
        """
        if output_path is None:
            output_path = self.output_dir / "trajectory.json"
        else:
            output_path = Path(output_path)

        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)

            trajectory_data = []

            for pose in self.camera_poses:
                pose_dict = {
                    "frame": pose.frame_index,
                    "position": pose.translation.tolist(),
                    "rotation": pose.rotation.tolist()
                }
                trajectory_data.append(pose_dict)

            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(trajectory_data, f, indent=2)

            logger.info(f"Trajectory JSON saved: {output_path}")
            return output_path

        except Exception as e:
            logger.error(f"Error saving trajectory JSON: {e}")
            raise RuntimeError(f"Failed to save trajectory JSON to {output_path}: {e}")

    def save_all(
        self,
        csv_path: Optional[str | Path] = None,
        json_path: Optional[str | Path] = None
    ) -> Dict[str, Path]:
        """
        Save trajectory in both CSV and JSON formats.

        Args:
            csv_path: Path for CSV output. If None, uses default.
            json_path: Path for JSON output. If None, uses default.

        Returns:
            Dictionary mapping format to output file path.

        Raises:
            RuntimeError: If any save operation fails.
        """
        saved_files = {}

        try:
            saved_files["csv"] = self.save_trajectory_csv(csv_path)
        except RuntimeError as e:
            logger.error(f"CSV save failed: {e}")
            raise

        try:
            saved_files["json"] = self.save_trajectory_json(json_path)
        except RuntimeError as e:
            logger.error(f"JSON save failed: {e}")
            raise

        return saved_files

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get trajectory statistics.

        Returns:
            Dictionary containing trajectory statistics.
        """
        if not self.camera_poses:
            return {
                "total_poses": 0,
                "start_position": None,
                "end_position": None,
                "total_distance": 0.0
            }

        # Calculate total distance traveled
        total_distance = 0.0
        for i in range(1, len(self.camera_poses)):
            prev_pos = self.camera_poses[i - 1].translation
            curr_pos = self.camera_poses[i].translation
            distance = np.linalg.norm(curr_pos - prev_pos)
            total_distance += distance

        return {
            "total_poses": len(self.camera_poses),
            "start_position": self.camera_poses[0].translation.tolist(),
            "end_position": self.camera_poses[-1].translation.tolist(),
            "total_distance": total_distance
        }
