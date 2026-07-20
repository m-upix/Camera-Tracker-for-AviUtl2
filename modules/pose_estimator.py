"""
Pose estimation module for Camera Motion Analyzer.

Handles camera pose estimation using Essential Matrix and RecoverPose.
"""

import cv2
import json
import csv
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class PoseEstimator:
    """
    Estimates camera pose between consecutive frames using Essential Matrix.
    
    Attributes:
        output_dir (Path): Directory where pose data will be saved.
        ransac_threshold (float): RANSAC threshold for Essential Matrix estimation.
        ransac_prob (float): RANSAC confidence probability.
        min_match_count (int): Minimum number of matches required.
        poses_data (List[Dict]): List of pose estimation results.
    """
    
    def __init__(
        self,
        output_dir: str | Path,
        ransac_threshold: float = 1.0,
        ransac_prob: float = 0.999,
        min_match_count: int = 50
    ) -> None:
        """
        Initialize PoseEstimator.
        
        Args:
            output_dir: Directory where pose data will be saved.
            ransac_threshold: RANSAC threshold for Essential Matrix (default: 1.0).
            ransac_prob: RANSAC confidence probability (default: 0.999).
            min_match_count: Minimum number of matches required (default: 50).
        """
        self.output_dir = Path(output_dir)
        self.ransac_threshold = ransac_threshold
        self.ransac_prob = ransac_prob
        self.min_match_count = min_match_count
        self.poses_data: List[Dict[str, Any]] = []
        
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
    
    def validate_matches(self, good_matches: List[Any], min_count: int) -> None:
        """
        Validate that there are enough good matches.
        
        Args:
            good_matches: List of good DMatch objects.
            min_count: Minimum number of matches required.
        
        Raises:
            ValueError: If not enough matches are available.
        """
        if len(good_matches) < min_count:
            raise ValueError(
                f"Not enough matches ({len(good_matches)} < {min_count}). "
                f"Unable to estimate pose."
            )
    
    def extract_points_from_matches(
        self,
        keypoints1: List[Any],
        keypoints2: List[Any],
        good_matches: List[Any]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract point correspondences from matches.
        
        Args:
            keypoints1: Keypoints from the first image.
            keypoints2: Keypoints from the second image.
            good_matches: List of good DMatch objects.
        
        Returns:
            Tuple of (points1, points2) as numpy arrays.
        """
        points1 = np.float32([keypoints1[m.queryIdx].pt for m in good_matches])
        points2 = np.float32([keypoints2[m.trainIdx].pt for m in good_matches])
        
        return points1, points2
    
    def estimate_essential_matrix(
        self,
        points1: np.ndarray,
        points2: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Estimate the Essential Matrix using RANSAC.
        
        Args:
            points1: Points from the first image.
            points2: Points from the second image.
        
        Returns:
            Tuple of (Essential Matrix, inliers mask).
        
        Raises:
            RuntimeError: If Essential Matrix estimation fails.
        """
        try:
            E, mask = cv2.findEssentialMat(
                points1,
                points2,
                focal=1.0,
                pp=(0.0, 0.0),
                method=cv2.RANSAC,
                prob=self.ransac_prob,
                threshold=self.ransac_threshold
            )
            
            if E is None:
                raise RuntimeError("Failed to estimate Essential Matrix")
            
            return E, mask
        except Exception as e:
            raise RuntimeError(f"Error estimating Essential Matrix: {e}")
    
    def recover_pose(
        self,
        E: np.ndarray,
        points1: np.ndarray,
        points2: np.ndarray,
        mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """
        Recover camera pose (Rotation and Translation) from Essential Matrix.
        
        Args:
            E: Essential Matrix.
            points1: Points from the first image.
            points2: Points from the second image.
            mask: Inliers mask from Essential Matrix estimation.
        
        Returns:
            Tuple of (Rotation Matrix, Translation Vector, inlier count).
        
        Raises:
            RuntimeError: If pose recovery fails.
        """
        try:
            # Use inlier points for pose recovery
            points1_inliers = points1[mask.ravel() == 1]
            points2_inliers = points2[mask.ravel() == 1]
            
            # Recover pose
            retval, R, t, mask_pose = cv2.recoverPose(
                E,
                points1_inliers,
                points2_inliers,
                focal=1.0,
                pp=(0.0, 0.0),
                mask=None
            )
            
            if R is None or t is None:
                raise RuntimeError("Failed to recover pose")
            
            inlier_count = int(np.sum(mask.ravel() == 1))
            
            return R, t, inlier_count
        except Exception as e:
            raise RuntimeError(f"Error recovering pose: {e}")
    
    def save_pose_json(
        self,
        output_path: str | Path,
        frame1: str,
        frame2: str,
        R: np.ndarray,
        t: np.ndarray,
        inlier_count: int,
        match_count: int
    ) -> None:
        """
        Save pose estimation result to JSON file.
        
        Args:
            output_path: Path where the JSON file will be saved.
            frame1: Filename of the first frame.
            frame2: Filename of the second frame.
            R: Rotation Matrix.
            t: Translation Vector.
            inlier_count: Number of inliers.
            match_count: Number of good matches.
        
        Raises:
            RuntimeError: If JSON saving fails.
        """
        output_path = Path(output_path)
        
        try:
            pose_data = {
                "frame1": frame1,
                "frame2": frame2,
                "rotation_matrix": R.tolist(),
                "translation_vector": t.flatten().tolist(),
                "inlier_count": int(inlier_count),
                "match_count": int(match_count)
            }
            
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(pose_data, f, indent=2)
        except Exception as e:
            raise RuntimeError(f"Error saving JSON to {output_path}: {e}")
    
    def save_pose_csv(
        self,
        output_path: str | Path,
        frame1: str,
        frame2: str,
        R: np.ndarray,
        t: np.ndarray,
        inlier_count: int,
        match_count: int
    ) -> None:
        """
        Save pose estimation result to CSV file.
        
        Args:
            output_path: Path where the CSV file will be saved.
            frame1: Filename of the first frame.
            frame2: Filename of the second frame.
            R: Rotation Matrix.
            t: Translation Vector.
            inlier_count: Number of inliers.
            match_count: Number of good matches.
        
        Raises:
            RuntimeError: If CSV saving fails.
        """
        output_path = Path(output_path)
        
        try:
            # Flatten rotation matrix and translation vector
            R_flat = R.flatten().tolist()
            t_flat = t.flatten().tolist()
            
            with open(output_path, "w", newline="", encoding="utf-8") as csvfile:
                fieldnames = [
                    "frame1", "frame2", "inlier_count", "match_count",
                    "R00", "R01", "R02", "R10", "R11", "R12", "R20", "R21", "R22",
                    "tx", "ty", "tz"
                ]
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                
                writer.writeheader()
                writer.writerow({
                    "frame1": frame1,
                    "frame2": frame2,
                    "inlier_count": inlier_count,
                    "match_count": match_count,
                    "R00": R_flat[0], "R01": R_flat[1], "R02": R_flat[2],
                    "R10": R_flat[3], "R11": R_flat[4], "R12": R_flat[5],
                    "R20": R_flat[6], "R21": R_flat[7], "R22": R_flat[8],
                    "tx": t_flat[0], "ty": t_flat[1], "tz": t_flat[2]
                })
        except Exception as e:
            raise RuntimeError(f"Error saving CSV to {output_path}: {e}")
    
    def process_frame_pair(
        self,
        keypoints1: List[Any],
        keypoints2: List[Any],
        good_matches: List[Any],
        filename1: str,
        filename2: str,
        save_format: str = "json"
    ) -> Dict[str, Any]:
        """
        Process a frame pair to estimate relative pose.
        
        Args:
            keypoints1: Keypoints from the first image.
            keypoints2: Keypoints from the second image.
            good_matches: List of good DMatch objects.
            filename1: Filename of the first image.
            filename2: Filename of the second image.
            save_format: Format to save results ("json" or "csv").
        
        Returns:
            Dictionary containing pose estimation results.
        
        Raises:
            RuntimeError: If pose estimation fails.
            ValueError: If not enough matches are available.
        """
        try:
            # Validate matches
            self.validate_matches(good_matches, self.min_match_count)
            
            # Extract point correspondences
            points1, points2 = self.extract_points_from_matches(
                keypoints1, keypoints2, good_matches
            )
            
            # Estimate Essential Matrix
            E, mask = self.estimate_essential_matrix(points1, points2)
            
            # Recover pose
            R, t, inlier_count = self.recover_pose(E, points1, points2, mask)
            
            # Generate output filename
            filename_without_ext1 = Path(filename1).stem
            filename_without_ext2 = Path(filename2).stem
            file_suffix = f"{filename_without_ext1}_{filename_without_ext2}"
            
            if save_format == "json":
                output_filename = f"{file_suffix}.json"
            else:
                output_filename = f"{file_suffix}.csv"
            
            output_path = self.output_dir / output_filename
            
            # Save pose data
            if save_format == "json":
                self.save_pose_json(
                    output_path, filename1, filename2, R, t,
                    inlier_count, len(good_matches)
                )
            else:
                self.save_pose_csv(
                    output_path, filename1, filename2, R, t,
                    inlier_count, len(good_matches)
                )
            
            # Store results
            result = {
                "frame1": filename_without_ext1,
                "frame2": filename_without_ext2,
                "R": R,
                "t": t,
                "inlier_count": inlier_count,
                "match_count": len(good_matches)
            }
            
            self.poses_data.append({
                "frame1": filename_without_ext1,
                "frame2": filename_without_ext2,
                "inlier_count": inlier_count,
                "match_count": len(good_matches)
            })
            
            return result
        
        except (ValueError, RuntimeError) as e:
            raise
        except Exception as e:
            raise RuntimeError(f"Error processing frame pair: {e}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Calculate and return pose estimation statistics.
        
        Returns:
            Dictionary containing:
                - total_pairs: Number of processed frame pairs.
                - average_inliers: Average number of inliers.
                - average_matches: Average number of good matches.
                - min_inliers: Minimum inliers in any pair.
                - max_inliers: Maximum inliers in any pair.
        """
        if not self.poses_data:
            return {
                "total_pairs": 0,
                "average_inliers": 0,
                "average_matches": 0,
                "min_inliers": 0,
                "max_inliers": 0
            }
        
        inlier_counts = [data["inlier_count"] for data in self.poses_data]
        match_counts = [data["match_count"] for data in self.poses_data]
        
        return {
            "total_pairs": len(self.poses_data),
            "average_inliers": sum(inlier_counts) / len(inlier_counts),
            "average_matches": sum(match_counts) / len(match_counts),
            "min_inliers": min(inlier_counts),
            "max_inliers": max(inlier_counts)
        }
