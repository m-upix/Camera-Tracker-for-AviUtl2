"""
Feature detection module for Camera Motion Analyzer.

Handles ORB feature point detection and visualization.
"""

import cv2
import csv
from pathlib import Path
from typing import Optional, Callable, List, Dict, Any
import logging

logger = logging.getLogger(__name__)


class FeatureDetector:
    """
    Detects and visualizes feature points in images using ORB.
    
    Attributes:
        orb: OpenCV ORB feature detector.
        feature_count (int): Maximum number of features to detect.
        output_dir (Path): Directory where feature images will be saved.
        csv_path (Path): Path to the CSV file for storing feature statistics.
        features_data (List[Dict]): List of detected features data.
    """
    
    def __init__(
        self,
        output_dir: str | Path,
        csv_path: str | Path,
        feature_count: int = 5000
    ) -> None:
        """
        Initialize FeatureDetector with ORB parameters.
        
        Args:
            output_dir: Directory where feature images will be saved.
            csv_path: Path to the CSV file for feature statistics.
            feature_count: Maximum number of features to detect (default: 5000).
        """
        self.output_dir = Path(output_dir)
        self.csv_path = Path(csv_path)
        self.feature_count = feature_count
        self.features_data: List[Dict[str, Any]] = []
        
        # Initialize ORB detector
        self.orb = cv2.ORB_create(nfeatures=feature_count)
        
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
    
    def detect_features(self, image: Any) -> tuple[List[Any], Any]:
        """
        Detect ORB features in an image.
        
        Args:
            image: Input image (numpy.ndarray).
        
        Returns:
            Tuple of (keypoints, descriptors):
                - keypoints: List of detected cv2.KeyPoint objects.
                - descriptors: Feature descriptors (numpy.ndarray).
        """
        keypoints, descriptors = self.orb.detectAndCompute(image, None)
        return keypoints, descriptors
    
    def draw_features(
        self,
        image: Any,
        keypoints: List[Any]
    ) -> Any:
        """
        Draw feature keypoints on the image.
        
        Args:
            image: Input image (numpy.ndarray).
            keypoints: List of detected cv2.KeyPoint objects.
        
        Returns:
            Image with drawn keypoints (numpy.ndarray).
        """
        image_with_features = cv2.drawKeypoints(
            image,
            keypoints,
            None,
            color=(0, 255, 0),
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
        )
        return image_with_features
    
    def save_feature_image(
        self,
        image: Any,
        output_path: str | Path
    ) -> None:
        """
        Save the feature-marked image to file.
        
        Args:
            image: Image to save (numpy.ndarray).
            output_path: Path where the image will be saved.
        
        Raises:
            RuntimeError: If image saving fails.
        """
        output_path = Path(output_path)
        
        try:
            success = cv2.imwrite(str(output_path), image)
            if not success:
                raise RuntimeError(f"Failed to save image to {output_path}")
        except Exception as e:
            raise RuntimeError(
                f"Error saving feature image to {output_path}: {e}"
            )
    
    def process_image(
        self,
        image_path: str | Path,
        filename: str
    ) -> int:
        """
        Process a single image: detect features, draw them, and save.
        
        Args:
            image_path: Path to the input image.
            filename: Original filename (for reference).
        
        Returns:
            Number of features detected.
        
        Raises:
            RuntimeError: If image reading or processing fails.
        """
        image_path = Path(image_path)
        
        # Read image
        try:
            image = cv2.imread(str(image_path))
            if image is None:
                raise RuntimeError(f"Failed to read image: {image_path}")
        except Exception as e:
            raise RuntimeError(f"Error reading image {image_path}: {e}")
        
        # Detect features
        try:
            keypoints, _ = self.detect_features(image)
            feature_count = len(keypoints)
        except Exception as e:
            raise RuntimeError(f"Error detecting features in {image_path}: {e}")
        
        # Draw features
        try:
            image_with_features = self.draw_features(image, keypoints)
        except Exception as e:
            raise RuntimeError(f"Error drawing features in {image_path}: {e}")
        
        # Save feature image
        output_path = self.output_dir / filename
        self.save_feature_image(image_with_features, output_path)
        
        # Store statistics
        self.features_data.append({
            "frame": filename,
            "keypoints": feature_count
        })
        
        return feature_count
    
    def save_statistics_csv(self) -> None:
        """
        Save feature statistics to CSV file.
        
        Raises:
            RuntimeError: If CSV writing fails.
        """
        try:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(self.csv_path, "w", newline="", encoding="utf-8") as csvfile:
                fieldnames = ["frame", "keypoints"]
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                
                writer.writeheader()
                writer.writerows(self.features_data)
        except Exception as e:
            raise RuntimeError(f"Error saving CSV to {self.csv_path}: {e}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Calculate and return feature statistics.
        
        Returns:
            Dictionary containing:
                - total_images: Number of processed images.
                - total_features: Total features across all images.
                - average_features: Average features per image.
                - min_features: Minimum features in any image.
                - max_features: Maximum features in any image.
        """
        if not self.features_data:
            return {
                "total_images": 0,
                "total_features": 0,
                "average_features": 0,
                "min_features": 0,
                "max_features": 0
            }
        
        keypoint_counts = [data["keypoints"] for data in self.features_data]
        total_features = sum(keypoint_counts)
        
        return {
            "total_images": len(self.features_data),
            "total_features": total_features,
            "average_features": total_features / len(keypoint_counts),
            "min_features": min(keypoint_counts),
            "max_features": max(keypoint_counts)
        }
