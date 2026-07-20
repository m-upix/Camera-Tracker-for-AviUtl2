"""
Feature tracking module for Camera Motion Analyzer.

Handles feature point matching between consecutive frames.
"""

import cv2
import csv
from pathlib import Path
from typing import List, Dict, Any, Tuple
import logging

logger = logging.getLogger(__name__)


class FeatureTracker:
    """
    Tracks feature points between consecutive frames using descriptor matching.
    
    Attributes:
        matcher: OpenCV BFMatcher instance.
        ratio_test (float): Lowe's ratio test threshold.
        output_dir (Path): Directory where match images will be saved.
        csv_path (Path): Path to the CSV file for storing match statistics.
        matches_data (List[Dict]): List of match statistics data.
    """
    
    def __init__(
        self,
        output_dir: str | Path,
        csv_path: str | Path,
        ratio_test: float = 0.75
    ) -> None:
        """
        Initialize FeatureTracker with BFMatcher.
        
        Args:
            output_dir: Directory where match images will be saved.
            csv_path: Path to the CSV file for match statistics.
            ratio_test: Lowe's ratio test threshold (default: 0.75).
        """
        self.output_dir = Path(output_dir)
        self.csv_path = Path(csv_path)
        self.ratio_test = ratio_test
        self.matches_data: List[Dict[str, Any]] = []
        
        # Initialize BFMatcher
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        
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
    
    def match_features(
        self,
        descriptors1: Any,
        descriptors2: Any
    ) -> List[List[Any]]:
        """
        Match ORB descriptors between two images using knnMatch.
        
        Args:
            descriptors1: Descriptors from the first image (numpy.ndarray).
            descriptors2: Descriptors from the second image (numpy.ndarray).
        
        Returns:
            List of matched pairs (DMatch objects).
        
        Raises:
            ValueError: If descriptors are None or invalid.
        """
        if descriptors1 is None or descriptors2 is None:
            raise ValueError("Descriptors cannot be None")
        
        if len(descriptors1) == 0 or len(descriptors2) == 0:
            return []
        
        try:
            # Use knnMatch with k=2
            matches = self.matcher.knnMatch(descriptors1, descriptors2, k=2)
            return matches
        except Exception as e:
            raise RuntimeError(f"Error during feature matching: {e}")
    
    def apply_ratio_test(
        self,
        matches: List[List[Any]]
    ) -> List[Any]:
        """
        Apply Lowe's ratio test to filter matches.
        
        Args:
            matches: List of knnMatch results (each element is a list of 2 DMatch objects).
        
        Returns:
            Filtered list of good matches.
        """
        good_matches = []
        
        for match_pair in matches:
            if len(match_pair) < 2:
                continue
            
            m, n = match_pair
            
            # Apply ratio test
            if m.distance < self.ratio_test * n.distance:
                good_matches.append(m)
        
        return good_matches
    
    def draw_matches(
        self,
        image1: Any,
        keypoints1: List[Any],
        image2: Any,
        keypoints2: List[Any],
        good_matches: List[Any]
    ) -> Any:
        """
        Draw matches between two images.
        
        Args:
            image1: First image (numpy.ndarray).
            keypoints1: Keypoints from the first image.
            image2: Second image (numpy.ndarray).
            keypoints2: Keypoints from the second image.
            good_matches: List of good DMatch objects.
        
        Returns:
            Image with drawn matches (numpy.ndarray).
        """
        match_image = cv2.drawMatches(
            image1,
            keypoints1,
            image2,
            keypoints2,
            good_matches,
            None,
            matchColor=(0, 255, 0),
            singlePointColor=(255, 0, 0),
            flags=cv2.DRAW_MATCHES_FLAGS_NOT_DRAW_SINGLE_POINTS
        )
        return match_image
    
    def save_match_image(
        self,
        image: Any,
        output_path: str | Path
    ) -> None:
        """
        Save the match visualization image to file.
        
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
                f"Error saving match image to {output_path}: {e}"
            )
    
    def process_frame_pair(
        self,
        image1_path: str | Path,
        image2_path: str | Path,
        keypoints1: List[Any],
        descriptors1: Any,
        keypoints2: List[Any],
        descriptors2: Any,
        filename1: str,
        filename2: str
    ) -> int:
        """
        Process a pair of consecutive frames: match features, draw, and save.
        
        Args:
            image1_path: Path to the first image.
            image2_path: Path to the second image.
            keypoints1: Keypoints from the first image.
            descriptors1: Descriptors from the first image.
            keypoints2: Keypoints from the second image.
            descriptors2: Descriptors from the second image.
            filename1: Filename of the first image.
            filename2: Filename of the second image.
        
        Returns:
            Number of good matches found.
        
        Raises:
            RuntimeError: If processing fails.
        """
        # Read images
        try:
            image1 = cv2.imread(str(image1_path))
            if image1 is None:
                raise RuntimeError(f"Failed to read image: {image1_path}")
            
            image2 = cv2.imread(str(image2_path))
            if image2 is None:
                raise RuntimeError(f"Failed to read image: {image2_path}")
        except Exception as e:
            raise RuntimeError(f"Error reading images: {e}")
        
        # Match features
        try:
            matches = self.match_features(descriptors1, descriptors2)
            good_matches = self.apply_ratio_test(matches)
            match_count = len(good_matches)
        except Exception as e:
            raise RuntimeError(f"Error during feature matching: {e}")
        
        # Draw matches
        try:
            match_image = self.draw_matches(
                image1, keypoints1, image2, keypoints2, good_matches
            )
        except Exception as e:
            raise RuntimeError(f"Error drawing matches: {e}")
        
        # Generate output filename
        filename_without_ext1 = Path(filename1).stem
        filename_without_ext2 = Path(filename2).stem
        output_filename = f"{filename_without_ext1}_{filename_without_ext2}.png"
        output_path = self.output_dir / output_filename
        
        # Save match image
        self.save_match_image(match_image, output_path)
        
        # Store statistics with good_matches for later use by PoseEstimator
        self.matches_data.append({
            "frame1": filename_without_ext1,
            "frame2": filename_without_ext2,
            "matches": match_count,
            "good_matches": good_matches
        })
        
        return match_count
    
    def save_statistics_csv(self) -> None:
        """
        Save match statistics to CSV file.
        
        Raises:
            RuntimeError: If CSV writing fails.
        """
        try:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(self.csv_path, "w", newline="", encoding="utf-8") as csvfile:
                fieldnames = ["frame1", "frame2", "matches"]
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                
                writer.writeheader()
                # Only write the CSV columns, not the good_matches
                for data in self.matches_data:
                    writer.writerow({
                        "frame1": data["frame1"],
                        "frame2": data["frame2"],
                        "matches": data["matches"]
                    })
        except Exception as e:
            raise RuntimeError(f"Error saving CSV to {self.csv_path}: {e}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Calculate and return match statistics.
        
        Returns:
            Dictionary containing:
                - total_pairs: Number of frame pairs processed.
                - total_matches: Total matches across all pairs.
                - average_matches: Average matches per pair.
                - min_matches: Minimum matches in any pair.
                - max_matches: Maximum matches in any pair.
        """
        if not self.matches_data:
            return {
                "total_pairs": 0,
                "total_matches": 0,
                "average_matches": 0,
                "min_matches": 0,
                "max_matches": 0
            }
        
        match_counts = [data["matches"] for data in self.matches_data]
        total_matches = sum(match_counts)
        
        return {
            "total_pairs": len(self.matches_data),
            "total_matches": total_matches,
            "average_matches": total_matches / len(match_counts),
            "min_matches": min(match_counts),
            "max_matches": max(match_counts)
        }
