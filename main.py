"""
Camera Motion Analyzer - Main Application

A desktop application for analyzing camera motion in videos.
Stage 1: Video loading, metadata extraction, and frame extraction.
Stage 2: ORB feature point detection and visualization.
Stage 3: Feature point matching and tracking.
Stage 4: Camera pose estimation (Visual Odometry).
"""

import logging
import sys
from pathlib import Path

import config
from modules import (
    VideoLoader, FrameExtractor, FeatureDetector,
    FeatureTracker, PoseEstimator
)


def setup_logging() -> None:
    """Set up logging configuration."""
    config.LOGS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(config.LOG_FILE),
            logging.StreamHandler()
        ]
    )


def display_video_info(metadata: dict) -> None:
    """
    Display video information in a formatted table.
    
    Args:
        metadata: Dictionary containing video metadata.
    """
    print("=" * 28)
    print("Video Information")
    print("=" * 28)
    print(f"Filename   : {metadata['filename']}")
    print(f"Resolution : {metadata['resolution'][0]} x {metadata['resolution'][1]}")
    print(f"FPS        : {metadata['fps']:.2f}")
    print(f"Frames     : {metadata['total_frames']}")
    print(f"Duration   : {metadata['duration']:.1f} sec")
    print(f"Codec      : {metadata['codec']}")
    print("=" * 28)


def progress_callback(current: int, total: int) -> None:
    """
    Display progress during frame extraction.
    
    Args:
        current: Current frame number.
        total: Total number of frames.
    """
    print(f"Extracting...\n{current} / {total}", end="\r")


def feature_progress_callback(current: int, total: int) -> None:
    """
    Display progress during feature detection.
    
    Args:
        current: Current image number.
        total: Total number of images.
    """
    print(f"{current} / {total}", end="\r")


def match_progress_callback(current: int, total: int) -> None:
    """
    Display progress during feature matching.
    
    Args:
        current: Current frame pair number.
        total: Total number of frame pairs.
    """
    print(f"{current} / {total}", end="\r")


def pose_progress_callback(current: int, total: int) -> None:
    """
    Display progress during pose estimation.
    
    Args:
        current: Current frame pair number.
        total: Total number of frame pairs.
    """
    print(f"{current} / {total}", end="\r")


def find_video_file() -> Path:
    """
    Find a video file in the input directory.
    
    Returns:
        Path to the first video file found.
        
    Raises:
        FileNotFoundError: If input directory doesn't exist or no video found.
    """
    if not config.INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Input directory not found: {config.INPUT_DIR}\n"
            f"Please create the 'input' directory and place a video file there."
        )
    
    video_files = []
    for ext in config.SUPPORTED_FORMATS:
        video_files.extend(config.INPUT_DIR.glob(f"*{ext}"))
        video_files.extend(config.INPUT_DIR.glob(f"*{ext.upper()}"))
    
    if not video_files:
        raise FileNotFoundError(
            f"No video files found in {config.INPUT_DIR}\n"
            f"Supported formats: {', '.join(config.SUPPORTED_FORMATS)}"
        )
    
    return video_files[0]


def find_frame_files() -> list[Path]:
    """
    Find all frame files in the frames directory.
    
    Returns:
        Sorted list of frame file paths.
        
    Raises:
        FileNotFoundError: If frames directory doesn't exist or no frames found.
    """
    if not config.FRAMES_OUTPUT_DIR.exists():
        raise FileNotFoundError(
            f"Frames directory not found: {config.FRAMES_OUTPUT_DIR}\n"
            f"Please run Stage 1 (frame extraction) first."
        )
    
    frame_files = sorted(config.FRAMES_OUTPUT_DIR.glob("*.png"))
    
    if not frame_files:
        raise FileNotFoundError(
            f"No frame files found in {config.FRAMES_OUTPUT_DIR}"
        )
    
    return frame_files


def get_keypoints_and_descriptors(
    detector: FeatureDetector,
    frame_files: list[Path]
) -> dict[str, tuple[list, any]]:
    """
    Extract keypoints and descriptors for all frames.
    
    Args:
        detector: FeatureDetector instance.
        frame_files: List of frame file paths.
    
    Returns:
        Dictionary mapping filename to (keypoints, descriptors).
    """
    features_dict = {}
    
    for frame_path in frame_files:
        try:
            import cv2
            image = cv2.imread(str(frame_path))
            if image is None:
                raise RuntimeError(f"Failed to read image: {frame_path}")
            
            keypoints, descriptors = detector.detect_features(image)
            features_dict[frame_path.name] = (keypoints, descriptors)
        except Exception as e:
            raise RuntimeError(f"Error extracting features from {frame_path}: {e}")
    
    return features_dict


def main() -> int:
    """
    Main application entry point.
    
    Returns:
        Exit code (0 for success, 1 for error).
    """
    setup_logging()
    logger = logging.getLogger(__name__)
    
    try:
        logger.info("Starting Camera Motion Analyzer")
        
        # Stage 1: Video loading and frame extraction
        # Find video file
        video_path = find_video_file()
        logger.info(f"Found video file: {video_path}")
        
        # Load video and display metadata
        with VideoLoader(video_path) as video_loader:
            metadata = video_loader.get_metadata()
            display_video_info(metadata)
            
            # Extract frames
            extractor = FrameExtractor(
                video_loader,
                config.FRAMES_OUTPUT_DIR,
                config.FRAME_FILENAME_FORMAT
            )
            
            frame_count = extractor.extract_all_frames(progress_callback)
            
            # Clear progress line and display completion message
            print(" " * 50, end="\r")
            print("Finished.")
            print(f"{frame_count} frames exported.")
            
            logger.info(f"Successfully extracted {frame_count} frames")
            logger.info(f"Frames saved to: {config.FRAMES_OUTPUT_DIR}")
        
        # Stage 2: Feature detection
        print("\nDetecting ORB Features...")
        logger.info("Starting ORB feature detection")
        
        # Find frame files
        frame_files = find_frame_files()
        total_frames = len(frame_files)
        
        # Initialize feature detector
        detector = FeatureDetector(
            config.FEATURES_OUTPUT_DIR,
            config.FEATURE_CSV,
            config.ORB_FEATURE_COUNT
        )
        
        # Process each frame
        for idx, frame_path in enumerate(frame_files, start=1):
            detector.process_image(frame_path, frame_path.name)
            feature_progress_callback(idx, total_frames)
        
        # Save statistics to CSV
        detector.save_statistics_csv()
        
        # Get and display statistics
        stats = detector.get_statistics()
        
        # Clear progress line and display completion message
        print(" " * 50, end="\r")
        print("Finished.")
        print(f"{stats['total_images']} images processed.")
        print(f"Average Features : {stats['average_features']:.0f}")
        
        logger.info(f"Successfully processed {stats['total_images']} images")
        logger.info(f"Average features per image: {stats['average_features']:.2f}")
        logger.info(f"Feature statistics saved to: {config.FEATURE_CSV}")
        
        # Stage 3: Feature matching
        print("\nMatching Features...")
        logger.info("Starting feature matching")
        
        # Extract keypoints and descriptors for all frames
        logger.info("Extracting keypoints and descriptors...")
        features_dict = get_keypoints_and_descriptors(detector, frame_files)
        
        # Initialize feature tracker
        tracker = FeatureTracker(
            config.MATCH_OUTPUT_DIR,
            config.MATCH_CSV,
            config.RATIO_TEST
        )
        
        # Process consecutive frame pairs
        total_pairs = len(frame_files) - 1
        
        for idx in range(total_pairs):
            frame1_path = frame_files[idx]
            frame2_path = frame_files[idx + 1]
            
            frame1_name = frame1_path.name
            frame2_name = frame2_path.name
            
            keypoints1, descriptors1 = features_dict[frame1_name]
            keypoints2, descriptors2 = features_dict[frame2_name]
            
            if descriptors1 is None or descriptors2 is None:
                raise RuntimeError(
                    f"Failed to extract descriptors from {frame1_name} or {frame2_name}"
                )
            
            tracker.process_frame_pair(
                frame1_path,
                frame2_path,
                keypoints1,
                descriptors1,
                keypoints2,
                descriptors2,
                frame1_name,
                frame2_name
            )
            
            match_progress_callback(idx + 1, total_pairs)
        
        # Save statistics to CSV
        tracker.save_statistics_csv()
        
        # Get and display statistics
        match_stats = tracker.get_statistics()
        
        # Clear progress line and display completion message
        print(" " * 50, end="\r")
        print("Finished.")
        print(f"{match_stats['total_pairs']} pairs processed.")
        print(f"Average Matches : {match_stats['average_matches']:.0f}")
        
        logger.info(f"Successfully processed {match_stats['total_pairs']} frame pairs")
        logger.info(f"Average matches per pair: {match_stats['average_matches']:.2f}")
        logger.info(f"Match statistics saved to: {config.MATCH_CSV}")
        
        # Stage 4: Pose estimation
        print("\nEstimating Camera Poses...")
        logger.info("Starting camera pose estimation")
        
        # Initialize pose estimator
        estimator = PoseEstimator(
            config.POSE_OUTPUT_DIR,
            config.POSE_RANSAC_THRESHOLD,
            config.POSE_RANSAC_PROB,
            config.MIN_MATCH_COUNT
        )
        
        # Process consecutive frame pairs
        for idx in range(total_pairs):
            frame1_path = frame_files[idx]
            frame2_path = frame_files[idx + 1]
            
            frame1_name = frame1_path.name
            frame2_name = frame2_path.name
            
            keypoints1, _ = features_dict[frame1_name]
            keypoints2, _ = features_dict[frame2_name]
            
            # Get good matches from tracker
            good_matches = tracker.matches_data[idx]["good_matches"]
            
            try:
                result = estimator.process_frame_pair(
                    keypoints1,
                    keypoints2,
                    good_matches,
                    frame1_name,
                    frame2_name,
                    save_format="json"
                )
                
                # Display debug information
                logger.debug(
                    f"Pair {frame1_name}-{frame2_name}: "
                    f"Inliers={result['inlier_count']}, "
                    f"Matches={result['match_count']}"
                )
            
            except ValueError as e:
                logger.warning(f"Skipping pair {frame1_name}-{frame2_name}: {e}")
            except RuntimeError as e:
                logger.error(f"Error processing pair {frame1_name}-{frame2_name}: {e}")
            
            pose_progress_callback(idx + 1, total_pairs)
        
        # Get and display statistics
        pose_stats = estimator.get_statistics()
        
        # Clear progress line and display completion message
        print(" " * 50, end="\r")
        print("Finished.")
        print(f"{pose_stats['total_pairs']} pairs processed.")
        print(f"Average Inliers : {pose_stats['average_inliers']:.0f}")
        
        logger.info(f"Successfully processed {pose_stats['total_pairs']} frame pairs")
        logger.info(f"Average inliers per pair: {pose_stats['average_inliers']:.2f}")
        logger.info(f"Pose data saved to: {config.POSE_OUTPUT_DIR}")
        
        return 0
    
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        logger.error(f"File not found: {e}")
        return 1
    
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        logger.error(f"Invalid value: {e}")
        return 1
    
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        logger.error(f"Runtime error: {e}")
        return 1
    
    except Exception as e:
        print(f"Unexpected error: {e}", file=sys.stderr)
        logger.exception("Unexpected exception occurred")
        return 1


if __name__ == "__main__":
    sys.exit(main())
