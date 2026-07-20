"""
Configuration settings for Camera Motion Analyzer.
"""

import os
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).parent

# Input and output directories
INPUT_DIR = PROJECT_ROOT / "input"
OUTPUT_DIR = PROJECT_ROOT / "output"
FRAMES_OUTPUT_DIR = OUTPUT_DIR / "frames"
LOGS_OUTPUT_DIR = OUTPUT_DIR / "logs"
FEATURES_OUTPUT_DIR = OUTPUT_DIR / "features"
TRACKS_OUTPUT_DIR = OUTPUT_DIR / "tracks"
POSES_OUTPUT_DIR = OUTPUT_DIR / "poses"

# Supported video formats
SUPPORTED_FORMATS = {".mp4", ".mov", ".avi", ".mkv"}

# Frame export settings
FRAME_FORMAT = "png"
FRAME_FILENAME_FORMAT = "{:06d}.png"  # Zero-padded to 6 digits

# Feature detection settings
ORB_FEATURE_COUNT = 5000
FEATURE_CSV = FEATURES_OUTPUT_DIR / "features.csv"

# Feature matching settings
MATCH_OUTPUT_DIR = TRACKS_OUTPUT_DIR
MATCH_CSV = TRACKS_OUTPUT_DIR / "matches.csv"
RATIO_TEST = 0.75

# Pose estimation settings
POSE_OUTPUT_DIR = POSES_OUTPUT_DIR
POSE_RANSAC_THRESHOLD = 1.0
POSE_RANSAC_PROB = 0.999
MIN_MATCH_COUNT = 50

# Logging settings
LOG_FILE = LOGS_OUTPUT_DIR / "analysis.log"
