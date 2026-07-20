# Camera Motion Analyzer

A Python desktop application for analyzing camera motion in videos.

## Project Overview

Camera Motion Analyzer is designed to extract and analyze camera movement from video files. The project is developed in stages, with each stage adding new capabilities.

### Stage 1 ✅
- Video file loading
- Video metadata extraction
- Frame extraction to PNG format

### Stage 2 ✅
- ORB feature point detection
- Feature visualization with keypoint markers
- Feature statistics export to CSV

### Future Stages
- Feature point tracking (Optical Flow)
- Camera pose estimation (Visual Odometry / SfM)
- Bundle adjustment and motion optimization
- AviUtl2 camera data export
- GUI interface

## Requirements

- Python 3.12+
- OpenCV (opencv-python)
- NumPy

## Installation

1. Clone the repository
```bash
git clone https://github.com/m-upix/Camera-Tracker-for-AviUtl2.git
cd Camera-Tracker-for-AviUtl2
```

2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies
```bash
pip install -r requirements.txt
```

## Usage

1. Place a video file in the `input/` directory
   - Supported formats: MP4, MOV, AVI, MKV

2. Run the application
```bash
python main.py
```

3. Output files:
   - **Extracted frames**: `output/frames/` (PNG format)
   - **Feature visualizations**: `output/features/` (PNG format with keypoint overlays)
   - **Feature statistics**: `output/features/features.csv` (frame name and keypoint count)

## Project Structure

```
CameraMotionAnalyzer/
├── main.py                 # Main application entry point
├── config.py               # Configuration settings
├── requirements.txt        # Project dependencies
├── README.md               # This file
│
├── input/                  # Input video files directory
├── output/
│   ├── frames/             # Extracted frame images (Stage 1)
│   ├── features/           # Feature-marked images (Stage 2)
│   └── logs/               # Application logs
│
└── modules/
    ├── __init__.py
    ├── video_loader.py     # Video loading and metadata extraction
    ├── frame_extractor.py  # Frame extraction and saving
    └── feature_detector.py # ORB feature detection and visualization
```

## Features

### Stage 1: Video Processing
- **Video Information Display**: Filename, resolution, FPS, frame count, duration, codec
- **Frame Extraction**: Exports all frames as zero-padded PNG files (000001.png, 000002.png, etc.)
- **Progress Display**: Real-time progress during frame extraction

### Stage 2: Feature Detection
- **ORB Feature Detection**: Configurable feature detection using OpenCV's ORB algorithm
  - Default: 5000 features per image
  - Customizable via `config.py`
- **Feature Visualization**: Draws detected keypoints on images with color and size encoding
- **CSV Export**: Statistics for each frame including:
  - Frame filename
  - Number of detected keypoints
  - Average features per image
- **Progress Display**: Real-time progress during feature detection

### Error Handling
Comprehensive error handling for:
- Missing input/output directories
- Video file not found
- Unsupported video formats
- Video opening failures
- Frame reading/writing errors
- Image processing failures

## Configuration

Edit `config.py` to customize:

```python
ORB_FEATURE_COUNT = 5000          # Number of features to detect
FEATURES_OUTPUT_DIR = ...         # Output directory for feature images
FEATURE_CSV = ...                 # CSV file path for statistics
```

## Code Quality

The codebase follows:
- PEP 8 style guidelines
- Type hints for all functions
- Comprehensive docstrings
- Modular, maintainable architecture
- Clear separation of concerns
- Proper exception handling

## Design Patterns

### Modularity for Future Expansion
The `FeatureDetector` class is designed to be extensible:
- Algorithm name (ORB) is encapsulated within the class
- Easy to add alternative algorithms (AKAZE, SIFT, SuperPoint) in future stages
- Clean interface for other modules to call

### Minimal Changes to Existing Code
- Stage 2 implementation adds new modules without modifying Stage 1 code
- Existing classes and functions are reused where possible
- Backward compatibility is maintained

## Development Notes

This project is designed for long-term development with:
- **Modularity**: Easy to add new feature modules
- **Maintainability**: Clear code organization and documentation
- **Extensibility**: Built-in patterns for future enhancement
- **Readability**: Consistent naming and code style

## License

This project is open source and available on GitHub.

## Author

m-upix
