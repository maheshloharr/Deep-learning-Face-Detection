# Face Detection and Object Detection with OpenCV

This project contains a Jupyter notebook-based computer vision experiment that combines:

- Morphological image processing
- Bitwise operations and image histograms
- YuNet face detection
- YOLOv8 object detection
- Webcam benchmarks
- A combined face and object detection pipeline

The main implementation is in `CV_PR3.ipynb`.

## Project Links

- **Project HTML:** [View Income_DL_Project.html](https://maheshloharr.github.io/Adult-Income-Classification/Income_DL_Project.html)
  
- **Project Explanation Video:** [Watch the project explanation video](https://drive.google.com/file/d/1b5dJF6ZtvRdNbtluMGCdzj_WjUVKyM7j/view?usp=drive_link)

## Project structure

```text
Face Detection/
├── CV_PR3.ipynb
├── README.md
├── requirements.txt
├── Dataset/
│   ├── a_crisp_high_resolution_close_up_color_photogra.png
│   ├── cat_grayscale_hd.png
│   ├── face_group_friends.png
│   ├── face_single_man_glasses.png
│   ├── group_photo_500x500.png
│   ├── living_room.jpg
│   ├── mountain_lake_500x500.png
│   ├── sunglasses_group_500x500.png
│   └── ...
├── Model/
│   ├── face_detection_yunet_2023mar.onnx
│   └── yolov8n.pt
├── plots/
│   ├── morphology_ops.png
│   ├── face_detection_comparison.png
│   ├── yolo_detections.png
│   ├── fps_comparison.png
│   └── ...
└── venv/
```

## Requirements

- Python 3
- OpenCV
- NumPy
- Matplotlib
- Pandas
- Ultralytics

A virtual environment is included in `venv/` for Windows.

## Setup

From the project directory:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Open and run the notebook:

```powershell
jupyter notebook CV_PR3.ipynb
```

## Notebook tasks

### 1. Morphological operations

The project applies erosion, dilation, opening, and closing to binary images. It compares rectangular, elliptical, and cross kernels at multiple sizes and evaluates opening followed by closing for synthetic salt-and-pepper noise.

### 2. Bitwise operations and histograms

It demonstrates:

- AND
- OR
- XOR
- NOT
- Circular region-of-interest masking
- Grayscale and colour histograms
- Brightness and contrast adjustment

### 3. YuNet face detection

The notebook uses `face_detection_yunet_2023mar.onnx` to detect faces and five facial landmarks. It tests score thresholds of `0.5`, `0.7`, and `0.9`, and applies Gaussian blur to detected faces as a privacy demonstration.

### 4. YOLOv8 object detection

The notebook uses the pre-trained `yolov8n.pt` model to detect 80 COCO object classes. It compares confidence thresholds, IoU/NMS thresholds, and generates per-class detection summaries.

### 5. Combined pipeline

The final pipeline applies YOLOv8 and YuNet to the same frame. It also benchmarks morphological preprocessing and compares face-only, YOLO-only, and combined real-time performance.

## Generated outputs

All generated plots are stored in `plots/`.

### Morphology

| Output | Preview |
|---|---|
| Morphological operations | ![Morphological operations](plots/morphology_ops.png) |
| Morphology kernel grid | ![Morphology kernel grid](plots/morphology_grid.png) |
| Morphology close comparison | ![Morphology close comparison](plots/morphology_close.png) |
| Opening and closing comparison | ![Opening and closing comparison](plots/morphology_open_close.png) |
| Morphological pre-cleaning | ![Morphological pre-cleaning](plots/morphology_precleaning.png) |

### Bitwise operations and histograms

| Output | Preview |
|---|---|
| Bitwise operations | ![Bitwise operations](plots/bitwise_grid.png) |
| Masked overlay | ![Masked overlay](plots/maske_overlay.png) |
| Grayscale histogram | ![Grayscale histogram](plots/color_histogram.png) |
| Grayscale versus colour histogram | ![Histogram comparison](plots/colour_vs_gray_histogram.png) |
| Brightness and contrast histograms | ![Brightness and contrast histograms](plots/histogram_comparison.png) |

### Face detection

| Output | Preview |
|---|---|
| Static face detection comparison | ![Static face detection](plots/face_detection_comparison.png) |
| Face score threshold comparison | ![Face threshold comparison](plots/threshold_comparison.png) |
| Face privacy blur | ![Face privacy blur](plots/face_blur.png) |
| Webcam face detection frame | ![Webcam face detection](plots/face_webcam.png) |

### YOLO object detection

| Output | Preview |
|---|---|
| YOLO static detections | ![YOLO detections](plots/yolo_detections.png) |
| YOLO confidence and IoU tuning | ![YOLO threshold tuning](plots/threshold_tuning.png) |
| NMS duplicate comparison | ![NMS duplicate comparison](plots/nms_duplicates.png) |
| Per-class detection summary | ![Per-class detections](plots/class_summary.png) |
| Webcam YOLO frame | ![Webcam YOLO detection](plots/yolo_webcam.png) |

### Combined pipeline

| Output | Preview |
|---|---|
| Combined webcam frame | ![Combined webcam detection](plots/combined_webcam.png) |
| FPS comparison | ![FPS comparison](plots/fps_comparison.png) |

## Results and observations

The notebook's recorded observations include:

- A `3x3` rectangular kernel preserved image details better than larger `9x9` kernels.
- Opening removes bright/salt noise, while closing removes dark/pepper noise.
- Open-close and median-blur preprocessing both improved noisy synthetic face and object detection results.
- A lower YuNet score threshold detects more faces but can increase false detections.
- A higher YuNet score threshold is more selective but may miss difficult faces.
- Increasing YOLO confidence reduces the number of detections, retaining more reliable boxes.
- Low IoU values are more aggressive at removing duplicate boxes; high IoU values retain more overlapping boxes.

Example benchmark observations recorded in the notebook:

- YuNet: approximately `60.0` FPS in the benchmark setup
- YOLOv8n: approximately `31.4` FPS in the benchmark setup
- Combined pipeline: approximately `21.7` FPS in the benchmark setup
- Approximate live webcam results: YuNet `15.1` FPS, YOLOv8n `23.7` FPS, combined pipeline `15.7` FPS

Benchmark results vary with the hardware, camera, frame size, and software versions.

## Notes

- Webcam sections require an available camera.
- Run the notebook from the project root so that relative paths such as `Dataset/` and `plots/` work correctly.
- The notebook creates output images inside `plots/`.
- The synthetic noise used in the preprocessing experiments may not represent real camera noise.

## 🔗 Project Links

### GitHub Repository

https://github.com/maheshloharr/Risk-Alert-Classifier

### 🚀 Live Streamlit App

https://risk-alert-classifier-8ep2phwfc6ypiynlgaqjss.streamlit.app/

## 👨‍💻 Author

**Mahesh Lohar**

Data Science | Machine Learning | Python | SQL | Data Analytics

GitHub: https://github.com/maheshloharr

## 📚 Purpose

This project is created for learning, portfolio development, and demonstrating practical skills in Machine Learning, data preprocessing, classification, and application deployment.

## ⭐ Feedback

If you find this project useful, feel free to explore the repository, try the live application, and share your feedback.

**From data preparation to deployment, the goal is to build practical Machine Learning solutions. 🚀**

