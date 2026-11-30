# 🧠 EYEONCAM - Model Placement Guide

Place your AI models in this `models/` directory.

## Required Models

### 1. SCRFD (Face Detection)
- **File**: `scrfd.onnx` (or `scrfd_10g_bnkps.onnx`)
- **Download**: [InsightFace SCRFD](https://github.com/deepinsight/insightface/tree/master/detection/scrfd)
- **Purpose**: High-accuracy face detection with 5-point landmarks
- **Input**: `[1, 3, 640, 640]` BGR normalized image
- **Output**: Bounding boxes + confidence + landmarks

### 2. YOLOv8 (Object/Face Detection)
- **File**: `yolov8_face.pt` (or `yolov8n-face.pt`)
- **Download**: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- **Purpose**: Fast face/person detection
- **Note**: Can use standard YOLOv8 for person detection or a face-trained variant

### 3. ArcFace (Face Recognition/Embedding)
- **File**: `arcface.onnx` (or `w600k_r50.onnx`)
- **Download**: [InsightFace Models](https://github.com/deepinsight/insightface/tree/master/recognition/arcface)
- **Purpose**: Extract 512-dim face embedding for identity matching
- **Input**: Aligned face `[1, 3, 112, 112]` RGB normalized
- **Output**: `[1, 512]` embedding vector

## Auto-Detection

The system automatically searches for models by these filenames:

| Model | Searched Filenames |
|-------|--------------------|
| SCRFD | `scrfd.onnx`, `scrfd_10g_bnkps.onnx`, `scrfd_2.5g_bnkps.onnx`, `scrfd_500m_bnkps.onnx` |
| YOLOv8 | `yolov8_face.pt`, `yolov8n-face.pt`, `yolov8s-face.pt`, `yolov8n.pt`, `yolov8_face.onnx` |
| ArcFace | `arcface.onnx`, `w600k_r50.onnx`, `glintr100.onnx`, `arcface_r100.onnx`, `arcface_r50.onnx` |

If no models are found, the system falls back to **OpenCV Haar Cascade** (detection) and **LBPH histogram** (recognition).

## Recommended Setup (buffalo_l pack)

The easiest way is to use InsightFace's `buffalo_l` model pack:

```python
# This downloads all models automatically
import insightface
model = insightface.app.FaceAnalysis(name='buffalo_l')
model.prepare(ctx_id=0)
```

Then copy the `.onnx` files from the download cache into this `models/` folder.
