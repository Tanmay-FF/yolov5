# GK POPS — YOLOv5 Person & Cart Detection

Object detection model trained to classify **3 classes**: `person`, `empty_cart`, `non_empty_cart` using YOLOv5m.

---

## Project Structure

```
yolov5/                                           # Root working directory
├── data/
│   └── dataset.yaml                              # Dataset config (3-class)
├── yolov5m_person_cart_3class/
│   ├── weights/
│   │   └── best-int8.tflite                      # Exported INT8 TFLite model
│   ├── opt.yaml                                  # Training options used
│   └── hyp.yaml                                  # Hyperparameters used
├── train.py
├── detect.py
├── export.py
└── environment.yml                               # Conda environment file
```

---

## Dataset

- **Classes (3):** `person`, `empty_cart`, `non_empty_cart`
- **Dataset config:** `data/dataset.yaml`
- **Data location (server Z11):** `/data/gk_projects/yolo_data_dillion_annotated`
  - `images/train/` — training images
  - `images/val/`   — validation images
  - Labels follow YOLO format (`.txt` files alongside images)

---

## Environment Setup

The environment requires Python 3.11 and TensorFlow 2.13 + PyTorch 2.6. Use the provided `environment.yml` to recreate it exactly.

```bash
# Create the conda environment from the exported file
conda env create -f environment.yml

# Activate it
conda activate yolov5
```

> The environment name is `yolov5` as defined in `environment.yml`.

---

## Training

Training was run on server Z11 using the YOLOv5m backbone pretrained on COCO.

**Key training parameters (from `opt.yaml`):**

| Parameter    | Value                        |
|--------------|------------------------------|
| Model        | YOLOv5m                      |
| Epochs       | 50                           |
| Batch size   | 64                           |
| Image size   | 640                          |
| Optimizer    | SGD                          |
| Device       | GPU 0                        |
| Cosine LR    | Enabled                      |
| Early stop patience | 20                    |

To retrain from scratch:

```bash
python train.py \
  --weights yolov5m.pt \
  --data data/dataset.yaml \
  --epochs 50 \
  --batch-size 64 \
  --imgsz 640 \
  --device 0 \
  --name yolov5m_person_cart_3class \
  --cos-lr
```

Training outputs (weights, logs, plots) are saved to:
`/data/gk_projects/runs/detect/yolov5m_person_cart_3class/`

---

## Model Export (INT8 TFLite)

The best checkpoint was exported to INT8 TFLite format for edge deployment.

```bash
python export.py \
  --weights yolov5m_person_cart_3class/weights/best.pt \
  --include tflite \
  --int8 \
  --data data/dataset.yaml
```

**Exported model:** `yolov5m_person_cart_3class/weights/best-int8.tflite`

---

## Inference

Run detection on a sample image using `detect.py`:

```bash
python detect.py \
  --weights yolov5m_person_cart_3class/weights/best-int8.tflite \
  --source path/to/sample_image.jpg \
  --imgsz 640 \
  --conf-thres 0.5 \
  --iou-thres 0.2
```

Results (annotated images) are saved to `runs/detect/exp/` by default.

**Class labels:**

| ID | Class          |
|----|----------------|
| 0  | person         |
| 1  | empty_cart     |
| 2  | non_empty_cart |

---

## Notes

- Pretrained weights used: `yolov5m.pt` (COCO), located at `/home/tytr/gk_projects/yolov5_pretrained_models/yolov5m.pt` on Z11.
- The INT8 export reduces model size and improves inference speed at a small accuracy trade-off, suitable for edge/embedded deployment.
