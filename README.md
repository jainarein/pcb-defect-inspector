# PCB Defect Inspector

PCB defect detection with YOLOv8n and YOLO11n, deployed as TensorRT FP16 engines on an NVIDIA Jetson Nano 4 GB, plus a training-free nearest-neighbour anomaly branch. All edge numbers were measured on the Jetson.

## On-device results

YOLOv8n TensorRT FP16 engine running on the Jetson Nano:

| Missing hole | Open circuit | Spurious copper |
|---|---|---|
| ![](docs/images/jetson_missing_hole.jpg) | ![](docs/images/jetson_open_circuit.jpg) | ![](docs/images/jetson_spurious_copper.jpg) |

## Pipeline

![Pipeline](docs/images/pipeline.png)

- **Detection (GPU):** resize to 640×640 → YOLO TensorRT FP16 → confidence ≥ 0.4 → NMS (IoU 0.45).
- **Anomaly (CPU):** resize to 224×224 → 224-d descriptor (96 colour histogram + 64 Canny edge density + 64 Laplacian variance) → z-score → mean distance to 5 nearest neighbours in a bank of 1,511 defect-free images.
- **Verdict:** FAIL if any defect is detected or the anomaly score exceeds its threshold.

## Results

Dataset: PKU PCB defects, 6 classes, 693 images (554 train / 139 val, 602 val defects).

| | YOLOv8n | YOLO11n |
|---|---|---|
| Parameters | 3.13 M | 2.60 M |
| mAP@0.5, laptop FP32 | 91.4% | 92.3% |
| mAP@0.5:0.95, laptop FP32 | 48.2% | 49.1% |
| mAP@0.5, Jetson FP16 | 88.0% | 86.9% |
| mAP@0.5:0.95, Jetson FP16 | 41.3% | 40.3% |
| Latency, Jetson FP16 | 64.1 ms | 68.2 ms |

YOLO11n is more accurate in FP32, but after FP16 conversion YOLOv8n is both more accurate and faster on the Jetson.

End-to-end on the Jetson: **136.9 ms per board** (pre-process 31.6, H2D 3.3, inference 70.1, D2H 0.4, NMS 3.8, anomaly features 24.9, kNN 2.8). Detector-only board-level recall on PKU: 0.935 with zero false rejects.

Anomaly branch: AUROC 0.862 on DeepPCB, 0.22 on PKU (does not transfer across board designs). An earlier figure of 0.918 came from test images that were inside the reference bank and is not valid.

Full tables: [results/RESULTS.md](results/RESULTS.md). Training curves and confusion matrices: [results/training/](results/training/).

## Repository layout

```
├── prepare_dataset.py      # PKU VOC → YOLO format, 80/20 split, data.yaml
├── export_models.py        # PyTorch → ONNX
├── setup_anomaly_data.py   # build DeepPCB defect-free reference set
├── fix_anomaly_data.py
├── train_anomaly.py        # build the kNN reference bank
├── demo_inspect.py         # laptop demo: detector + anomaly → PASS/FAIL
├── anomaly_model.pkl       # fitted anomaly model (laptop)
├── anomaly_bank.npz        # NumPy reference bank used on the Jetson
├── val_set.tar.gz.part_*   # validation set for Jetson FP16 accuracy (cat parts, then extract)
├── data.yaml
├── models/                 # trained weights (.pt) and ONNX exports
├── jetson/                 # TensorRT inference + IMX219 camera scripts
├── results/                # result tables, training curves, ablation data
├── docs/images/            # figures used in this README
└── test_images/
```

## Usage

### Train and export (PC)

```bash
pip install -r requirements.txt
python prepare_dataset.py
yolo detect train model=yolov8n.pt data=pcb_project/data.yaml epochs=100 imgsz=640 batch=16
yolo detect train model=yolo11n.pt data=pcb_project/data.yaml epochs=100 imgsz=640 batch=16
yolo export model=models/yolov8n_best.pt format=onnx opset=18
python setup_anomaly_data.py && python train_anomaly.py
python demo_inspect.py
```

### Deploy (Jetson Nano, JetPack 4.6.1)

```bash
/usr/src/tensorrt/bin/trtexec --onnx=yolov8n_best.onnx --fp16 --saveEngine=yolov8n.engine
export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libgomp.so.1
python3 jetson/infer_img.py --engine yolov8n.engine --img board.jpg --out result.jpg
```

Camera capture and troubleshooting: [jetson/README.md](jetson/README.md).

## Setup

| | |
|---|---|
| Training | NVIDIA T550 laptop GPU, PyTorch 2.5.1, Ultralytics; 100 epochs, 640 px, batch 16 |
| Edge | Jetson Nano 4 GB, JetPack 4.6.1, TensorRT 8.0.1.6, PyCUDA, 5 W mode |
| Camera | Raspberry Pi Camera v2 (IMX219), CSI |
| Data | [PKU PCB defects](https://www.kaggle.com/datasets/akhatova/pcb-defects), [DeepPCB](https://github.com/tangsanli5201/DeepPCB) |

## Limitations

One training run per model, results on the validation split, a single detection dataset, no power measurement, and live camera shots of real boards fall outside the training distribution.

## License

MIT
