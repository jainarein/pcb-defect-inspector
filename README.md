# PCB Defect Inspector

PCB defect detection with YOLOv8n and YOLO11n, deployed as TensorRT FP16 engines on an NVIDIA Jetson Nano 4 GB, plus a training-free nearest-neighbour anomaly branch. 

## On-device results

YOLOv8n TensorRT FP16 engine running on the Jetson Nano:

| Missing hole | Open circuit | Spurious copper |
|---|---|---|
| ![](docs/images/jetson_missing_hole.jpg) | ![](docs/images/jetson_open_circuit.jpg) | ![](docs/images/jetson_spurious_copper.jpg) |

## Pipeline

![Pipeline](docs/images/pipeline.png)

- **Detection (GPU):** fit to 640×640 with the aspect ratio kept → YOLO TensorRT FP16 → confidence ≥ 0.4 → NMS (IoU 0.45).
- **Anomaly (CPU):** resize to 224×224 → 224-d descriptor (96 colour histogram + 64 Canny edge density + 64 Laplacian variance) → z-score → mean distance to 5 nearest neighbours in a bank of 1,511 defect-free images.
- **Verdict:** FAIL if any defect is detected or the anomaly score exceeds its threshold.

## Results

Dataset: PKU PCB defects, 6 classes, 693 images (554 train / 139 val, 602 val defects).

| | YOLOv8n | YOLO11n |
|---|---|---|
| Parameters | 3.13 M | 2.60 M |
| mAP@0.5 / 0.5:0.95, laptop FP32 | 91.4 / 48.2 | 92.3 / 49.1 |
| mAP@0.5 / 0.5:0.95, **Jetson FP16, aspect ratio kept** | 91.0 / 48.9 | **92.7 / 49.1** |
| mAP@0.5 / 0.5:0.95, Jetson FP16, image stretched | 90.5 / 43.7 | 89.5 / 42.4 |
| mAP@0.5 / 0.5:0.95, **board designs not seen in training** (Jetson FP16, mean of 5 rounds) | 77.4 / 36.5 | 77.0 / 36.4 |
| Inference on the Jetson, Python | **67.4 ms** | 71.5 ms |
| Power / energy per inference (5 W mode) | 4.24 W / **0.27 J** | 4.22 W / 0.29 J |

- **Resizing matters, FP16 does not.** With the aspect ratio kept, as in training, the FP16 engines match the laptop. Stretching the image to 640×640 costs 5 to 7 points of mAP@0.5:0.95; FP16 alone changes it by less than 0.5.
- **New board designs are much harder.** PKU has only ten designs, and a random split puts all of them in training. On designs left out of training, mAP@0.5 drops by about 15 points and the two models perform the same. The Jetson averages match the laptop within 0.3 points here too.
- **Full pipeline: 136.9 ms per board** on the Jetson (pre-processing 31.6, inference 70.1, NMS 3.8, anomaly branch 27.7, copies 3.7), measured with stretched input.
- **The anomaly branch does not transfer to a new design.** AUROC is 0.862 on DeepPCB but 0.22 on PKU, where it rejects all ten defect-free boards. The detector alone finds 130 of 139 defective boards and rejects none of the ten.

> **Correction (December 2026).** Earlier versions of this page reported 88.0% and 86.9% on the Jetson and attributed the drop to FP16. Those values came from stretched images and an older evaluation script. The DeepPCB rows of the board-level table were also wrong and have been re-measured. See [results/RESULTS.md](results/RESULTS.md).

Full tables: [results/RESULTS.md](results/RESULTS.md). Training curves and confusion matrices: [results/training/](results/training/).

## Repository layout

```
├── prepare_dataset.py      # PKU VOC → YOLO format, 80/20 split, data.yaml
├── export_models.py        # PyTorch → ONNX
├── setup_anomaly_data.py   # build DeepPCB defect-free reference set
├── fix_anomaly_data.py
├── train_anomaly.py        # build the kNN reference bank
├── new_board_test.py       # train and test on unseen board designs (5 rounds)
├── demo_inspect.py         # laptop demo: detector + anomaly → PASS/FAIL
├── anomaly_model.pkl       # fitted anomaly model (laptop)
├── anomaly_bank.npz        # NumPy reference bank used on the Jetson
├── val_set.tar.gz.part_*   # validation set for Jetson FP16 accuracy (cat parts, then extract)
├── data.yaml
├── models/                 # trained weights (.pt) and ONNX exports
├── jetson/                 # TensorRT inference, camera and accuracy-test scripts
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
python new_board_test.py          # unseen board designs, 10 trainings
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

One training run per split, the random-split results use the validation images that also selected the checkpoint, and only ten defect-free PKU boards are available. Assembled boards in front of the camera are not detected, because training used bare boards.

## License

MIT
