# Results

All results on the PKU PCB defect dataset (693 images, 6 classes), split 554 train / 139 validation (602 defects) with a fixed seed. Full details and discussion are in the [paper](../paper/PCB_Defect_Inspection_Jetson_Nano.pdf).

## 1. Detection on the laptop (FP32)

NVIDIA T550 laptop GPU, 100 epochs, 640×640, batch 16, AdamW.

| Metric | YOLOv8n | YOLO11n |
|---|---|---|
| mAP@0.5 | 91.4% | **92.3%** |
| mAP@0.5:0.95 | 48.2% | **49.1%** |
| Precision / Recall | 94.8% / **87.9%** | **95.3%** / 87.7% |
| Parameters | 3.13 M | **2.60 M** |
| GFLOPs | 8.6 | **6.4** |
| Weight file | 6.2 MB | **5.3 MB** |
| CPU latency (ONNX) | **54.3 ms** | 70.4 ms |
| Training time | **1.55 h** | 5.4 h |

### Per-class (YOLO11n)

| Class | Instances | Precision | Recall | AP@0.5 |
|---|---|---|---|---|
| Missing hole | 115 | 0.985 | 0.974 | 0.981 |
| Mouse bite | 107 | 0.959 | 0.869 | 0.933 |
| Open circuit | 78 | 0.933 | 0.898 | 0.942 |
| Short | 77 | 0.993 | 0.909 | 0.970 |
| Spur | 82 | 0.967 | 0.732 | 0.798 |
| Spurious copper | 143 | 0.941 | 0.889 | 0.945 |

## 2. FP16 on the Jetson Nano — the ranking reverses

Both models converted to TensorRT FP16 engines on the Jetson and re-evaluated **on the device** on the same 139 images.

| | YOLOv8n | YOLO11n |
|---|---|---|
| mAP@0.5, laptop FP32 | 91.4% | **92.3%** |
| mAP@0.5, Jetson FP16 | **88.0%** | 86.9% |
| mAP@0.5:0.95, Jetson FP16 | **41.3%** | 40.3% |
| Latency, Jetson FP16 | **64.1 ms** | 68.2 ms |
| Throughput | **15.6 FPS** | 14.7 FPS |

YOLO11n wins on the laptop; YOLOv8n is both more accurate and faster after deployment. The edge model has to be chosen by measuring on the target.

## 3. Full pipeline on the Jetson (per board)

| Stage | Time (ms) |
|---|---|
| Pre-processing | 31.6 |
| Host → device copy | 3.3 |
| GPU inference (FP16) | 70.1 |
| Device → host copy | 0.4 |
| Non-maximum suppression | 3.8 |
| Anomaly descriptor (CPU) | 24.9 |
| 5-NN scoring (CPU) | 2.8 |
| **Total** | **136.9** (≈7.3 boards/s) |

One-time engine load: 244.6 ms.

## 4. Board-level PASS/FAIL ablation

| Domain | Rule | Recall | False-reject rate | Precision |
|---|---|---|---|---|
| PKU | Detector only | 0.935 | **0.000** | **1.000** |
| PKU | Anomaly only | 1.000 | 1.000 | 0.933 |
| PKU | Fused (OR) | 1.000 | 1.000 | 0.933 |
| DeepPCB | Detector only | 0.935 | 0.008 | 0.970 |
| DeepPCB | Anomaly only | 1.000 | **0.000** | **1.000** |
| DeepPCB | Fused (OR) | 1.000 | 0.008 | 0.972 |

## 5. Anomaly branch (handcrafted descriptor + 5-NN)

| Protocol | AUROC | F1 | Accuracy |
|---|---|---|---|
| DeepPCB, official held-out split | 0.862 | 0.796 | 78.3% |
| PKU colour boards | 0.222 | – | – |
| Initial calibration (invalid, see note) | 0.918 | 0.930 | 91.8% |

**Note:** an earlier version of this repository reported AUROC 0.918. That test scored images that were part of the reference bank, so it measured the difference between image sources rather than defects. It is kept here for transparency; the valid numbers are the first two rows. The branch separates defective from clean boards only when the bank and the test boards come from the same source (a domain gap).

## Limitations

Single training run per model; results on the validation split, which also selected the checkpoint; one detection dataset; ten clean PKU boards for the false-reject rate; no power measurement.
