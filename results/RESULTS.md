# Results

All results on the PKU PCB defect dataset (693 images, 6 classes), split 554 train / 139 validation (602 defects) with a fixed seed.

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

## 2. FP16 and input resizing

Measured on the Jetson Nano with `jetson/jetson_resize_test.py` (139 images). *Kept*: aspect ratio preserved with a border, as in training. *Stretched*: resized directly to 640×640.

| mAP@0.5 / mAP@0.5:0.95 (%) | YOLOv8n | YOLO11n |
|---|---|---|
| Laptop FP32, kept (Ultralytics) | 91.4 / 48.2 | 92.3 / 49.1 |
| Jetson FP16, kept | 91.0 / 48.9 | **92.7 / 49.1** |
| Jetson FP16, stretched | 90.5 / 43.7 | 89.5 / 42.4 |

Precision and resizing varied separately, in ONNX Runtime on a CPU:

| | YOLOv8n | YOLO11n |
|---|---|---|
| FP32, kept | 90.9 / 49.2 | 92.7 / 49.7 |
| FP16, kept | 90.8 / 49.3 | 92.7 / 49.3 |
| FP32, stretched | 90.4 / 43.6 | 89.3 / 42.8 |
| FP16, stretched | 90.5 / 44.0 | 89.6 / 42.8 |

The loss grows with how elongated the board is (mAP@0.5:0.95 points lost by stretching, FP32):

| Longer side / shorter side | Images | YOLOv8n | YOLO11n |
|---|---|---|---|
| 1.0–1.2 | 59 | 2.6 | 2.2 |
| 1.2–1.5 | 51 | 2.6 | 4.4 |
| 1.5–1.9 | 29 | 12.7 | 15.1 |

**Correction:** earlier versions gave 88.0 / 41.3 (YOLOv8n) and 86.9 / 40.3 (YOLO11n) for the Jetson and concluded that FP16 reverses the ranking. Those values came from stretched images and an older evaluation script that also scored about 2.5 points too low.

### Speed, power and energy (Jetson Nano, 5 W mode)

| | YOLOv8n | YOLO11n |
|---|---|---|
| Inference, Python runtime with copies | 67.4 ms | 71.5 ms |
| Throughput, `trtexec` | 15.5 /s | 14.5 /s |
| Module power while running (idle 1.63 W) | 4.24 W | 4.22 W |
| Energy per inference | 0.27 J | 0.29 J |

Power is the average of the 5 V input sensor over about 50 s of continuous inference. Pre-processing, the anomaly branch and the camera are not included.

Inference time varies between sessions. In the five unseen-design runs (section 2b) it was higher than above; the cause was not isolated, but YOLOv8n was faster every time:

| Inference (ms) | Round 1 | 2 | 3 | 4 | 5 | Mean |
|---|---|---|---|---|---|---|
| YOLOv8n | 74.2 | 73.2 | 70.0 | 78.8 | 77.4 | 74.7 |
| YOLO11n | 75.6 | 75.9 | 72.9 | 82.2 | 80.5 | 77.4 |

## 2b. Board designs not seen in training

`new_board_test.py`: train on eight of the ten PKU designs, test on the other two, five rounds. mAP@0.5 / mAP@0.5:0.95 (%).

**Jetson Nano, FP16**

| Test designs | Images | YOLOv8n kept | YOLO11n kept | YOLOv8n stretched | YOLO11n stretched |
|---|---|---|---|---|---|
| 01, 12 | 180 | 62.2 / 27.4 | 58.8 / 23.7 | 53.3 / 22.2 | 52.7 / 21.4 |
| 07, 11 | 120 | 90.2 / 43.8 | 91.3 / 43.3 | 89.5 / 39.1 | 90.0 / 38.1 |
| 09, 10 | 92 | 80.0 / 38.6 | 80.0 / 40.3 | 86.7 / 39.8 | 86.7 / 41.4 |
| 05, 08 | 120 | 84.5 / 40.7 | 86.8 / 42.5 | 80.5 / 35.6 | 79.8 / 35.2 |
| 04, 06 | 181 | 70.4 / 31.9 | 68.2 / 32.0 | 61.8 / 26.8 | 69.2 / 31.1 |
| **Mean** | | **77.4 / 36.5** | **77.0 / 36.4** | 74.4 / 32.7 | 75.7 / 33.4 |
| Std. dev. | | 11.2 / 6.7 | 13.4 / 8.4 | 16.0 / 7.8 | 15.1 / 7.7 |

**Laptop, FP32**

| Test designs | Images | YOLOv8n kept | YOLO11n kept | YOLOv8n stretched | YOLO11n stretched |
|---|---|---|---|---|---|
| 01, 12 | 180 | 62.5 / 27.6 | 58.9 / 23.8 | 53.3 / 22.3 | 52.7 / 21.6 |
| 07, 11 | 120 | 90.2 / 44.0 | 91.5 / 43.4 | 89.4 / 39.3 | 89.8 / 38.2 |
| 09, 10 | 92 | 80.4 / 38.5 | 80.1 / 40.4 | 86.8 / 39.7 | 86.5 / 41.5 |
| 05, 08 | 120 | 84.4 / 40.8 | 86.8 / 42.3 | 81.3 / 35.6 | 80.3 / 35.3 |
| 04, 06 | 181 | 70.2 / 32.0 | 68.4 / 32.4 | 62.2 / 26.8 | 69.2 / 31.4 |
| **Mean** | | **77.5 / 36.6** | **77.1 / 36.5** | 74.6 / 32.7 | 75.7 / 33.6 |
| Std. dev. | | 11.1 / 6.7 | 13.4 / 8.3 | 16.0 / 7.8 | 15.1 / 7.7 |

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

One-time engine load: 244.6 ms. YOLO11n engine, stretched input.

## 4. Board-level PASS/FAIL ablation

| Domain (defective / defect-free) | Rule | Recall | False-reject rate |
|---|---|---|---|
| PKU (139 / 10) | YOLO11n | 0.935 | 0.000 |
| PKU | Anomaly only | 1.000 | 1.000 |
| PKU | Combined (OR) | 1.000 | 1.000 |
| DeepPCB (500 / 500) | YOLO11n | 0.034 | 0.008 |
| DeepPCB | YOLOv8n | 0.360 | 0.094 |
| DeepPCB | Anomaly only | 0.914 | 0.528 |
| DeepPCB | YOLO11n combined (OR) | 0.916 | 0.532 |

For DeepPCB the reference bank holds the 1,000 training templates and the threshold (10.20) is chosen on the training pairs.

**Correction:** the earlier DeepPCB rows (detector recall 0.935, anomaly recall 1.000 with no false rejects) paired DeepPCB defect-free boards with *PKU* defective boards. The files in `ablation/` come from that run, so their `clean_deeppcb_test` rows should not be read as DeepPCB results.

## 5. Anomaly branch (handcrafted descriptor + 5-NN)

| Protocol | AUROC | F1 | Accuracy |
|---|---|---|---|
| DeepPCB, official held-out split | 0.862 | 0.796 | 78.3% |
| PKU colour boards | 0.222 | – | – |
| Initial calibration (invalid, see note) | 0.918 | 0.930 | 91.8% |

**Note:** an earlier version of this repository reported AUROC 0.918. That test scored images that were part of the reference bank, so it measured the difference between image sources rather than defects. It is kept here for transparency; the valid numbers are the first two rows. The branch separates defective from clean boards only when the bank and the test boards come from the same source (a domain gap).

## Limitations

One training run per split; the random-split results use the validation images that also selected the checkpoint; only ten defect-free PKU boards for the false-reject rate.
