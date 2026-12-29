# Jetson Nano deployment

Scripts for running the PCB defect detector on an NVIDIA Jetson Nano 4 GB (JetPack 4.6.1, TensorRT 8.0.1.6).

| File | What it does |
|---|---|
| `infer_img.py` | Runs the TensorRT FP16 engine on one image and saves an annotated result. NumPy NMS, so it works with the stock JetPack OpenCV. |
| `jetson_resize_test.py` | Measures mAP of the engines with the aspect ratio kept and with stretched input. |
| `jetson_camera.py` | Live inference from the IMX219 CSI camera through a GStreamer pipeline. Needs an OpenCV build with GStreamer. |

## 1. Build the FP16 engine (on the Jetson)

A TensorRT engine is tied to the GPU and TensorRT version it is built on, so build it on the device:

```bash
/usr/src/tensorrt/bin/trtexec --onnx=yolov8n.onnx --fp16 --saveEngine=yolov8n.engine
/usr/src/tensorrt/bin/trtexec --onnx=yolo11n.onnx --fp16 --saveEngine=yolo11n.engine
```

## 2. Run on an image

```bash
export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libgomp.so.1   # avoids an OpenMP TLS error when importing OpenCV
python3 infer_img.py --engine yolov8n.engine --img board.jpg --out result.jpg
```

## 3. Run on a camera frame

```bash
gst-launch-1.0 nvarguscamerasrc sensor-id=0 num-buffers=1 ! \
  'video/x-raw(memory:NVMM),width=1280,height=720' ! nvjpegenc ! filesink location=frame.jpg
python3 infer_img.py --engine yolov8n.engine --img frame.jpg --out result.jpg
```

## 4. Measure accuracy on the device

```bash
cat ../val_set.tar.gz.part_* | tar xz          # images/val and labels/val
python3 jetson_resize_test.py --images images/val --labels labels/val \
  --engines yolov8n.engine yolo11n.engine
```

`infer_img.py` and `jetson_camera.py` keep the aspect ratio of the image and add a grey border, as training does. Do not replace this with a plain `cv2.resize` to 640×640: it costs 5 to 7 points of mAP@0.5:0.95.

## Troubleshooting notes

| Symptom | Cause | Fix |
|---|---|---|
| `No cameras available` | Sensor not detected | `dmesg \| grep imx219`. Error `-121` means the sensor is not answering on I²C: power off and reseat the ribbon at both ends. |
| Camera on CAM1 but `sensor-id=1` fails | Argus numbers only the sensors that bound successfully | Use `sensor-id=0` when only one camera is bound. |
| `cv2.VideoCapture` cannot open the camera | pip OpenCV has no GStreamer | Capture with `gst-launch-1.0` (above), or build OpenCV with GStreamer. |
| `module 'cv2' has no attribute 'dnn'` | Minimal OpenCV build | Use `infer_img.py`, which has its own NMS. |
| Blurry captures | IMX219 v2 lens is fixed-focus (~0.5 m and beyond) | Increase stand-off or use a focus-adjustable lens. |
