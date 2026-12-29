#!/usr/bin/env python3
"""
infer_img.py - Run the TensorRT FP16 PCB defect detector on one image (Jetson Nano).

Works with the stock JetPack OpenCV build, which has no GStreamer backend and no
cv2.dnn module: non-maximum suppression is implemented in NumPy below.

Usage (on the Jetson):
    export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libgomp.so.1
    python3 infer_img.py --engine yolov8n.engine --img board.jpg --out result.jpg

To use the CSI camera, capture a frame first with GStreamer:
    gst-launch-1.0 nvarguscamerasrc sensor-id=0 num-buffers=1 ! \
      'video/x-raw(memory:NVMM),width=1280,height=720' ! nvjpegenc ! filesink location=frame.jpg
    python3 infer_img.py --engine yolov8n.engine --img frame.jpg --out result.jpg
"""
import argparse
import sys
import time

import cv2
import numpy as np
import pycuda.autoinit  # noqa: F401  (creates the CUDA context)
import pycuda.driver as cuda
import tensorrt as trt

INPUT_SIZE = 640
CONF_THRES = 0.4
IOU_THRES = 0.45
CLASS_NAMES = ["missing_hole", "mouse_bite", "open_circuit",
               "short", "spur", "spurious_copper"]
COLORS = [(0, 0, 255), (0, 165, 255), (0, 255, 255),
          (255, 0, 0), (255, 0, 255), (0, 255, 0)]
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


def nms(boxes, scores, iou_thres):
    """Greedy non-maximum suppression. boxes: list of [x, y, w, h]."""
    if not boxes:
        return []
    b = np.array(boxes, dtype=float)
    x1, y1 = b[:, 0], b[:, 1]
    x2, y2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = np.argsort(scores)[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thres]
    return keep


def preprocess(frame):
    """Fit a BGR image to 640x640 with its aspect ratio kept (grey border), as in training.

    Stretching the image instead lowers mAP@0.5:0.95 by 5 to 7 points, see results/RESULTS.md.
    Returns the CHW float32 input, the scale factor and the left/top border in pixels.
    """
    h, w = frame.shape[:2]
    r = INPUT_SIZE / float(max(h, w))
    nw, nh = int(round(w * r)), int(round(h * r))
    px, py = (INPUT_SIZE - nw) // 2, (INPUT_SIZE - nh) // 2
    canvas = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, np.uint8)
    canvas[py:py + nh, px:px + nw] = cv2.resize(frame, (nw, nh))
    rgb = canvas[:, :, ::-1].astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)), r, (px, py)


def postprocess(out, r, pad, w, h):
    """Decode the 1 x (4 + C) x 8400 output to [(x, y, w, h), class, confidence] in image pixels."""
    pred = np.squeeze(out, 0).T
    cls = pred[:, 4:].argmax(1)
    conf = pred[:, 4:].max(1)
    boxes, scores, ids = [], [], []
    for i in np.where(conf >= CONF_THRES)[0]:
        cx, cy, bw, bh = pred[i, :4]
        x1 = max(0.0, (cx - bw / 2 - pad[0]) / r)
        y1 = max(0.0, (cy - bh / 2 - pad[1]) / r)
        x2 = min(float(w), (cx + bw / 2 - pad[0]) / r)
        y2 = min(float(h), (cy + bh / 2 - pad[1]) / r)
        boxes.append([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])
        scores.append(float(conf[i]))
        ids.append(int(cls[i]))
    return [(boxes[k], ids[k], scores[k]) for k in nms(boxes, scores, IOU_THRES)]


class TRTEngine:
    """Minimal TensorRT 8 engine wrapper: one input, one output."""

    def __init__(self, path):
        with open(path, "rb") as f, trt.Runtime(TRT_LOGGER) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()
        self.bindings = []
        for i in range(self.engine.num_bindings):
            shape = self.engine.get_binding_shape(i)
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            host = cuda.pagelocked_empty(int(np.prod(shape)), dtype)
            dev = cuda.mem_alloc(host.nbytes)
            self.bindings.append(int(dev))
            if self.engine.binding_is_input(i):
                self.h_in, self.d_in = host, dev
            else:
                self.h_out, self.d_out, self.out_shape = host, dev, shape

    def infer(self, chw):
        np.copyto(self.h_in, np.ascontiguousarray(chw).ravel())
        cuda.memcpy_htod_async(self.d_in, self.h_in, self.stream)
        self.context.execute_async_v2(self.bindings, self.stream.handle)
        cuda.memcpy_dtoh_async(self.h_out, self.d_out, self.stream)
        self.stream.synchronize()
        return self.h_out.reshape(self.out_shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--img", required=True)
    ap.add_argument("--out", default="result.jpg")
    args = ap.parse_args()

    frame = cv2.imread(args.img)
    if frame is None:
        sys.exit("cannot read " + args.img)
    h, w = frame.shape[:2]

    chw, r, pad = preprocess(frame)

    net = TRTEngine(args.engine)
    for _ in range(5):          # warm-up: the first runs include GPU start-up time
        net.infer(chw)
    t0 = time.time()
    out = net.infer(chw)
    ms = (time.time() - t0) * 1000

    dets = postprocess(out, r, pad, w, h)
    for (x, y, bw, bh), k, conf in dets:
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), COLORS[k], 3)
        cv2.putText(frame, "%s %.2f" % (CLASS_NAMES[k], conf), (x, max(0, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLORS[k], 2)

    verdict = "FAIL %d" % len(dets) if dets else "PASS"
    cv2.rectangle(frame, (0, 0), (w, 40), (30, 30, 30), -1)
    cv2.putText(frame, "%s  %.1f ms" % (verdict, ms), (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (0, 0, 255) if dets else (0, 200, 0), 2)
    cv2.imwrite(args.out, frame)

    print(args.out, "|", verdict, "| %.1f ms" % ms)
    for _, k, conf in dets:
        print("  %-16s %.2f" % (CLASS_NAMES[k], conf))


if __name__ == "__main__":
    main()
