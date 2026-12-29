#!/usr/bin/env python3
"""
jetson_resize_test.py - Accuracy of the TensorRT FP16 engines with two resizing methods.

  stretch : image squeezed directly to 640x640 (what the Jetson pipeline did so far)
  keep    : aspect ratio kept, grey border added (what training used)

Usage (Jetson, Python 3.6+, only numpy + opencv + pycuda + tensorrt):
  export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libgomp.so.1
  python3 jetson_resize_test.py --images images/val --labels labels/val \
      --engines yolov8n.engine yolo11n.engine

Results are printed and saved to resize_test_results.json.
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

SIZE = 640
NC = 6
CONF = 0.001
NMS_IOU = 0.7
MAX_DET = 300
IOUS = np.linspace(0.5, 0.95, 10)


class TRTEngine(object):
    def __init__(self, path):
        import pycuda.autoinit  # noqa: F401
        import pycuda.driver as cuda
        import tensorrt as trt
        self.cuda = cuda
        logger = trt.Logger(trt.Logger.WARNING)
        with open(path, "rb") as f, trt.Runtime(logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()
        self.bindings = []
        for i in range(self.engine.num_bindings):
            shape = tuple(self.engine.get_binding_shape(i))
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            host = cuda.pagelocked_empty(int(np.prod(shape)), dtype)
            dev = cuda.mem_alloc(host.nbytes)
            self.bindings.append(int(dev))
            if self.engine.binding_is_input(i):
                self.h_in, self.d_in = host, dev
            else:
                self.h_out, self.d_out, self.out_shape = host, dev, shape

    def infer(self, chw):
        np.copyto(self.h_in, chw.ravel())
        self.cuda.memcpy_htod_async(self.d_in, self.h_in, self.stream)
        self.context.execute_async_v2(self.bindings, self.stream.handle)
        self.cuda.memcpy_dtoh_async(self.h_out, self.d_out, self.stream)
        self.stream.synchronize()
        return np.array(self.h_out, dtype=np.float32).reshape(self.out_shape)


class OnnxModel(object):
    """Only for checking this script on a PC: pass .onnx files instead of .engine."""

    def __init__(self, path):
        import onnxruntime as ort
        self.s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.name = self.s.get_inputs()[0].name

    def infer(self, chw):
        return self.s.run(None, {self.name: chw[None]})[0]


def preprocess(im, mode):
    h, w = im.shape[:2]
    if mode == "stretch":
        out = cv2.resize(im, (SIZE, SIZE))
        scale, pad = (SIZE / float(w), SIZE / float(h)), (0, 0)
    else:
        r = SIZE / float(max(h, w))
        nw, nh = int(round(w * r)), int(round(h * r))
        px, py = (SIZE - nw) // 2, (SIZE - nh) // 2
        out = np.full((SIZE, SIZE, 3), 114, np.uint8)
        out[py:py + nh, px:px + nw] = cv2.resize(im, (nw, nh))
        scale, pad = (r, r), (px, py)
    chw = np.ascontiguousarray(out[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0
    return chw, scale, pad


def box_iou(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area_a = (a[:, 2:] - a[:, :2]).prod(1)[:, None]
    area_b = (b[:, 2:] - b[:, :2]).prod(1)[None]
    return inter / (area_a + area_b - inter + 1e-9)


def nms(boxes, scores, cls):
    shifted = boxes + cls[:, None] * 1e5      # NMS within each class
    order = scores.argsort()[::-1]
    keep = []
    while len(order) and len(keep) < MAX_DET:
        i = order[0]
        keep.append(i)
        order = order[1:]
        if len(order):
            order = order[box_iou(shifted[i:i + 1], shifted[order])[0] <= NMS_IOU]
    return np.array(keep, dtype=int)


def decode(out, scale, pad):
    p = np.squeeze(out)
    if p.shape[0] == 4 + NC:
        p = p.T
    cls, conf = p[:, 4:].argmax(1), p[:, 4:].max(1)
    k = conf > CONF
    b, cls, conf = p[k, :4].astype(np.float64), cls[k], conf[k]
    xy = np.concatenate([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)
    xy = (xy - np.array(pad * 2)) / np.array(scale * 2)
    j = nms(xy, conf, cls)
    return xy[j], conf[j], cls[j]


def load_labels(path, w, h):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return np.zeros(0, int), np.zeros((0, 4))
    a = np.loadtxt(path, ndmin=2)
    x = a[:, 1:5] * np.array([w, h, w, h])
    return a[:, 0].astype(int), np.concatenate([x[:, :2] - x[:, 2:] / 2, x[:, :2] + x[:, 2:] / 2], 1)


def match(boxes, cls, gt_cls, gt_boxes):
    tp = np.zeros((len(boxes), len(IOUS)), bool)
    if not len(boxes) or not len(gt_boxes):
        return tp
    iou = box_iou(boxes, gt_boxes) * (cls[:, None] == gt_cls[None])
    for q, t in enumerate(IOUS):
        used = set()
        for d in range(len(boxes)):
            for g in iou[d].argsort()[::-1]:
                if iou[d, g] < t:
                    break
                if g not in used:
                    used.add(g)
                    tp[d, q] = True
                    break
    return tp


def average_precision(tp, conf, cls, gt_cls):
    order = np.argsort(-conf, kind="mergesort")
    tp, cls = tp[order], cls[order]
    ap = np.zeros((NC, len(IOUS)))
    grid = np.linspace(0, 1, 101)
    for c in range(NC):
        t, n = tp[cls == c], (gt_cls == c).sum()
        if n == 0:
            ap[c] = np.nan
            continue
        if not len(t):
            continue
        cum = t.cumsum(0)
        rec, pre = cum / float(n), cum / np.arange(1, len(t) + 1)[:, None].astype(float)
        for z in range(len(IOUS)):
            r = np.concatenate([[0], rec[:, z], [1]])
            p = np.concatenate([[1], pre[:, z], [0]])
            p = np.maximum.accumulate(p[::-1])[::-1]
            y = np.interp(grid, r, p)
            ap[c, z] = ((y[1:] + y[:-1]) / 2 * np.diff(grid)).sum()
    return ap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--engines", nargs="+", required=True)
    ap.add_argument("--out", default="resize_test_results.json")
    a = ap.parse_args()

    images = sorted(p for p in glob.glob(os.path.join(a.images, "*"))
                    if p.lower().endswith((".jpg", ".jpeg", ".png")))
    if not images:
        sys.exit("No images found in " + a.images)
    lab = [os.path.join(a.labels, os.path.splitext(os.path.basename(p))[0] + ".txt") for p in images]
    missing = sum(not os.path.exists(p) for p in lab)
    if missing:
        sys.exit("%d of %d label files are missing in %s" % (missing, len(images), a.labels))
    for e in a.engines:
        if not os.path.exists(e):
            sys.exit("Engine not found: " + e)

    results = []
    for path in a.engines:
        name = os.path.basename(path)
        net = OnnxModel(path) if path.endswith(".onnx") else TRTEngine(path)
        store = {"stretch": [], "keep": []}
        times, gts = [], []
        for n, (ip, lp) in enumerate(zip(images, lab)):
            im = cv2.imread(ip)
            if im is None:
                sys.exit("Cannot read " + ip)
            gc, gb = load_labels(lp, im.shape[1], im.shape[0])
            gts.append(gc)
            for mode in ("stretch", "keep"):
                chw, scale, pad = preprocess(im, mode)
                t0 = time.time()
                out = net.infer(chw)
                if n >= 5:                     # first images are warm-up
                    times.append((time.time() - t0) * 1000)
                b, s, c = decode(out, scale, pad)
                store[mode].append((match(b, c, gc, gb), s, c))
            if (n + 1) % 20 == 0:
                print("  %s: %d/%d" % (name, n + 1, len(images)))
                sys.stdout.flush()
        gt = np.concatenate(gts)
        for mode in ("stretch", "keep"):
            m = average_precision(*[np.concatenate([x[i] for x in store[mode]]) for i in range(3)], gt_cls=gt)
            results.append(dict(engine=name, resize=mode, images=len(images), defects=int(len(gt)),
                                map50=round(100 * float(np.nanmean(m[:, 0])), 2),
                                map50_95=round(100 * float(np.nanmean(m)), 2),
                                ap50_per_class=[round(100 * float(v), 1) for v in m[:, 0]],
                                infer_ms=round(float(np.mean(times)), 1) if times else None))
        del net

    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)
    print("\n%-24s %-8s %8s %12s %10s" % ("engine", "resize", "mAP@0.5", "mAP@0.5:0.95", "infer ms"))
    for r in results:
        print("%-24s %-8s %8.1f %12.1f %10s" % (r["engine"], r["resize"], r["map50"], r["map50_95"], r["infer_ms"]))
    print("\n%d images, %d defects. Saved to %s" % (results[0]["images"], results[0]["defects"], a.out))


if __name__ == "__main__":
    main()
