#!/usr/bin/env python3
"""
jetson_camera.py — Live CSI-camera PCB defect inspection on Jetson Nano.
Reuses the same TensorRT FP16 engine, direct-resize pre-processing and
0.4 confidence threshold used in the benchmarks (jetson_infer.py).

Run (after: export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libgomp.so.1):
    python3 jetson_camera.py                 # live preview window (needs a display)
    python3 jetson_camera.py --headless      # no window; saves annotated frames on defect
    python3 jetson_camera.py --snap out.jpg  # grab ONE frame, infer, save, exit (best over PuTTY)

Controls in windowed mode:  q = quit,  s = save current frame.
"""
import cv2
import numpy as np
import time
import argparse
import os
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # noqa: F401  (initialises CUDA context)

# ============ CONFIG ============
ENGINE_PATH = "yolov8n_fp16.engine"   # paper's edge winner; use yolo11n_fp16.engine to compare
INPUT_SIZE  = 640
CONF_THRES  = 0.4
IOU_THRES   = 0.45
CLASS_NAMES = ["missing_hole", "mouse_bite", "open_circuit",
               "short", "spur", "spurious_copper"]
COLORS = [(0, 0, 255), (0, 165, 255), (0, 255, 255),
          (255, 0, 0), (255, 0, 255), (0, 255, 0)]

# ============ TensorRT engine wrapper ============
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

class TRTEngine:
    def __init__(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(
                "Engine '%s' not found. Build it on the Jetson first:\n"
                "  /usr/src/tensorrt/bin/trtexec --onnx=yolov8n.onnx "
                "--fp16 --saveEngine=yolov8n_fp16.engine" % path)
        with open(path, "rb") as f, trt.Runtime(TRT_LOGGER) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()
        self.bindings = []
        self.host_in = self.dev_in = None
        self.host_out = self.dev_out = None
        for i in range(self.engine.num_bindings):
            shape = self.engine.get_binding_shape(i)
            size = int(np.prod(shape))
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            host = cuda.pagelocked_empty(size, dtype)
            dev = cuda.mem_alloc(host.nbytes)
            self.bindings.append(int(dev))
            if self.engine.binding_is_input(i):
                self.host_in, self.dev_in, self.in_shape = host, dev, shape
            else:
                self.host_out, self.dev_out, self.out_shape = host, dev, shape

    def infer(self, chw):
        np.copyto(self.host_in, np.ascontiguousarray(chw).ravel())
        cuda.memcpy_htod_async(self.dev_in, self.host_in, self.stream)
        self.context.execute_async_v2(self.bindings, self.stream.handle)
        cuda.memcpy_dtoh_async(self.host_out, self.dev_out, self.stream)
        self.stream.synchronize()
        return self.host_out.reshape(self.out_shape)

# ============ pre / post processing (matches benchmark) ============
def preprocess(frame):
    img = cv2.resize(frame, (INPUT_SIZE, INPUT_SIZE))          # direct resize, as benchmarked
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return img.transpose(2, 0, 1)                               # HWC -> CHW

def postprocess(output, orig_w, orig_h):
    # output shape 1 x (4+C) x 8400  ->  8400 x (4+C)
    pred = np.squeeze(output, 0).T
    boxes, scores, cls_ids = [], [], []
    sx, sy = orig_w / INPUT_SIZE, orig_h / INPUT_SIZE
    for row in pred:
        cls_scores = row[4:]
        cid = int(np.argmax(cls_scores))
        conf = float(cls_scores[cid])
        if conf < CONF_THRES:
            continue
        cx, cy, w, h = row[:4]
        x1 = (cx - w / 2) * sx; y1 = (cy - h / 2) * sy
        boxes.append([int(x1), int(y1), int(w * sx), int(h * sy)])
        scores.append(conf); cls_ids.append(cid)
    keep = cv2.dnn.NMSBoxes(boxes, scores, CONF_THRES, IOU_THRES) if boxes else []
    dets = []
    for k in np.array(keep).flatten():
        x, y, w, h = boxes[k]
        dets.append((x, y, x + w, y + h, cls_ids[k], scores[k]))
    return dets

def draw(frame, dets, fps):
    fail = len(dets) > 0
    for x1, y1, x2, y2, cid, conf in dets:
        c = COLORS[cid]
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
        cv2.putText(frame, "%s %.2f" % (CLASS_NAMES[cid], conf), (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
    verdict = "FAIL (%d)" % len(dets) if fail else "PASS"
    vc = (0, 0, 255) if fail else (0, 200, 0)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), (30, 30, 30), -1)
    cv2.putText(frame, "%s   %.1f FPS" % (verdict, fps), (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, vc, 2, cv2.LINE_AA)
    return frame

# ============ CSI camera (nvarguscamerasrc) ============
def gstreamer_pipeline(sensor_id=0, cap_w=1280, cap_h=720, flip=0):
    return ("nvarguscamerasrc sensor-id=%d ! "
            "video/x-raw(memory:NVMM), width=%d, height=%d, framerate=30/1 ! "
            "nvvidconv flip-method=%d ! video/x-raw, format=BGRx ! "
            "videoconvert ! video/x-raw, format=BGR ! appsink drop=1" %
            (sensor_id, cap_w, cap_h, flip))

# ============ main ============
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=ENGINE_PATH)
    ap.add_argument("--headless", action="store_true", help="no window; save frame when a defect is found")
    ap.add_argument("--snap", metavar="OUT.jpg", help="grab one frame, infer, save, exit")
    ap.add_argument("--flip", type=int, default=0, help="nvvidconv flip-method (try 2 if image is upside down)")
    ap.add_argument("--sensor-id", type=int, default=0, help="Argus sensor index (0 when only one camera is bound, even on CAM1)")
    args = ap.parse_args()

    print("Loading engine:", args.engine)
    net = TRTEngine(args.engine)
    print("Opening CSI camera on sensor-id %d..." % args.sensor_id)
    cap = cv2.VideoCapture(gstreamer_pipeline(sensor_id=args.sensor_id, flip=args.flip), cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        raise RuntimeError("Camera failed to open. Check ribbon (blue side to USB ports) "
                           "and test: gst-launch-1.0 nvarguscamerasrc num-buffers=1 ! "
                           "'video/x-raw(memory:NVMM),width=1280,height=720' ! nvjpegenc ! "
                           "filesink location=test.jpg")

    # single-shot mode (safest over a PuTTY serial session, no display needed)
    if args.snap:
        for _ in range(5):            # discard first frames while sensor warms up
            cap.read()
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Could not read a frame.")
        t = time.time()
        dets = postprocess(net.infer(preprocess(frame)), frame.shape[1], frame.shape[0])
        fps = 1.0 / (time.time() - t)
        out = draw(frame, dets, fps)
        cv2.imwrite(args.snap, out)
        print("Saved %s  |  %s  |  %.1f ms" %
              (args.snap, "FAIL %d" % len(dets) if dets else "PASS", 1000.0 / fps))
        for d in dets:
            print("  %-16s conf=%.2f box=%s" % (CLASS_NAMES[d[4]], d[5], d[:4]))
        cap.release(); return

    # continuous mode
    n, t0 = 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = time.time()
        dets = postprocess(net.infer(preprocess(frame)), frame.shape[1], frame.shape[0])
        fps = 1.0 / (time.time() - t)
        out = draw(frame, dets, fps)
        if args.headless:
            if dets:
                fn = "defect_%04d.jpg" % n; cv2.imwrite(fn, out)
                print("%s  FAIL %d  -> %s" % (time.strftime("%H:%M:%S"), len(dets), fn)); n += 1
            if time.time() - t0 > 2:
                print("running... %.1f FPS (no defect)" % fps); t0 = time.time()
        else:
            cv2.imshow("PCB live inspection", out)
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'):
                break
            if k == ord('s'):
                fn = "snap_%04d.jpg" % n; cv2.imwrite(fn, out); print("saved", fn); n += 1

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
