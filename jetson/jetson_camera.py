#!/usr/bin/env python3
"""
jetson_camera.py — Live CSI-camera PCB defect inspection on Jetson Nano.
Uses the TensorRT engine wrapper, the aspect-preserving pre-processing and the
NumPy NMS of infer_img.py, so both files must be in the same folder.

Run (after: export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libgomp.so.1):
    python3 jetson_camera.py                 # live preview window (needs a display)
    python3 jetson_camera.py --headless      # no window; saves annotated frames on defect
    python3 jetson_camera.py --snap out.jpg  # grab ONE frame, infer, save, exit (best over PuTTY)

Controls in windowed mode:  q = quit,  s = save current frame.
"""
import argparse
import time

import cv2

from infer_img import CLASS_NAMES, COLORS, TRTEngine, postprocess, preprocess

ENGINE_PATH = "yolov8n.engine"


def detect(net, frame):
    chw, r, pad = preprocess(frame)
    return postprocess(net.infer(chw), r, pad, frame.shape[1], frame.shape[0])


def draw(frame, dets, fps):
    fail = len(dets) > 0
    for (x1, y1, bw, bh), cid, conf in dets:
        c = COLORS[cid]
        cv2.rectangle(frame, (x1, y1), (x1 + bw, y1 + bh), c, 2)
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
                           "filesink location=test.jpg. "
                           "pip OpenCV has no GStreamer: see README.md, step 3.")

    # single-shot mode (safest over a PuTTY serial session, no display needed)
    if args.snap:
        for _ in range(5):            # discard first frames while sensor warms up
            cap.read()
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Could not read a frame.")
        t = time.time()
        dets = detect(net, frame)
        fps = 1.0 / (time.time() - t)
        out = draw(frame, dets, fps)
        cv2.imwrite(args.snap, out)
        print("Saved %s  |  %s  |  %.1f ms" %
              (args.snap, "FAIL %d" % len(dets) if dets else "PASS", 1000.0 / fps))
        for d in dets:
            print("  %-16s conf=%.2f box=%s" % (CLASS_NAMES[d[1]], d[2], d[0]))
        cap.release(); return

    # continuous mode
    n, t0 = 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = time.time()
        dets = detect(net, frame)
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
