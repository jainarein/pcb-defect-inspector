"""
new_board_test.py - How well do the detectors work on board designs they have never seen?

The 10 PKU board designs are divided into 5 groups of 2 (most elongated paired with least
elongated). Each round trains on 8 designs and tests on the other 2, so after 5 rounds every
image has been tested once by a model that never saw its board design.

  python new_board_test.py --check        quick trial: 1 epoch, 1 round, both models
  python new_board_test.py                full run (stop with Ctrl+C, run again to continue)
  python new_board_test.py --summary      show the results so far

Uses the scoring functions of jetson/jetson_resize_test.py.
"""
import argparse
import ctypes
import json
import os
import pickle
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "jetson"))      # jetson_resize_test.py
FOLDS = [("01", "12"), ("07", "11"), ("09", "10"), ("08", "05"), ("04", "06")]
MODELS = ["yolov8n", "yolo11n"]
NAMES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]


def design(p):
    m = re.search(r"_(\d\d)_", p.name)
    if not m:
        sys.exit("No board number in file name: " + p.name)
    return m.group(1)


def make_split(images, fold, out):
    test = [p for p in images if design(p) in FOLDS[fold]]
    rest = [p for p in images if design(p) not in FOLDS[fold]]
    random.Random(0).shuffle(rest)
    n = round(0.1 * len(rest))                # only used to pick the best epoch
    parts = {"val": sorted(rest[:n]), "train": sorted(rest[n:]), "test": sorted(test)}
    assert not {design(p) for p in parts["test"]} & {design(p) for p in rest}
    out.mkdir(parents=True, exist_ok=True)
    for k, v in parts.items():
        (out / (k + ".txt")).write_text("\n".join(p.as_posix() for p in v) + "\n")
    y = out / "data.yaml"
    y.write_text("path: %s\ntrain: train.txt\nval: val.txt\nnc: 6\nnames: %s\n" % (out.as_posix(), NAMES))
    return y, parts


def evaluate(onnx, test):
    import cv2
    import jetson_resize_test as J
    net, res = J.OnnxModel(str(onnx)), {}
    raw = {"stretch": [], "keep": []}
    gts = []
    for p in test:
        im = cv2.imread(str(p))
        lab = Path(str(p.parent).replace("images", "labels")) / (p.stem + ".txt")
        if not lab.exists():
            sys.exit("Missing label: %s" % lab)
        gc, gb = J.load_labels(str(lab), im.shape[1], im.shape[0])
        gts.append(gc)
        for mode in raw:
            x, s, pad = J.preprocess(im, mode)
            b, c, k = J.decode(net.infer(x), s, pad)
            raw[mode].append((J.match(b, k, gc, gb), c, k))
    for mode in raw:
        res[mode] = score(raw[mode], gts)
    return res, raw, gts


def score(rows, gts):
    import jetson_resize_test as J
    m = J.average_precision(*[np.concatenate([r[i] for r in rows]) for i in range(3)], gt_cls=np.concatenate(gts))
    return [round(100 * float(np.nanmean(m[:, 0])), 2), round(100 * float(np.nanmean(m)), 2)]


def summary(root):
    print("\nResults on unseen board designs: mAP@0.5 / mAP@0.5:0.95 (%)")
    for m in MODELS:
        rows = {"keep": [], "stretch": []}
        gts, per = [], {"keep": [], "stretch": []}
        for f in range(len(FOLDS)):
            q = root / ("%s_fold%d" % (m, f + 1)) / "test_result.pkl"
            if not q.exists():
                continue
            d = pickle.loads(q.read_bytes())
            print("  %-8s round %d (boards %s)  shape kept %5.1f / %4.1f   stretched %5.1f / %4.1f" % (
                (m, f + 1, "+".join(FOLDS[f])) + tuple(d["score"]["keep"]) + tuple(d["score"]["stretch"])))
            gts += d["gts"]
            for k in rows:
                rows[k] += d["raw"][k]
                per[k].append(d["score"][k])
        if not gts:
            print("  %-8s no finished rounds yet" % m)
            continue
        for k, t in (("keep", "shape kept"), ("stretch", "stretched")):
            a = np.array(per[k])
            sd = a.std(0, ddof=1) if len(a) > 1 else a[0] * 0
            print("  %-8s %-10s mean %.1f +- %.1f / %.1f +- %.1f   all images together %.1f / %.1f  (%d rounds)" % (
                (m, t, a[:, 0].mean(), sd[0], a[:, 1].mean(), sd[1]) + tuple(score(rows[k], gts)) + (len(a),)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "pcb_project" / "datasets" / "pcb_merged"))
    ap.add_argument("--weights", default=str(HERE))
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    root = HERE / ("new_board_check" if a.check else "new_board_runs")
    if a.summary:
        return summary(root)

    images = sorted(p.resolve() for p in (Path(a.data) / "images").rglob("*.jpg"))
    if not images:
        sys.exit("No images found in " + a.data)
    print("%d images, %d board designs" % (len(images), len({design(p) for p in images})))
    if a.device != "cpu":
        import torch
        if not torch.cuda.is_available():
            sys.exit("This Python cannot use the GPU. Use the pcb_env environment.")
        print("GPU:", torch.cuda.get_device_name(0))
    if os.name == "nt":                        # keep Windows awake while this runs
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    from ultralytics import YOLO

    for f in range(1 if a.check else len(FOLDS)):
        for m in MODELS:
            run = root / ("%s_fold%d" % (m, f + 1))
            if (run / "test_result.pkl").exists():
                print("Already done:", run.name)
                continue
            yaml, parts = make_split(images, f, root / ("split%d" % (f + 1)))
            print("\n=== %s, round %d of %d | train %d, val %d, test %d (boards %s) ===" % (
                m, f + 1, len(FOLDS), len(parts["train"]), len(parts["val"]), len(parts["test"]), "+".join(FOLDS[f])))
            last, trained = run / "weights" / "last.pt", run / "trained.txt"
            t0 = time.time()
            if not trained.exists():
                if last.exists():
                    import torch
                    epoch = torch.load(str(last), map_location="cpu", weights_only=False).get("epoch", -1)
                    if epoch == -1:                # training had already finished
                        print("Training already complete, going to the test")
                    else:
                        print("Continuing the interrupted run after epoch %d" % (epoch + 1))
                        YOLO(str(last)).train(resume=True)
                else:
                    w = Path(a.weights) / (m + ".pt")
                    YOLO(str(w) if w.exists() else m + ".pt").train(
                        data=str(yaml), epochs=1 if a.check else 100, imgsz=640, batch=a.batch, seed=0,
                        device=a.device, workers=4, project=str(root), name=run.name, exist_ok=True, plots=False)
                trained.write_text("%.2f hours in the last session\n" % ((time.time() - t0) / 3600))
            best = run / "weights" / "best.pt"
            YOLO(str(best)).export(format="onnx", opset=18, imgsz=640, device="cpu")
            sc, raw, gts = evaluate(best.with_suffix(".onnx"), parts["test"])
            (run / "test_result.pkl").write_bytes(pickle.dumps({"score": sc, "raw": raw, "gts": gts}))
            (run / "test_result.json").write_text(json.dumps({"boards": FOLDS[f], "score": sc}, indent=2))
            print("Finished %s: shape kept %s, stretched %s" % (run.name, sc["keep"], sc["stretch"]))
    summary(root)
    if a.check:
        print("\nCHECK PASSED. The scores above mean nothing (1 epoch only). Now run it without --check.")


if __name__ == "__main__":
    main()
