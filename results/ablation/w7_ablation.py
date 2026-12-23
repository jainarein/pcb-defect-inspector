import os, glob, json, csv, numpy as np, cv2
from ultralytics import YOLO

DET_W   = "runs/detect/pcb_project/runs/yolo11n/weights/best.pt"
BANK    = "anomaly_bank.npz"
VAL_DIR = "pcb_project/datasets/pcb_merged/images/val"
PKU_OK  = "PCB_DATASET/PCB_DATASET/PCB_USED"
DP_ROOT = "DeepPCB/PCBData"
OUT     = "paper_artifacts/w7"

def feat(img):
    im = cv2.resize(img, (224, 224)); f = []
    for c in range(3):
        h = cv2.calcHist([im], [c], None, [32], [0, 256]).flatten(); f.extend(h / h.sum())
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); e = cv2.Canny(g, 50, 150); s = 28
    for i in range(8):
        for j in range(8): f.append(e[i*s:(i+1)*s, j*s:(j+1)*s].mean() / 255.0)
    t = cv2.Laplacian(g, cv2.CV_64F)
    for i in range(8):
        for j in range(8): f.append(t[i*s:(i+1)*s, j*s:(j+1)*s].var())
    return np.array(f, dtype=np.float32)

z = np.load(BANK); B = z["bank"].astype(np.float64); MU = z["mean"]; SG = z["std"]; THR = float(z["threshold"])
Bn2 = (B ** 2).sum(1)

def anom_score(img):
    f = ((feat(img) - MU) / (SG + 1e-8)).astype(np.float64)
    d = np.sqrt(np.maximum(Bn2 + (f * f).sum() - 2 * B @ f, 0)); d.sort()
    # leave-one-out: if the image itself is in the bank its distance is ~0, skip it
    return float(d[1:6].mean()) if d[0] < 1e-3 else float(d[:5].mean())

det = YOLO(DET_W)
def max_conf(img):
    r = det.predict(img, conf=0.05, iou=0.5, imgsz=640, verbose=False)[0]
    return float(r.boxes.conf.max()) if len(r.boxes) else 0.0

def list_imgs(d):
    return sorted([p for p in glob.glob(f"{d}/*") if p.lower().endswith((".jpg", ".jpeg", ".png"))])

dp_tpl = []
for line in open(f"{DP_ROOT}/test.txt"):
    if line.strip():
        dp_tpl.append(os.path.join(DP_ROOT, line.split()[0].replace(".jpg", "_temp.jpg")))

groups = {"defective_pku_val": list_imgs(VAL_DIR),
          "clean_pku": list_imgs(PKU_OK),
          "clean_deeppcb_test": dp_tpl}

rows = []
for g, paths in groups.items():
    print(f"{g}: {len(paths)} images")
    for i, p in enumerate(paths):
        img = cv2.imread(p)
        if img is None: continue
        rows.append(dict(group=g, file=os.path.basename(p), defective=int(g.startswith("defective")),
                         det_conf=max_conf(img), anom=anom_score(img)))
        if (i + 1) % 100 == 0: print(f"  {i+1}/{len(paths)}")

with open(f"{OUT}/w7_scores.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

def evaluate(c_min, tau, rule, clean_group):
    sel = [r for r in rows if r["defective"] or r["group"] == clean_group]
    tp = fp = fn = tn = 0
    for r in sel:
        d = r["det_conf"] >= c_min; a = r["anom"] > tau
        fail = d if rule == "detector" else a if rule == "anomaly" else (d or a)
        if r["defective"]: tp += fail; fn += (not fail)
        else:              fp += fail; tn += (not fail)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec  = tp / (tp + fn) if tp + fn else 0.0
    frr  = fp / (fp + tn) if fp + tn else 0.0
    f1   = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    acc  = (tp + tn) / max(1, len(sel))
    return dict(rule=rule, clean=clean_group, c_min=c_min, tau=round(tau, 2), TP=tp, FN=fn, FP=fp, TN=tn,
                precision=round(prec, 4), recall=round(rec, 4), false_reject=round(frr, 4),
                f1=round(f1, 4), accuracy=round(acc, 4))

print("\n=== ABLATION at operating point (c_min=0.40, tau=%.2f) ===" % THR)
abl = []
for cg in ["clean_pku", "clean_deeppcb_test"]:
    for rule in ["detector", "anomaly", "fused"]:
        r = evaluate(0.40, THR, rule, cg); abl.append(r)
        print(f"  [{cg:19s}] {rule:8s}  recall {r['recall']:.3f}  false-reject {r['false_reject']:.3f}  "
              f"precision {r['precision']:.3f}  F1 {r['f1']:.3f}  (TP {r['TP']} FN {r['FN']} FP {r['FP']} TN {r['TN']})")

sweep = []
for cg in ["clean_pku", "clean_deeppcb_test"]:
    for c in [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]:
        sweep.append(evaluate(c, THR, "detector", cg))
    for tau in np.linspace(10, 60, 11):
        sweep.append(evaluate(0.40, float(tau), "anomaly", cg))
        sweep.append(evaluate(0.40, float(tau), "fused", cg))

with open(f"{OUT}/w7_ablation.json", "w") as fh: json.dump(abl, fh, indent=2)
with open(f"{OUT}/w7_sweep.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=sweep[0].keys()); w.writeheader(); w.writerows(sweep)

print("\n=== DETECTOR SENSITIVITY (clean = PKU) ===")
for r in sweep:
    if r["rule"] == "detector" and r["clean"] == "clean_pku":
        print(f"  c_min {r['c_min']:.2f}: recall {r['recall']:.3f}  false-reject {r['false_reject']:.3f}")
print("\n=== ANOMALY SENSITIVITY (clean = DeepPCB test) ===")
for r in sweep:
    if r["rule"] == "anomaly" and r["clean"] == "clean_deeppcb_test":
        print(f"  tau {r['tau']:5.1f}: recall {r['recall']:.3f}  false-reject {r['false_reject']:.3f}")
print("\nsaved: w7_scores.csv, w7_ablation.json, w7_sweep.csv")
