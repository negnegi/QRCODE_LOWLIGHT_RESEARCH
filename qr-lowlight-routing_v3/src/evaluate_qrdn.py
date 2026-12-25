"""
evaluate_qrdn.py  --  run the three methods on the full QR-DN1.0 benchmark
(or on any folder of QR images).

Stand-alone version: put this file in any folder together with the four WeChat
model files (detect.prototxt, detect.caffemodel, sr.prototxt, sr.caffemodel),
then run:
    python src/evaluate_qrdn.py --data "path/to/QR-DN1.0"
Results are written to qrdn_three_way.csv next to this file (the published copy is in results/qrdn/).

Optional:
    --gt file.csv     CSV with columns filename,ground_truth (if you have one)
    --limit 200       only test the first N images (quick trial run)
    --out my_results.csv

What it reports, per top-level sub-folder and in total:
  * decode rate      = images with a non-empty result
                       (= accuracy when no ground-truth file is given)
  * accuracy / wrong = only when --gt is given
  * latency          = mean, median, 95th percentile and maximum (ms)
  * routing          = how many images went to each path of the proposed method
  * McNemar exact test, proposed vs baseline and proposed vs WeChat QR
It also lists every distinct decoded text, so you can check that only the
known QR contents appear (a wrong decode would show up as an unexpected text).
"""
import argparse
import csv
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from math import comb

import cv2
import numpy as np

# ---------------- the three methods (identical to pipelines.py) ----------------
import cv2
import time

# ---- validated v2 constants ----
GAMMA = 0.5
GAMMA_TABLE = np.array([((i / 255.0) ** GAMMA) * 255 for i in range(256)]).astype("uint8")
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
DOWNSCALE = 320
DETECTOR = cv2.QRCodeDetector()


def _downscale(img, target=DOWNSCALE):
    h, w = img.shape[:2]
    m = max(h, w)
    if m > target:
        s = target / m
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


# ---------- Method 1: OpenCV baseline (standard pipeline) ----------
def detect_baseline(img):
    """Returns (decoded_text, latency_ms). '' means no decode."""
    t0 = time.perf_counter()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    data, _, _ = DETECTOR.detectAndDecode(gray)
    lat = (time.perf_counter() - t0) * 1000.0
    return data, lat


# ---------- Method 2: Proposed pipeline (validated Smart v2) ----------
def detect_proposed(img):
    """Returns (decoded_text, latency_ms). End-to-end timing.
    Faithful reproduction of the validated Phase-1 v2 pipeline."""
    t0 = time.perf_counter()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean = float(np.mean(gray))                        # Strategy 1: routing

    if mean > 100:
        proc = img                                     # raw path (original image)
    elif mean > 40:
        proc = cv2.cvtColor(CLAHE.apply(gray), cv2.COLOR_GRAY2BGR)      # CLAHE path
    else:
        corrected = cv2.LUT(gray, GAMMA_TABLE)         # gamma(0.5) + CLAHE path
        proc = cv2.cvtColor(CLAHE.apply(corrected), cv2.COLOR_GRAY2BGR)

    proc = _downscale(proc)                            # Strategy 2: 320 px
    data, _, _ = DETECTOR.detectAndDecode(proc)        # single decode
    lat = (time.perf_counter() - t0) * 1000.0
    return data, lat


# ---------- Method 3: WeChat QR (deep-learning reference) ----------
def load_wechat():
    """Load WeChat model files if present, else return None.
    The 4 files are expected in the repository's models/ folder. They come from
    https://github.com/WeChatCV/opencv_3rdparty/tree/wechat_qrcode
    (detect.prototxt, detect.caffemodel, sr.prototxt, sr.caffemodel)."""
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    names = ("detect.prototxt", "detect.caffemodel", "sr.prototxt", "sr.caffemodel")
    candidates = [tuple(os.path.join(d, f) for f in names)
                  for d in (here, os.path.join(here, "models"), os.getcwd())]
    for d, dc, s, sc in candidates:
        if all(os.path.exists(f) for f in (d, dc, s, sc)):
            try:
                return cv2.wechat_qrcode_WeChatQRCode(d, dc, s, sc)
            except Exception as e:
                print("WeChat load error:", e)
                return None
    print("WeChat model files not found - WeChat column will be N/A.")
    return None


def detect_wechat(detector, img):
    """Returns (decoded_text or None, latency_ms). None = model not loaded."""
    if detector is None:
        return None, 0.0
    t0 = time.perf_counter()
    res, _ = detector.detectAndDecode(img)
    lat = (time.perf_counter() - t0) * 1000.0
    return (res[0] if res else ""), lat

# --------------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def route_of(img):
    m = float(np.mean(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)))
    return m, ("raw" if m > 100 else "clahe" if m > 40 else "gamma+clahe")


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)


def lat_stats(v):
    v = sorted(v)
    return (statistics.mean(v), statistics.median(v),
            float(np.percentile(v, 95)), v[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder that contains the images")
    ap.add_argument("--gt", default=None, help="optional CSV: filename,ground_truth")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "qrdn_three_way.csv"))
    a = ap.parse_args()

    paths = []
    for dp, _, files in os.walk(a.data):
        for f in sorted(files):
            if f.lower().endswith(EXTS):
                paths.append(os.path.join(dp, f))
    paths.sort()
    if a.limit:
        paths = paths[:a.limit]
    if not paths:
        print("No images found under", a.data)
        return
    print(f"Found {len(paths)} images.")

    gt = {}
    if a.gt:
        with open(a.gt, newline="", encoding="utf-8") as f:
            gt = {r["filename"]: r["ground_truth"] for r in csv.DictReader(f)}

    wechat = load_wechat()
    if wechat is None:
        print("WeChat model files not found next to this script - WeChat column will be skipped.")

    # warm-up so the first timings are not inflated
    warm = cv2.imread(paths[0])
    for _ in range(3):
        detect_baseline(warm); detect_proposed(warm)
        if wechat is not None:
            detect_wechat(wechat, warm)

    rows = []
    t_start = time.time()
    for i, p in enumerate(paths, 1):
        img = cv2.imread(p)
        if img is None:
            continue
        group = os.path.relpath(p, a.data).split(os.sep)[0]
        if group == os.path.basename(p):
            group = "(root)"
        mu, route = route_of(img)
        b_txt, b_lat = detect_baseline(img)
        p_txt, p_lat = detect_proposed(img)
        w_txt, w_lat = detect_wechat(wechat, img) if wechat is not None else (None, None)
        rows.append({"file": os.path.relpath(p, a.data), "group": group,
                     "height": img.shape[0], "width": img.shape[1],
                     "mean_grey": round(mu, 1), "route": route,
                     "baseline_text": b_txt, "baseline_ms": round(b_lat, 3),
                     "proposed_text": p_txt, "proposed_ms": round(p_lat, 3),
                     "wechat_text": w_txt if w_txt is not None else "",
                     "wechat_ms": round(w_lat, 3) if w_lat is not None else ""})
        if i % 250 == 0 or i == len(paths):
            el = time.time() - t_start
            print(f"  {i}/{len(paths)} images  ({el/60:.1f} min, about "
                  f"{el/i*(len(paths)-i)/60:.1f} min left)")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    methods = ["baseline", "proposed"] + (["wechat"] if wechat is not None else [])

    def ok(r, m):
        t = r[m + "_text"]
        if not t:
            return False
        name = os.path.basename(r["file"])
        return (t == gt[name]) if name in gt else True

    groups = sorted({r["group"] for r in rows}) + ["TOTAL"]
    label = "Accuracy" if gt else "Decode rate"
    print(f"\n{label} (%) and mean latency (ms)")
    print(f"{'Group':<28}{'N':>6}" + "".join(f"{m+' %':>12}{m+' ms':>12}" for m in methods))
    for g in groups:
        r = rows if g == "TOTAL" else [x for x in rows if x["group"] == g]
        line = f"{g[:27]:<28}{len(r):>6}"
        for m in methods:
            acc = 100 * sum(ok(x, m) for x in r) / len(r)
            lat = statistics.mean(x[m + "_ms"] for x in r)
            line += f"{acc:>12.1f}{lat:>12.1f}"
        print(line)

    print("\nLatency over all images (ms): mean / median / p95 / max")
    for m in methods:
        mn, md, p95, mx = lat_stats([x[m + "_ms"] for x in rows])
        print(f"  {m:<9} {mn:7.1f} {md:7.1f} {p95:7.1f} {mx:7.1f}")

    print("\nRouting of the proposed method:", dict(Counter(x["route"] for x in rows)))
    by = defaultdict(Counter)
    for x in rows:
        by[x["group"]][x["route"]] += 1
    for g in sorted(by):
        print(f"  {g[:27]:<28}{dict(by[g])}")

    print("\nMcNemar exact test (b = only first method correct, c = only second):")
    pairs = [("proposed", "baseline")] + ([("proposed", "wechat")] if wechat is not None else [])
    for m1, m2 in pairs:
        b = sum(ok(x, m1) and not ok(x, m2) for x in rows)
        c = sum(ok(x, m2) and not ok(x, m1) for x in rows)
        print(f"  {m1} vs {m2}: b = {b}, c = {c}, p = {mcnemar_exact(b, c):.4g}")

    print("\nDistinct decoded texts (check that they are all real QR contents):")
    for m in methods:
        cnt = Counter(x[m + "_text"] for x in rows if x[m + "_text"])
        print(f"  {m}: {len(cnt)} distinct texts")
        for t, n in cnt.most_common(25):
            print(f"      {n:6d}  {t[:70]!r}")

    print(f"\nPer-image results saved to {a.out}")


if __name__ == "__main__":
    main()
