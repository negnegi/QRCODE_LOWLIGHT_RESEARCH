"""
evaluate_cascade.py  --  six-reader comparison used in Section 5.6 of the paper

Compares six readers on datasets that have ground-truth TEXT:
  baseline      standard OpenCV reader, full resolution
  baseline_320  standard OpenCV reader after downscaling to 320 px  (resize-only control)
  proposed_full proposed routing + enhancement, NO downscaling       (enhancement-only control)
  proposed      proposed pipeline v2 (routing + enhancement + 320 px)
  wechat        WeChat QR (deep learning, 4 model files)
  cascade       proposed v2; only if it returns nothing, WeChat QR on the same 320-px frame

New in version 2
  * the two control readers above, to separate the effect of downscaling and enhancement
  * Shift-JIS text that OpenCV returns with the wrong character set is counted as
    "charset" (payload read correctly, text shown with wrong encoding), not as "wrong"
  * a code_id column, and a cluster bootstrap by code for the main comparisons
  * everything printed on screen is also saved to results/cascade/cascade_output.txt
  * results saved to results/cascade/cascade_results.csv and, if openpyxl is installed,
    to results/cascade/cascade_results.xlsx (sheet "per_image" and sheet "summary")

Usage (from the repository root; all paths below are the defaults):
  python src/evaluate_cascade.py
  python src/evaluate_cascade.py --zxing data/zxing_qr --screen data/dataset_B1_screen
         --screen-gt data/ground_truth_screen.csv --printed data/dataset_B2_printed
         --printed-gt data/ground_truth_paper_ALL.csv

The ZXing images are not stored in this repository; see README.md for how to download
them into data/zxing_qr. If that folder is missing, Dataset D is skipped.
"""
import argparse, csv, os, platform, random, statistics, sys, time
from collections import defaultdict
from math import comb
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(ROOT, "results", "cascade")
sys.path.insert(0, HERE)
from pipelines import GAMMA_TABLE, CLAHE, DETECTOR, _downscale, load_wechat

IMG = (".png", ".jpg", ".jpeg", ".gif", ".bmp")
ENC_ERR = "<<decoder error>>"
ENC_COUNT = defaultdict(int)
METHODS = ["baseline", "baseline_320", "proposed_full", "proposed", "wechat", "cascade"]
SHORT = {"baseline": "base", "baseline_320": "base320", "proposed_full": "propFull", "proposed": "prop",
         "wechat": "wechat", "cascade": "cascade"}


# ---------------- output to screen and to output2.txt ----------------
class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8"); self.o = sys.stdout
    def write(self, s):
        self.o.write(s); self.f.write(s)
    def flush(self):
        self.o.flush(); self.f.flush()


def read_image(p):
    im = cv2.imread(p)
    if im is None:                       # e.g. GIF files
        cap = cv2.VideoCapture(p); ok, im = cap.read(); cap.release()
        if not ok: return None
    return im


def timed(fn, name):
    t0 = time.perf_counter()
    try:
        t = fn()
    except (UnicodeDecodeError, cv2.error):
        ENC_COUNT[name] += 1; t = ENC_ERR
    return t, (time.perf_counter() - t0) * 1000.0


def enhance(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); m = float(np.mean(gray))
    if m > 100: return img, m, "none"
    if m > 40: return cv2.cvtColor(CLAHE.apply(gray), cv2.COLOR_GRAY2BGR), m, "clahe"
    return cv2.cvtColor(CLAHE.apply(cv2.LUT(gray, GAMMA_TABLE)), cv2.COLOR_GRAY2BGR), m, "gamma_clahe"


def r_baseline(img):
    return timed(lambda: DETECTOR.detectAndDecode(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))[0], "baseline")


def r_baseline_320(img):
    return timed(lambda: DETECTOR.detectAndDecode(_downscale(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)))[0], "baseline_320")


def r_proposed_full(img):
    return timed(lambda: DETECTOR.detectAndDecode(enhance(img)[0])[0], "proposed_full")


def r_proposed(img):
    box = {}
    def f():
        proc, m, path = enhance(img); small = _downscale(proc)
        box.update(small=small, mean=m, path=path)
        return DETECTOR.detectAndDecode(small)[0]
    t, ms = timed(f, "proposed")
    if "small" not in box:
        proc, m, path = enhance(img); box.update(small=_downscale(proc), mean=m, path=path)
    return t, ms, box


def r_wechat(det, img, name="wechat"):
    def f():
        res, _ = det.detectAndDecode(img); return res[0] if res else ""
    return timed(f, name)


def norm(s):
    return s.replace("\r\n", "\n").rstrip() if s else ""


def outcome(t, truth):
    if t == ENC_ERR: return "enc_error"
    if not t: return "miss"
    T = norm(truth)
    if norm(t) == T: return "correct"
    try:                                   # OpenCV returns Shift-JIS bytes as Latin-1 text
        if norm(t.encode("latin-1").decode("shift_jis")) == T: return "charset"
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    return "wrong"


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def cluster_bootstrap(rows, m1, m2, reps=2000, seed=1):
    """95% CI of accuracy difference (m1 - m2, percentage points), resampling whole codes."""
    by = defaultdict(list)
    for r in rows: by[r["code_id"]].append(r)
    keys = list(by); rng = random.Random(seed); diffs = []
    for _ in range(reps):
        s = [x for k in (rng.choice(keys) for _ in keys) for x in by[k]]
        diffs.append(100 * (sum(x[m1] == "correct" for x in s) - sum(x[m2] == "correct" for x in s)) / len(s))
    diffs.sort()
    return diffs[int(0.025 * reps)], diffs[int(0.975 * reps) - 1]


def collect(a):
    items = []   # (dataset, group, path, truth, code_id)
    if a.zxing:
        for dp, _, fs in os.walk(a.zxing, followlinks=True):
            for f in sorted(fs):
                if f.lower().endswith(IMG):
                    t = os.path.join(dp, os.path.splitext(f)[0] + ".txt")
                    if os.path.exists(t):
                        truth = open(t, encoding="utf-8", errors="replace").read()
                        items.append(("ZXing", os.path.basename(dp), os.path.join(dp, f), truth, "zx:" + norm(truth)))
    for name, folder, gtp in (("Screen", a.screen, a.screen_gt), ("Printed", a.printed, a.printed_gt)):
        if folder and gtp:
            gt = {r["filename"]: r["ground_truth"] for r in csv.DictReader(open(gtp, encoding="utf-8"))}
            for c in ("low", "medium", "high"):
                d = os.path.join(folder, c)
                for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
                    if f.lower().endswith(IMG) and f in gt:
                        items.append((name, c, os.path.join(d, f), gt[f], gt[f]))
    return items


def main():
    ap = argparse.ArgumentParser()
    D = lambda *p: os.path.join(ROOT, "data", *p)
    ap.add_argument("--zxing", default=D("zxing_qr"))
    ap.add_argument("--screen", default=D("dataset_B1_screen"))
    ap.add_argument("--screen-gt", default=D("ground_truth_screen.csv"))
    ap.add_argument("--printed", default=D("dataset_B2_printed"))
    ap.add_argument("--printed-gt", default=D("ground_truth_paper_ALL.csv"))
    ap.add_argument("--out", default=os.path.join(OUT, "cascade_results.csv"))
    a = ap.parse_args()
    if a.zxing and not os.path.isdir(a.zxing):
        a.zxing = None
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    sys.stdout = Tee(os.path.join(os.path.dirname(os.path.abspath(a.out)), "cascade_output.txt"))

    print(f"evaluate_cascade.py | OpenCV {cv2.__version__} | Python {platform.python_version()} | "
          f"{platform.processor() or platform.machine()} | {platform.system()} {platform.release()}")
    det = load_wechat()
    if det is None: print("WeChat model files not found in models/."); return
    if not a.zxing: print("data/zxing_qr not found - Dataset D (ZXing) skipped; see README.md.")
    items = collect(a); print(f"Testing {len(items)} images ...")
    if not items: return
    warm = read_image(items[0][2])
    for _ in range(3):
        r_baseline(warm); r_baseline_320(warm); r_proposed_full(warm); r_proposed(warm); r_wechat(det, warm)

    rows = []
    for k, (ds, grp, p, truth, cid) in enumerate(items, 1):
        img = read_image(p)
        if img is None: continue
        res = {}
        res["baseline"] = r_baseline(img)
        res["baseline_320"] = r_baseline_320(img)
        res["proposed_full"] = r_proposed_full(img)
        p_t, p_ms, box = r_proposed(img); res["proposed"] = (p_t, p_ms)
        res["wechat"] = r_wechat(det, img)
        if p_t and p_t != ENC_ERR:
            res["cascade"] = (p_t, p_ms); fb = False
        else:
            w2, w2_ms = r_wechat(det, box["small"], "cascade"); res["cascade"] = (w2, p_ms + w2_ms); fb = True
        h, w = img.shape[:2]
        row = {"dataset": ds, "group": grp, "file": os.path.basename(p), "code_id": cid,
               "width": w, "height": h, "mean_grey": round(box["mean"], 1), "route": box["path"], "fallback": fb}
        for m in METHODS:
            row[m] = outcome(res[m][0], truth); row[m + "_ms"] = round(res[m][1], 3)
        rows.append(row)
        if k % 100 == 0: print(f"  ... {k} images done", flush=True)

    # ---------------- summary ----------------
    summary = []
    def block(title, rr):
        n = len(rr)
        rec = {"dataset / group": title, "N": n}
        line = f"{title[:24]:<25}{n:>5}"
        for m in METHODS:
            acc = 100 * sum(x[m] == "correct" for x in rr) / n; ms = statistics.mean(x[m + "_ms"] for x in rr)
            rec[m + " %"] = round(acc, 1); rec[m + " ms"] = round(ms, 1)
            line += f"{acc:>8.1f}{ms:>7.1f}"
        fb = 100 * sum(x["fallback"] for x in rr) / n; rec["fallback %"] = round(fb, 1)
        print(line + f"{fb:>8.1f}"); summary.append(rec)

    print("\nAccuracy (%) and mean latency (ms) per group")
    print("base = baseline, base320 = baseline + 320 px, propFull = proposed without downscaling, prop = proposed v2")
    print(f"{'Dataset / group':<25}{'N':>5}" + "".join(f"{SHORT[m]+'%':>8}{'ms':>7}" for m in METHODS) + f"{'fallbk%':>8}")
    by = defaultdict(list)
    for r in rows: by[(r["dataset"], r["group"])].append(r)
    for ds in ("ZXing", "Screen", "Printed"):
        for k in sorted(k for k in by if k[0] == ds): block(f"{ds} / {k[1]}", by[k])
        sub = [r for r in rows if r["dataset"] == ds]
        if sub: block(f"{ds} TOTAL", sub); print()
    block("ALL DATASETS", rows)

    print("\nOutcome counts (correct / charset / wrong / miss / enc_error):")
    for m in METHODS:
        c = defaultdict(int)
        for x in rows: c[x[m]] += 1
        print(f"  {m:<14}" + " / ".join(str(c[o]) for o in ("correct", "charset", "wrong", "miss", "enc_error")))

    print("\nLatency over all images (ms): mean / median / p95 / max")
    for m in METHODS:
        v = sorted(x[m + "_ms"] for x in rows)
        print(f"  {m:<14}{statistics.mean(v):8.1f}{statistics.median(v):8.1f}{np.percentile(v, 95):8.1f}{v[-1]:9.1f}")

    print("\nRouting path taken by the proposed pipeline:")
    for ds in ("ZXing", "Screen", "Printed"):
        sub = [r for r in rows if r["dataset"] == ds]
        if sub:
            c = defaultdict(int)
            for x in sub: c[x["route"]] += 1
            print(f"  {ds:<8} none {c['none']}, clahe {c['clahe']}, gamma_clahe {c['gamma_clahe']}")

    pairs = (("proposed", "baseline"), ("baseline_320", "baseline"), ("proposed", "baseline_320"),
             ("proposed_full", "baseline"), ("cascade", "wechat"), ("cascade", "proposed"), ("wechat", "proposed"))
    print("\nMcNemar exact test per dataset (b = only first correct, c = only second correct)")
    print("and 95% cluster-bootstrap CI of the accuracy difference, resampling whole codes:")
    for ds in ("ZXing", "Screen", "Printed", "ALL"):
        sub = rows if ds == "ALL" else [r for r in rows if r["dataset"] == ds]
        if not sub: continue
        print(f"  [{ds}]  n = {len(sub)} images, {len({r['code_id'] for r in sub})} codes")
        for m1, m2 in pairs:
            b = sum(x[m1] == "correct" and x[m2] != "correct" for x in sub)
            c = sum(x[m2] == "correct" and x[m1] != "correct" for x in sub)
            lo, hi = cluster_bootstrap(sub, m1, m2)
            print(f"    {m1:>13} vs {m2:<13} b = {b:>3}, c = {c:>3}, p = {mcnemar(b, c):.4g}, "
                  f"diff CI [{lo:+.1f}, {hi:+.1f}] pp")

    if ENC_COUNT: print("\nDecoder errors:", dict(ENC_COUNT))

    with open(a.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"\nPer-image results saved to {a.out}")
    try:
        from openpyxl import Workbook
        from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
        def clean(v):
            return ILLEGAL_CHARACTERS_RE.sub("", v) if isinstance(v, str) else v
        wb = Workbook(); ws = wb.active; ws.title = "per_image"
        ws.append(list(rows[0].keys()))
        for r in rows: ws.append([clean(v) for v in r.values()])
        ws2 = wb.create_sheet("summary"); ws2.append(list(summary[0].keys()))
        for r in summary: ws2.append(list(r.values()))
        xl = os.path.splitext(a.out)[0] + ".xlsx"; wb.save(xl); print(f"Excel file saved to {xl}")
    except ImportError:
        print("openpyxl not installed - Excel file skipped (pip install openpyxl). The CSV opens in Excel too.")
    print(f"Screen output saved to {os.path.join(os.path.dirname(os.path.abspath(a.out)), 'cascade_output.txt')}")


if __name__ == "__main__":
    main()
