# Brightness-Aware Classical-First Cascade for QR Code Decoding under Low Light

Code and data for the paper:

> N. Mahmoudian, T. P. Ping, C. S. See. *A Brightness-Aware Classical-First Cascade for Efficient QR Code Decoding under Low-Light Conditions.* Submitted to Electronic Letters on Computer Vision and Image Analysis (ELCVIA), 2026.

The system has two stages and runs on a CPU only, with no training.

1. **First stage (proposed pipeline).** The mean grey level μ of each frame selects exactly one processing path. The frame is then downscaled so that its longer side is 320 px and decoded once with `cv2.QRCodeDetector`.
2. **Second stage (cascade).** Only if the first stage returns nothing, the WeChat QR deep-learning reader is applied to the same 320-px frame.

| Mean grey level | Processing |
|---|---|
| μ > 100 | No enhancement |
| 40 < μ ≤ 100 | CLAHE (clip limit 2.0, 8 × 8 tiles) |
| μ ≤ 40 | Gamma (γ = 0.5) + CLAHE |

## Main results

All latencies were measured on an Intel Core i7-7500U laptop CPU with 12 GB RAM and no GPU. Latency depends on the CPU; on other processors the relative speed of WeChat QR can differ.

**Real captures (Dataset B, n = 300)**: 150 codes on a phone screen and 150 printed codes, under low (10–50 lux), medium (50–100 lux) and high (> 100 lux) ambient light.

| Method | Accuracy | Mean latency |
|---|---|---|
| OpenCV baseline | 99.0% (297/300) | 21.8 ms |
| **Proposed pipeline (v2)** | **100.0% (300/300)** | **14.1 ms** |
| WeChat QR (deep learning) | 100.0% (300/300) | 19.1 ms |

**QR-DN1.0 (Dataset C, n = 11,325)**, decode rate / mean latency: baseline 21.2% / 29.7 ms, proposed pipeline 20.9% / 24.4 ms, WeChat QR 54.4% / 163.2 ms. The dataset is available at https://data.mendeley.com/datasets/t2bdr663ms/2.

**Six-reader run on Datasets B and D** (one run, readers interleaved per image, three warm-up runs; accuracy / mean latency). Dataset D is the 179 QR test images of the ZXing library, which have ground-truth text and played no part in development.

| Method | D – ZXing (n = 179) | B1 screen (n = 150) | B2 printed (n = 150) | All (n = 479) |
|---|---|---|---|---|
| OpenCV baseline | 58.1% / 16.3 ms | 98.7% / 27.1 ms | 99.3% / 31.2 ms | 83.7% / 24.3 ms |
| Baseline + 320 px (control) | 50.3% / 12.5 ms | 98.0% / 15.4 ms | 100.0% / 18.2 ms | 80.8% / 15.2 ms |
| Proposed, no downscaling (control) | 55.9% / 15.5 ms | 99.3% / 27.9 ms | 99.3% / 30.4 ms | 83.1% / 24.0 ms |
| Proposed pipeline (v2) | 50.3% / 13.1 ms | 100.0% / 17.7 ms | 100.0% / 18.5 ms | 81.4% / 16.2 ms |
| WeChat QR | 86.6% / 20.3 ms | 100.0% / 23.2 ms | 100.0% / 25.0 ms | 95.0% / 22.7 ms |
| **Cascade (complete system)** | **86.0% / 25.8 ms** | **100.0% / 17.7 ms** | **100.0% / 18.5 ms** | **94.8% / 21.0 ms** |

## Repository structure

Everything is in the folder `qr-lowlight-routing_v3/`:

```
src/
  pipelines.py            the methods: baseline, proposed pipeline, WeChat QR, cascade
  evaluate_three_way.py   three-way evaluation on the screen-displayed codes (Group B1)
  evaluate_paper.py       three-way evaluation on the printed codes (Group B2)
  evaluate_cascade.py     six-reader evaluation on Datasets B and D (cascade and controls)
  evaluate_qrdn.py        three-way evaluation on QR-DN1.0 (Dataset C)
  capture_and_decode.py   live camera tool used to capture the images
  generate_qr.py          generates the QR codes
data/
  qr_codes/               the 150 generated QR codes (EVENT2026-0001 ... 0150)
  dataset_B1_screen/      150 captures of codes shown on a phone screen (low / medium / high)
  dataset_B2_printed/     150 captures of printed codes (low / medium / high)
  ground_truth_screen.csv     ground truth for B1 (filename, ground_truth)
  ground_truth_paper_ALL.csv  ground truth for B2 (filename, ground_truth)
  screen_dataset_ALL.csv      capture log for B1 (condition, timestamp, latency at capture)
  qr_metadata.csv             content of every generated code
  zxing_qr/               (not included) ZXing test images, see "Dataset D" below
results/
  paper/                  per-image results of the three methods on B2
  screen/                 per-image results of the three methods on B1
  qrdn/                   per-image results of the three methods on QR-DN1.0
  cascade/                per-image results and printed summary of the six-reader run
models/                   WeChat QR model files (third party, see models/SOURCE.md)
figures/                  figures used in the paper
```

The captures use the 50 codes EVENT2026-0101 to EVENT2026-0150, each captured once in each lighting condition.

## Installation

```bash
git clone https://github.com/negnegi/QRCODE_LOWLIGHT_RESEARCH.git
cd QRCODE_LOWLIGHT_RESEARCH/qr-lowlight-routing_v3
pip install -r requirements.txt
```

## Dataset D (ZXing test images)

The ZXing images are not redistributed here. Download folders `qrcode-1` to `qrcode-6` from the [ZXing repository](https://github.com/zxing/zxing) (Apache License 2.0) into `data/zxing_qr/`:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/zxing/zxing.git zxing_tmp
cd zxing_tmp
git sparse-checkout set core/src/test/resources/blackbox/qrcode-1 core/src/test/resources/blackbox/qrcode-2 core/src/test/resources/blackbox/qrcode-3 core/src/test/resources/blackbox/qrcode-4 core/src/test/resources/blackbox/qrcode-5 core/src/test/resources/blackbox/qrcode-6
cd ..
mkdir -p data/zxing_qr
cp -r zxing_tmp/core/src/test/resources/blackbox/qrcode-* data/zxing_qr/
```

Each image comes with a `.txt` file that holds its expected content.

## Reproducing the results

Run these from `qr-lowlight-routing_v3/`:

```bash
python src/evaluate_three_way.py   # Group B1, screen-displayed codes
python src/evaluate_paper.py       # Group B2, printed codes
python src/evaluate_cascade.py     # Datasets B and D: six readers, McNemar and cluster bootstrap
python src/evaluate_qrdn.py --data path/to/QR-DN1.0   # Dataset C (download from Mendeley Data)
```

Each script prints accuracy and latency and writes per-image results to `results/`. Running a script overwrites the stored results with latencies from your own machine. Outputs in which OpenCV returns Shift-JIS text with the wrong character set are counted as `charset`, not as correct.

## Data

- Illuminance was measured at the code surface with a lux-meter application on a mobile phone. For the screen group, the reading includes the light of the display.
- Images are PNG frames from the laptop's built-in camera, 640 × 480 px, with automatic exposure and no flash. The saved frames include the status text of the live preview in the top-left corner.

## Citation

If you use this code or data, please cite the paper (see `CITATION.cff`).

## License

- Code: MIT License (`qr-lowlight-routing_v3/LICENSE`)
- Captured images and CSV files in `data/`: CC BY 4.0 (`qr-lowlight-routing_v3/data/LICENSE`)
- `models/`: third-party files, see `qr-lowlight-routing_v3/models/SOURCE.md`
- ZXing test images: Apache License 2.0, not included in this repository
