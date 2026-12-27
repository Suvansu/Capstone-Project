# Weapon Detection with YOLO11, in the Browser

**[Live demo](https://andrewmanteza.github.io/Capstone-Project-YOLO-V8/)**: upload an image, or click a sample. The model runs in your browser, so no image leaves your machine.

![Sample detections: two pistols found, the gun-free image left clear](results/plots/sample_detections.jpg)

A gun detector built for an AI/ML capstone at Lambton College. I fine-tuned a YOLO11s model on labelled gun images, exported it to ONNX and serve it from a static page with ONNX Runtime Web. There's no backend.

## Results

Measured on a validation set the model never saw during training: 67 gun images, plus 67 everyday photos with no gun, to count false alarms. To reproduce, run [`evaluate.py`](evaluate.py). Full output: [`results/metrics.json`](results/metrics.json).

**Whole images, at the demo's alert threshold (confidence 0.45):**

| Measure | Result |
|---|---|
| Guns caught (recall) | **57 of 67 (85%)** |
| False alarms on gun-free photos | **3 of 67 (4.5%)** |
| Alerts that were real (precision) | 95% |
| Accuracy | 90% |

**Boxes (standard detection metrics):**

| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0.80 | 0.91 | 0.92 | 0.45 |

**What this means:**
- **Finding guns works well.** mAP50 of 0.92 means the model finds the gun almost every time.
- **Box placement is rougher.** mAP50-95 of 0.45 means its boxes are often loose or offset.
- **Misses are the bigger problem for an alerting system.** About 1 in 7 guns goes undetected at this threshold. Lowering the threshold in the demo's settings catches more guns but raises more false alarms.

The training curves, PR curve and confusion matrix are in [`results/plots/`](results/plots/).

## How it works

```mermaid
flowchart LR
    A[Guns-Dataset<br/>333 labelled images] --> B[Convert labels<br/>to YOLO format]
    B --> C[Split by image<br/>train / val]
    C --> D[Augment train only<br/>flip, bright, dark, noise]
    D --> E[Fine-tune YOLO11s<br/>75 epochs, RTX 4050]
    E --> F[Export to ONNX]
    F --> G[Static page<br/>ONNX Runtime Web]
```

- **Data:** [Guns-Dataset](https://github.com/SasankYadati/Guns-Dataset) (one class, `gun`). Its labels come in a custom format; the notebook converts them to YOLO's format.
- **No leakage:**
  - The split is made before augmenting, so no validation image (or any copy of it) appears in training.
  - Each of the 266 training images is used 5 times: the original plus 4 augmented copies (flipped, brighter, darker, noisy).
- **Training:**
  - Starts from the COCO-pretrained `yolo11s.pt`.
  - Settings: 640 px images, batch 8, SGD at lr 0.001, 75 epochs. The best weights are from epoch 13.
  - Ran on a laptop RTX 4050.
- **Demo:** [`index.html`](index.html) + [`app.js`](app.js) do everything in the browser:
  - letterbox the image to 640×640
  - run the ONNX model
  - decode the output and apply non-max suppression
  - draw the boxes

  On a laptop CPU it takes about a second, and the page shows the time.

## Run it yourself

**Demo only** (no Python needed):

```bash
python -m http.server 8000
# open http://localhost:8000
```

**Train and evaluate:**

```bash
pip install -r requirements.txt          # install the CUDA build of PyTorch first for GPU training
# download the Guns-Dataset into archive/, then run notebooks/gun_detector.ipynb
python evaluate.py                        # metrics on the held-out validation set
yolo export model=runs/detect/<run>/weights/best.pt format=onnx imgsz=640
```

## Repository layout

```
index.html, app.js            browser demo (ONNX Runtime Web)
model/                        exported ONNX model used by the demo
samples/                      sample images for the demo
notebooks/gun_detector.ipynb  data prep, augmentation and training
evaluate.py                   evaluation on the held-out set
results/                      metrics.json, training log and plots
```

## Limitations and next steps

- **Small dataset.** Only 266 training images, mostly clear, well-lit photos of handguns. The model hasn't been tested on CCTV footage, low light, long guns or partly hidden weapons, which is where a real system would need to work.
- **Some false alarms.** The 3 false alarms were a red canoe, a dark figure in a forest and a bus at night: none look much like a gun. Hard-negative mining (training on more varied gun-free images) would help.
- **Next steps:**
  - train on CCTV-style footage, with whole scenes held out for testing
  - run on video frames in the browser
  - tune the threshold for the recall a security operator needs

## Credits

This project started as a group capstone for the Artificial Intelligence and Machine Learning program at Lambton College. It's forked from [Suvansu/Capstone-Project](https://github.com/Suvansu/Capstone-Project). The dataset is by [Sasank Yadati](https://github.com/SasankYadati/Guns-Dataset) (GPL-3.0). Model training uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics).
