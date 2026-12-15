<!-- Every placeholder in this file contains "TODO": search for it and fill in your real values. -->

# Real-time Object Detection with YOLOv5

Detects **TODO: what it detects, e.g. "safety helmets and vests on construction sites"** in images and live video.
The model was trained on a custom dataset of **TODO: N** hand-labelled images and reaches
**TODO: 0.XX mAP@0.5** at **TODO: XX FPS** on **TODO: hardware, e.g. RTX 3060 Laptop GPU**.

**[▶ Try the live demo](TODO: Hugging Face Space URL)** · [Results](#results) · [How it works](#how-it-works) · [Run it yourself](#run-it-yourself)

![Example detections](assets/detections.gif)
<!-- TODO: record a short GIF or screenshot of the demo and save it as assets/detections.gif -->

---

## Why this project

TODO: 2–3 sentences on the problem. Who would use this, and why does detecting these objects automatically matter?
Example: *"Checking whether workers wear helmets is done by eye today. A camera that flags missing PPE in real
time could prevent injuries without a person watching every feed."*

## Results

Evaluated on a held-out validation set of **TODO: N** images that the model never saw during training.

| Model   | Input size | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | Speed (end-to-end) |
|---------|-----------:|--------:|-------------:|----------:|-------:|-------------------:|
| YOLOv5s | 640        | TODO    | TODO         | TODO      | TODO   | TODO ms (TODO FPS) on TODO |

<details>
<summary>Per-class results</summary>

| Class | Images | Instances | AP@0.5 | AP@0.5:0.95 |
|-------|-------:|----------:|-------:|------------:|
| TODO  | TODO   | TODO      | TODO   | TODO        |

</details>

| Precision-recall curve | Confusion matrix |
|---|---|
| ![PR curve](assets/PR_curve.png) | ![Confusion matrix](assets/confusion_matrix.png) |

<!-- YOLOv5 generates these for you in runs/train/exp*/ (PR_curve.png, confusion_matrix.png, results.png).
     Copy them into assets/. The per-class table is printed by val.py. -->

**What the numbers mean**
- **mAP@0.5**: a prediction counts as correct when its box overlaps the true box by at least 50% (IoU ≥ 0.5).
  AP is the area under the precision-recall curve for one class; mAP averages it over all classes.
- **mAP@0.5:0.95**: the same metric averaged over stricter IoU thresholds from 0.5 to 0.95, so it rewards tighter boxes.

## Dataset

| | |
|---|---|
| Source | TODO: where the images came from (own photos, Roboflow Universe, Kaggle, …) |
| Classes | TODO: list them |
| Images | TODO: total (train / val / test split, e.g. 70 / 20 / 10) |
| Labelling | TODO: tool used (LabelImg, Roboflow, CVAT) and how many boxes you drew |
| Augmentation | YOLOv5 defaults (mosaic, HSV colour shifts, flips, scaling), plus TODO: anything you added |

## How it works

```mermaid
flowchart LR
    A[Raw images] --> B[Labelling<br/>bounding boxes]
    B --> C[Pre-processing<br/>resize + augment]
    C --> D[Train YOLOv5s<br/>transfer learning from COCO]
    D --> E[Evaluate<br/>mAP, PR curve]
    E --> F[Deploy<br/>Gradio web demo]
```

1. **Labelling**: each object is marked with a bounding box and class, saved in YOLO format
   (`class x_center y_center width height`, normalised to 0–1).
2. **Transfer learning**: training starts from `yolov5s.pt`, pretrained on the 80-class COCO dataset, so the model
   already knows general shapes and edges and needs far fewer images to learn the new classes.
3. **Detection**: YOLO is a *single-stage* detector. It predicts boxes and classes for the whole image in one forward
   pass at three scales, which makes it much faster than two-stage detectors like Faster R-CNN.
4. **Post-processing**: low-confidence boxes are dropped, and **Non-Max Suppression** removes duplicate boxes on the
   same object.

## Challenges and what I learned

<!-- This section is what interviewers read most closely. Be specific and honest. -->
- **TODO: a real problem you hit.** Example: *"The model missed small objects in the distance. Training at
  `--img 1280` raised recall for that class from X to Y."*
- **TODO: another one.** Example: *"One class had 5× fewer examples than the others. I collected N more images for it,
  and its AP went from X to Y."*
- **TODO: a false-positive pattern you found and how you handled it.**

## Run it yourself

### 1. Try the demo locally

```bash
git clone https://github.com/nabilkhancodex/yolov5-object-detection.git
cd yolov5-object-detection/demo
pip install -r requirements.txt
python app.py        # opens http://127.0.0.1:7860
```

The demo loads `demo/weights/best.pt`. Without that file it falls back to the pretrained COCO model.

### 2. Train your own model

Training uses the official [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5) repository:

```bash
git clone https://github.com/ultralytics/yolov5
cd yolov5
pip install -r requirements.txt

# Train (data/custom.yaml lists your image folders and class names)
python train.py --img 640 --batch 16 --epochs TODO --data data/custom.yaml --weights yolov5s.pt

# Evaluate on the validation set: prints mAP, precision and recall per class
python val.py --weights runs/train/exp/weights/best.pt --data data/custom.yaml --img 640

# Run on a webcam (0), a video file or a folder of images
python detect.py --weights runs/train/exp/weights/best.pt --source 0
```

<details>
<summary>Example <code>data/custom.yaml</code></summary>

```yaml
path: ../datasets/TODO-dataset-name
train: images/train
val: images/val
names:
  0: TODO-class-1
  1: TODO-class-2
```

</details>

## Future work

- [ ] Compare against a newer Ultralytics model (YOLOv8 / YOLO11) on the same data: accuracy vs. speed
- [ ] Export to ONNX / TensorRT and measure the speed-up
- [ ] Add object tracking (e.g. ByteTrack) to count objects across video frames
- [ ] TODO: anything specific to your use case

## Tech stack

Python · PyTorch · YOLOv5 · OpenCV · Gradio · TODO: labelling tool

## Acknowledgements

Built on [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5), which is licensed under AGPL-3.0.
