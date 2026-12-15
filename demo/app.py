"""Interactive web demo for a custom-trained YOLOv5 object detector.

Run locally:
    pip install -r requirements.txt
    python app.py            # then open http://127.0.0.1:7860

Copy your trained weights to weights/best.pt (YOLOv5 saves them to
runs/train/exp*/weights/best.pt), or point the YOLO_WEIGHTS environment
variable at another file. Without them the app falls back to the pretrained
COCO model (yolov5s), so the interface still works while you set things up.

There are no threshold sliders: the confidence and NMS IoU thresholds are
chosen automatically for every image and webcam frame (see "Automatic
thresholds" below).
"""

from __future__ import annotations

import os
import time
from collections import Counter
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import torch
from torchvision.ops import batched_nms, box_iou

# ---------------------------------------------------------------------------
# Edit these to describe your project.
# ---------------------------------------------------------------------------
TITLE = "Real-time Object Detection with YOLOv5"
SUBTITLE = (
    "Upload an image or switch on your webcam. The model draws a box around "
    "every object it finds, with a label and a confidence score."
)
GITHUB_URL = "https://github.com/nabilkhancodex/yolov5-object-detection"  # shown in the header; "" hides it

APP_DIR = Path(__file__).resolve().parent
WEIGHTS = Path(os.getenv("YOLO_WEIGHTS", APP_DIR / "weights" / "best.pt"))
EXAMPLES_DIR = APP_DIR / "examples"  # optional: drop a few test images here
IMG_SIZE = int(os.getenv("YOLO_IMG_SIZE", "640"))  # use the --img value you trained with
TABLE_COLUMNS = ["object", "confidence", "box (x1, y1, x2, y2)"]

# ---------------------------------------------------------------------------
# Automatic thresholds. The model first returns every plausible box, then the
# app picks the confidence and NMS IoU thresholds for each image or frame.
# ---------------------------------------------------------------------------
CANDIDATE_CONF = 0.10             # every box at least this confident is a candidate...
CANDIDATE_IOU = 0.70              # ...after a lenient first NMS pass
CONF_RATIO = 0.4                  # confidence threshold = 40% of the best box's score,
CONF_MIN, CONF_MAX = 0.20, 0.35   # ...kept inside this band around YOLOv5's default of 0.25
NMS_IOU = 0.45                    # YOLOv5's default: boxes overlapping more than this are duplicates...
CLOSE_IOU, CLOSE_CONF = 0.60, 0.50  # ...unless the overlap is under 0.60 and the model is at least 50% sure
                                    # of the box (e.g. people standing close together)
TRACK_CONF = 0.15                 # webcam: a weaker box survives when it continues an object
TRACK_IOU = 0.50                  # ...from the previous frame (same class, at least this overlap)
TRACK_MAX_AGE = 1.0               # seconds before the previous frame is forgotten

HOW_IT_WORKS = """
1. **Pre-processing**: the image is resized and padded (letterboxed) to the training size, keeping its aspect ratio.
2. **One forward pass**: YOLOv5 ("You Only Look Once") looks at the whole image once and predicts candidate boxes at
   three scales, each with an objectness score and class probabilities. This single pass is what makes it fast enough for video.
3. **Filtering, tuned automatically for each image**:
   - **Confidence**: boxes the model is unsure about are dropped. The cut-off adapts to the image. In a clear photo,
     where the model is very sure of its best detection, it is stricter, to avoid false alarms. In a dark, blurry or
     difficult one it relaxes, so faint objects still appear. It always stays between 0.20 and 0.35, around
     YOLOv5's default of 0.25.
   - **Non-Max Suppression (NMS)** removes duplicate boxes on the same object. A box that overlaps a stronger one
     is normally a duplicate. But when the overlap is moderate and the model is confident about the box, it is kept
     as a separate object, so people standing close together are not merged into one box.
   - **Webcam**: an object found in the previous frame is kept even if its score dips for a moment, so boxes
     don't flicker on and off. (The ByteTrack tracker uses the same idea.)
4. **Evaluation**: the model was scored on a held-out validation set with **mean Average Precision (mAP)**, the area
   under each class's precision-recall curve, averaged over classes.

The speed shown under each result is the end-to-end time (pre-processing, inference and filtering) for that image.
"""


def load_model():
    """Load the custom weights if present, otherwise the pretrained COCO yolov5s."""
    if WEIGHTS.is_file():
        model = torch.hub.load(
            "ultralytics/yolov5", "custom", path=str(WEIGHTS), trust_repo=True, _verbose=False
        )
        source = f"custom-trained YOLOv5 (`{WEIGHTS.name}`)"
    else:
        print(f"[demo] {WEIGHTS} not found, so using the pretrained yolov5s (COCO) model instead.")
        model = torch.hub.load("ultralytics/yolov5", "yolov5s", trust_repo=True, _verbose=False)
        source = "pretrained `yolov5s` (COCO). Add `weights/best.pt` to use your own model"
    model.conf, model.iou = CANDIDATE_CONF, CANDIDATE_IOU
    return model, source


def device_label(model) -> str:
    device = next(model.parameters()).device
    return torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"


MODEL, MODEL_SOURCE = load_model()
DEVICE = device_label(MODEL)
CLASS_NAMES = list(MODEL.names.values()) if isinstance(MODEL.names, dict) else list(MODEL.names)
MODEL(np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8), size=IMG_SIZE)  # warm-up, so the first timing is honest


def choose_confidence(candidates: torch.Tensor) -> float:
    """Pick the confidence threshold for one image from its candidate boxes (rows: x1, y1, x2, y2, conf, class)."""
    if len(candidates) == 0:
        return CONF_MIN
    best = candidates[:, 4].max().item()
    return min(max(CONF_RATIO * best, CONF_MIN), CONF_MAX)


def remove_duplicates(boxes: torch.Tensor) -> torch.Tensor:
    """Non-Max Suppression that still separates objects standing close together.

    Standard NMS at NMS_IOU, plus any box that a looser NMS (CLOSE_IOU) keeps and the model is confident about.
    """
    args = (boxes[:, :4], boxes[:, 4], boxes[:, 5].long())
    strict = batched_nms(*args, NMS_IOU)
    close = batched_nms(*args, CLOSE_IOU)
    close = close[boxes[close, 4] >= CLOSE_CONF]
    keep = torch.unique(torch.cat([strict, close]))
    return boxes[keep[boxes[keep, 4].argsort(descending=True)]]


def select_boxes(candidates: torch.Tensor, conf: float, previous: torch.Tensor | None = None):
    """Apply the confidence threshold and remove duplicates.

    On video, a weaker box is also kept when it continues an object from the previous frame.
    """
    keep = candidates[:, 4] >= conf
    if previous is not None and len(previous) and len(candidates):
        weak = ~keep & (candidates[:, 4] >= TRACK_CONF)
        if weak.any():
            overlap = box_iou(candidates[:, :4], previous[:, :4])  # candidates x previous
            same_class = candidates[:, 5:6] == previous[:, 5]
            keep |= weak & ((overlap >= TRACK_IOU) & same_class).any(dim=1)
    boxes = candidates[keep]
    return remove_duplicates(boxes) if len(boxes) else boxes


def run_model(image, previous: torch.Tensor | None = None):
    """Detect objects in one RGB image; return YOLOv5 results holding only the kept boxes, and the time taken."""
    start = time.perf_counter()
    results = MODEL(image, size=IMG_SIZE)
    candidates = results.pred[0]
    conf = choose_confidence(candidates)
    if previous is not None:
        previous = previous.to(candidates.device)
    kept = select_boxes(candidates, conf, previous)
    seconds = time.perf_counter() - start
    # Rebuild the results with only the kept boxes, so YOLOv5's own drawing and table code can be reused.
    final = type(results)(results.ims, [kept], results.files, results.times, results.names, results.s)
    return final, seconds


def summarize(boxes: pd.DataFrame, seconds: float) -> str:
    timing = f"{seconds * 1000:.0f} ms on {DEVICE} (≈ {1 / seconds:.0f} FPS)"
    if boxes.empty:
        return f"**No objects found** · {timing}"
    counts = Counter(boxes["name"]).most_common()
    found = ", ".join(f"{n} × {name}" for name, n in counts)
    total = len(boxes)
    return f"**{total} object{'s' if total != 1 else ''}**: {found} · {timing}"


def to_table(boxes: pd.DataFrame) -> pd.DataFrame:
    corners = boxes[["xmin", "ymin", "xmax", "ymax"]].itertuples(index=False)
    return pd.DataFrame(
        {
            "object": boxes["name"],
            "confidence": boxes["confidence"].round(3),
            "box (x1, y1, x2, y2)": [f"{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}" for x1, y1, x2, y2 in corners],
        },
        columns=TABLE_COLUMNS,
    )


def detect_image(image):
    if image is None:
        return None, "", pd.DataFrame(columns=TABLE_COLUMNS)
    results, seconds = run_model(image)
    boxes = results.pandas().xyxy[0]
    return results.render()[0], summarize(boxes, seconds), to_table(boxes)


def detect_stream(frame, memory):
    """Webcam frames. `memory` holds this visitor's boxes from the previous frame."""
    if frame is None:
        return None, "", None
    previous = None
    if memory and time.monotonic() - memory["time"] <= TRACK_MAX_AGE:
        previous = torch.from_numpy(memory["boxes"])
    results, seconds = run_model(frame, previous)
    boxes = results.pandas().xyxy[0]
    memory = {"boxes": results.pred[0].cpu().numpy(), "time": time.monotonic()}
    return results.render()[0], summarize(boxes, seconds), memory


def model_info() -> str:
    shown = ", ".join(CLASS_NAMES[:12])
    if len(CLASS_NAMES) > 12:
        shown += f", … (+{len(CLASS_NAMES) - 12} more)"
    parts = [f"**Model:** {MODEL_SOURCE}", f"**Runs on:** {DEVICE}", f"**Detects:** {shown}"]
    if GITHUB_URL:
        parts.append(f"[Source code on GitHub]({GITHUB_URL})")
    return " · ".join(parts)


def example_images() -> list[list[str]]:
    if not EXAMPLES_DIR.is_dir():
        return []
    images = sorted(p for p in EXAMPLES_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    return [[str(p)] for p in images]


with gr.Blocks(title=TITLE) as demo:
    gr.Markdown(f"# {TITLE}\n{SUBTITLE}")
    gr.Markdown(model_info())

    with gr.Tab("Image"):
        with gr.Row():
            img_in = gr.Image(type="numpy", label="Input image", sources=["upload", "clipboard"])
            img_out = gr.Image(type="numpy", label="Detections", interactive=False)
        run_btn = gr.Button("Detect objects", variant="primary")
        img_summary = gr.Markdown()
        img_table = gr.Dataframe(headers=TABLE_COLUMNS, label="Detected objects", interactive=False)
        if examples := example_images():
            gr.Examples(examples, inputs=img_in, label="Try an example", cache_examples=False)

    with gr.Tab("Webcam"):
        with gr.Row():
            cam_in = gr.Image(type="numpy", label="Webcam", sources=["webcam"], streaming=True)
            cam_out = gr.Image(type="numpy", label="Live detections", interactive=False)
        cam_summary = gr.Markdown()
        cam_memory = gr.State(None)  # previous frame's boxes, kept separately for each visitor

    with gr.Accordion("How it works", open=False):
        gr.Markdown(HOW_IT_WORKS)

    gr.on(
        [run_btn.click, img_in.change],
        detect_image,
        inputs=img_in,
        outputs=[img_out, img_summary, img_table],
    )
    cam_in.stream(
        detect_stream,
        inputs=[cam_in, cam_memory],
        outputs=[cam_out, cam_summary, cam_memory],
        stream_every=0.1,
        concurrency_limit=1,
    )


if __name__ == "__main__":
    demo.queue().launch()
