---
title: YOLOv5 Object Detection
emoji: 🎯
colorFrom: indigo
colorTo: yellow
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: agpl-3.0
short_description: Real-time object detection with a custom YOLOv5 model
---

# YOLOv5 object detection: live demo

Interactive demo of a custom-trained YOLOv5 detector. Upload an image or use your webcam. The confidence and NMS
thresholds are tuned automatically for each image and video frame.

Source code, training details and evaluation results: <https://github.com/nabilkhancodex/yolov5-object-detection>

## Run locally

```bash
pip install -r requirements.txt
python app.py   # http://127.0.0.1:7860
```

Copy your trained weights (`runs/train/exp*/weights/best.pt`) to `weights/best.pt`. Without them the app uses
the pretrained COCO `yolov5s` model. If you trained at a size other than 640, set `YOLO_IMG_SIZE`.

## Deploy to Hugging Face Spaces (free)

1. Create a Space at <https://huggingface.co/new-space>, choose the **Gradio** SDK and the free CPU hardware.
2. Upload everything in this folder (`app.py`, `requirements.txt`, `packages.txt`, this `README.md`), plus
   `weights/best.pt` and, optionally, a few test images in `examples/`.
   Uploading through the website handles large files such as `best.pt` automatically.
3. The Space builds and starts on its own; watch the **Logs** tab. The first start takes a few minutes while it
   installs PyTorch and downloads the YOLOv5 code.
