import cv2
import numpy as np
import torch
from copy import deepcopy

from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe.predict_vp import YOLOEVPDetectPredictor, YOLOEVPSegPredictor
from ultralytics.data.augment import LetterBox, LoadVisualPrompt
from ultralytics.utils.instance import Instances

# ── 1. Load model ─────────────────────────────────────────────────────────────
model = YOLOE(f"/LENA/pretrained_weights/yoloe-11s-seg.pt")
model.model.eval()
predictor2 = YOLOEVPSegPredictor(overrides={"conf": 0.25, "mode": "predict"})

# ── 2. Set up the VP predictor (same as model.predict() would do internally) ──
predictor = YOLOEVPSegPredictor(overrides={"conf": 0.25, "mode": "predict"})
predictor.setup_model(model=model)
predictor.imgsz = (640, 640)   # ← ADD THIS LINE

predictor2.setup_model(model=model)
predictor2.imgsz = (640, 640)   # ← ADD THIS LINE

# ── 3. Define your prompts  (xyxy pixels or normalized, bboxes or masks) ──────
#   Each entry maps to one image in the batch.
#   'cls' are the class indices you want to assign to each box/mask.
prompts = {
    "bboxes": [np.array([             # absolute pixel xyxy (since normalized=False)
        [100, 80,  340, 420],        # instance 0  → class 0
        [360, 50,  500, 300],        # instance 1  → class 1
    ], dtype=np.float32)],
    "cls": [[0, 1]],
}
predictor.set_prompts(prompts)
predictor2.set_prompts(prompts)


# ── 4. Read the reference image ───────────────────────────────────────────────
img_bgr = np.array(cv2.imread("ultralytics/assets/zidane.jpg"))   # HxWxC, BGR uint8
print(img_bgr)
# ── 5. Run pre_transform exactly as the predictor would  ──────────────────────
#   This calls LetterBox → Format-equivalent → LoadVisualPrompt internally.
#   The result is the list of HWC uint8 images ready for the backbone,
#   AND it side-effects predictor.prompts → the (1, nc, H/8, W/8) visuals tensor.
# _ = predictor.pre_transform([img_bgr])   # sets predictor.prompts in-place


# ── 6. Preprocess image the standard predictor way ────────────────────────────
#   pre_transform returns HWC uint8; preprocess expects that list.
preprocessed_imgs = predictor.pre_transform([img_bgr])  # list of HWC uint8

img_tensor = predictor2.preprocess(preprocessed_imgs)    # (1, 3, 640, 640) float [0,1]
visuals = predictor.prompts   # (1, nc, 80, 80) on model.device

# ── 7. Get visual prototype embeddings ────────────────────────────────────────
with torch.no_grad():
    visual_pe = model.model.get_visual_pe(img_tensor, visual=visuals)
    # shape: (1, nc, embed_dim)  e.g. (1, 2, 512)

print("visual_pe shape:", visual_pe.shape)
print(visual_pe)