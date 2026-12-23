The backend uses **RF-DETR Seg**.

Traces each object separately and returns **instance masks** in CVAT. You can also request polygon conversion. The default RF-DETR Seg checkpoints are trained on [COCO](https://cocodataset.org/) and cover 80 everyday object classes, including people, furniture, and vehicles.

**Default input resolution.** Nano uses 312 × 312, Small 384 × 384, Medium 432 × 432, Large 504 × 504, XLarge 624 × 624, and 2XLarge 768 × 768 pixels.

**Default confidence threshold.** 0.50. Set **Threshold** in CVAT to override it.
