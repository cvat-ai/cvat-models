The backend uses **RF-DETR**.

Detects objects such as people, bicycles, cars, and animals and returns **axis-aligned bounding boxes** in CVAT. The default RF-DETR checkpoints are trained on [COCO](https://cocodataset.org/) and cover 80 everyday object classes.

**Default input resolution.** Nano uses 384 × 384, Small 512 × 512, Medium 576 × 576, and Large 704 × 704 pixels.

**Default confidence threshold.** 0.50. Set **Threshold** in CVAT to override it.
