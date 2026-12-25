The backend uses **RT-DETRv2-OBB** from the RiO-DETR project.

Detects objects in aerial and satellite imagery and returns **rotated rectangles** aligned with their orientation. The default checkpoints are trained on DOTA-v1.0 and cover 15 classes, including small and large vehicles, ships, aircraft, and sports fields.

**Input resolution.** Both single-scale and multi-scale checkpoints use 1,024 × 1,024 pixels. The agent resizes the full image without stretching it and pads it to a square.

**Default confidence threshold.** 0.40. Set **Threshold** in CVAT to override it.

DOTA includes dense scenes where objects in some classes, such as small vehicles, cover only a few dozen pixels. The model may miss instances of these classes when they appear much larger than the training examples.

To preserve detail in large scenes, tile the image before annotation or select a **Region of interest** when running automatic annotation in CVAT.
