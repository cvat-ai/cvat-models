The backend uses **RT-DETRv2-OBB** from the RiO-DETR project.

Detects objects in overhead imagery and returns **rotated rectangles** aligned with their orientation. The checkpoints are trained on DIOR-R and cover 20 classes, from small vehicles and ships to airports, dams, and sports facilities.

**Input resolution.** 800 × 800 pixels. The agent resizes the full image without stretching it and pads it to a square.

**Default confidence threshold.** 0.40. Set **Threshold** in CVAT to override it.

In DIOR-R, objects in some classes, such as vehicles, often cover only a few dozen pixels. The model may miss instances of these classes when they appear much larger than the training examples.

In large scenes, small objects such as vehicles can lose detail when resized. To preserve detail, tile the image before annotation or select a **Region of interest** when running automatic annotation in CVAT.
