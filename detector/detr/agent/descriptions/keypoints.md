The backend uses **RF-DETR Keypoint Preview**.

Finds people and returns one **skeleton** per person in CVAT. The default checkpoint is trained on [COCO](https://cocodataset.org/) person keypoints and predicts 17 landmarks on the face and body, including the eyes, ears, nose, shoulders, elbows, wrists, hips, knees, and ankles.

**Input resolution.** 576 × 576 pixels.

**Default confidence threshold.** 0.50 for person detections. If you set **Threshold** in CVAT, it also applies to individual keypoints. CVAT marks keypoints below that threshold as outside.

Use a CVAT skeleton label that matches the COCO person keypoints.
