# SPDX-FileCopyrightText: 2026 Sparrow Contributors
# SPDX-License-Identifier: MIT

from collections.abc import Iterator
from pathlib import Path

import cv2
import cvat_sdk.auto_annotation as cvataa
import numpy as np
from cvat_sdk.masks import encode_mask
from PIL import Image
from sparrow import Sparrow

PRESETS = ("sparrow", "sparrow-scratch", "sparrow-l")


def _polygons(crop: np.ndarray, left: int, top: int) -> Iterator[list[float]]:
    # Trace pixel corners. The extra row and column keep contours on the image
    # boundary, and doubling the grid keeps one-pixel gaps between parts open.
    pixels = cv2.resize(crop.view(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    corners = cv2.copyMakeBorder(pixels, 0, 1, 0, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.dilate(corners, np.ones((2, 2), np.uint8), dst=corners)
    contours, _ = cv2.findContours(corners, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        # Simplify to within one source pixel, retaining even very thin parts.
        vertices = cv2.approxPolyDP(contour, 2.0, closed=True)
        if len(vertices) < 3:
            vertices = contour
        yield (vertices.reshape(-1, 2) / 2 + (left, top)).ravel().tolist()


class SparrowFunction:
    def __init__(self, model: Sparrow, output: str) -> None:
        self._model = model
        self._output = output
        names = model.names
        if not names or any(
            not isinstance(name, str) or not name.strip() for name in names.values()
        ):
            raise ValueError("Sparrow checkpoints must provide nonempty class names")
        if len(set(names.values())) != len(names):
            raise ValueError("Sparrow class names must be unique")

        self.spec = cvataa.DetectionFunctionSpec(
            labels=[cvataa.label_spec(name, i, type=output) for i, name in names.items()]
        )

    def detect(
        self, context: cvataa.DetectionFunctionContext, image: Image.Image
    ) -> list[cvataa.DetectionAnnotation]:
        rgb = image if image.mode == "RGB" else image.convert("RGB")
        (result,) = self._model.predict(
            np.asarray(rgb),
            conf=context.conf_threshold,
            masks=self._output == "mask",
            rect=False,
        )
        labels = result.boxes.cls.tolist()
        if not labels:
            return []

        if self._output == "rectangle":
            rectangles = []
            for label, box in zip(labels, result.boxes.xyxy, strict=True):
                if not np.isfinite(box).all():
                    continue
                clipped = box.clip(0, [image.width, image.height] * 2)
                if clipped[2] > clipped[0] and clipped[3] > clipped[1]:
                    rectangles.append(cvataa.rectangle(label, clipped.tolist()))
            return rectangles

        if result.masks is None:
            raise ValueError("Sparrow returned detections without instance masks")

        annotations = []
        for label, (crop, left, top) in zip(labels, result.masks.iter_crops(), strict=True):
            if not crop.size:
                continue
            x, y, w, h = cv2.boundingRect(crop.view(np.uint8))
            if not w or not h:
                continue

            if context.conv_mask_to_poly:
                for points in _polygons(crop[y : y + h, x : x + w], left + x, top + y):
                    annotations.append(cvataa.polygon(label, points))
            else:
                # Encode only the crop. CVAT stores inclusive bounds in the last
                # four entries, which must be relative to the original frame.
                points = encode_mask(crop, (x, y, x + w, y + h))
                points[-4:] = [left + x, top + y, left + x + w - 1, top + y + h - 1]
                # Avoid the SDK's per-element int-to-float coercion for long runs.
                annotations.append(cvataa.mask(label, list(map(float, points))))
        return annotations


def create(
    *, model: str = "sparrow", device: str = "cpu", output: str | None = None
) -> cvataa.DetectionFunction:
    if output not in (None, "mask", "rectangle"):
        raise ValueError("output must be 'mask' or 'rectangle'")

    if model not in PRESETS:
        path = Path(model).expanduser()
        if path.suffix.lower() != ".pt" or not path.is_file():
            raise ValueError(f"Expected one of {PRESETS} or a local .pt checkpoint, got {model!r}")
        model = str(path.resolve())

    predictor = Sparrow(model, device=device, quiet=True)
    if output is None:
        output = "mask" if predictor.task == "segment" else "rectangle"
    if output == "mask" and predictor.task != "segment":
        raise ValueError("Mask output requires a Sparrow segmentation checkpoint")
    return SparrowFunction(predictor, output)
