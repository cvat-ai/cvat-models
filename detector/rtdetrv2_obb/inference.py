# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

"""Run RT-DETRv2-OBB inference and convert its predictions to CVAT rectangles."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path

import cvat_sdk.auto_annotation as cvataa
import PIL.Image
import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

from .checkpoints import (
    CHECKPOINTS_DIR,
    DEFAULT_MODEL_SIZE,
    CheckpointSpec,
    download_checkpoint,
    get_checkpoint_spec,
)
from .upstream_loader import get_upstream_dir, load_upstream_runtime

DEFAULT_CONF_THRESHOLD = 0.4
Point = tuple[float, float]


def preprocess_image(
    image: PIL.Image.Image, input_size: int
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Fit the image to a square canvas and return its original size in (height, width) order."""
    image = image.convert("RGB")
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive")

    scale = min(input_size / width, input_size / height)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    resized = TF.resize(
        image,
        [resized_height, resized_width],
        interpolation=InterpolationMode.BILINEAR,
        antialias=True,
    )
    padded = TF.pad(
        resized,
        [0, 0, input_size - resized_width, input_size - resized_height],
        fill=0,
    )
    return TF.to_tensor(padded).unsqueeze(0), (height, width)


def _clip_polygon_to_image(polygon: Sequence[Point], width: int, height: int) -> list[Point]:
    # Sutherland–Hodgman clips against one image edge at a time.
    def clip(
        points: list[Point],
        inside: Callable[[Point], bool],
        intersection: Callable[[Point, Point], Point],
    ) -> list[Point]:
        if not points:
            return []
        output: list[Point] = []
        previous = points[-1]
        previous_inside = inside(previous)
        for current in points:
            current_inside = inside(current)
            if current_inside != previous_inside:
                output.append(intersection(previous, current))
            if current_inside:
                output.append(current)
            previous = current
            previous_inside = current_inside
        return output

    def vertical_intersection(a: Point, b: Point, x: float) -> Point:
        # clip calls this only when the endpoints are on opposite sides of the edge.
        ratio = (x - a[0]) / (b[0] - a[0])
        return (x, a[1] + ratio * (b[1] - a[1]))

    def horizontal_intersection(a: Point, b: Point, y: float) -> Point:
        ratio = (y - a[1]) / (b[1] - a[1])
        return (a[0] + ratio * (b[0] - a[0]), y)

    clipped = list(polygon)
    clipped = clip(clipped, lambda p: p[0] >= 0, lambda a, b: vertical_intersection(a, b, 0))
    clipped = clip(
        clipped, lambda p: p[0] <= width, lambda a, b: vertical_intersection(a, b, width)
    )
    clipped = clip(clipped, lambda p: p[1] >= 0, lambda a, b: horizontal_intersection(a, b, 0))
    return clip(
        clipped, lambda p: p[1] <= height, lambda a, b: horizontal_intersection(a, b, height)
    )


def rotated_box_intersects_image(
    cx: float,
    cy: float,
    width: float,
    height: float,
    angle_radians: float,
    image_size: tuple[int, int],
) -> bool:
    image_width, image_height = image_size
    cosine = math.cos(angle_radians)
    sine = math.sin(angle_radians)
    corners = []
    for dx, dy in (
        (-width / 2, -height / 2),
        (width / 2, -height / 2),
        (width / 2, height / 2),
        (-width / 2, height / 2),
    ):
        corners.append((cx + dx * cosine - dy * sine, cy + dx * sine + dy * cosine))
    return bool(_clip_polygon_to_image(corners, image_width, image_height))


class RTDETRv2OBBFunction:
    def __init__(
        self,
        *,
        class_names: Sequence[str],
        checkpoint_group: str,
        model_size: str = DEFAULT_MODEL_SIZE,
        checkpoint: str | None = None,
        device: str = "cpu",
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        checkpoint_root: Path = CHECKPOINTS_DIR,
    ) -> None:
        if not class_names or len(set(class_names)) != len(class_names):
            raise ValueError("Class names must be nonempty and unique")
        if not 0 <= conf_threshold <= 1:
            raise ValueError("conf_threshold must be between 0 and 1")

        self._class_names = tuple(class_names)
        self._checkpoint_spec = get_checkpoint_spec(checkpoint_group, model_size)
        self._device = torch.device(device)
        if self._device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA device")
        self._conf_threshold = float(conf_threshold)

        if checkpoint is None:
            checkpoint_path = download_checkpoint(
                self._checkpoint_spec, checkpoint_root=checkpoint_root
            )
        else:
            checkpoint_path = Path(checkpoint).expanduser()
            if not checkpoint_path.is_file():
                raise ValueError(f"Checkpoint does not exist: {checkpoint_path}")

        self._model, self._postprocessor = load_model(
            self._checkpoint_spec,
            checkpoint_path,
            self._device,
            expected_classes=len(self._class_names),
        )
        self.spec = cvataa.DetectionFunctionSpec(
            labels=[
                cvataa.label_spec(name, label_id, type="rectangle")
                for label_id, name in enumerate(self._class_names)
            ]
        )

    def detect(
        self, context: cvataa.DetectionFunctionContext, image: PIL.Image.Image
    ) -> list[cvataa.DetectionAnnotation]:
        tensor, (height, width) = preprocess_image(image, self._checkpoint_spec.input_size)
        tensor = tensor.to(self._device)
        original_sizes = torch.tensor([[height, width]], device=self._device)
        with torch.inference_mode():
            outputs = self._postprocessor(self._model(tensor), original_sizes)
        labels, boxes, scores = (value[0].detach().cpu() for value in outputs)
        threshold = (
            self._conf_threshold
            if context.conf_threshold is None
            else float(context.conf_threshold)
        )
        # RiO-DETR ranks its top queries without applying a confidence threshold.
        return list(
            annotations_from_output(
                labels,
                boxes,
                scores,
                image_size=(width, height),
                conf_threshold=threshold,
            )
        )


def load_model(
    spec: CheckpointSpec,
    checkpoint_path: Path,
    device: torch.device,
    *,
    expected_classes: int,
) -> tuple[torch.nn.Module, torch.nn.Module]:
    upstream = load_upstream_runtime(get_upstream_dir())
    config = upstream.load_config(str(spec.config_path(upstream.root)), {})
    if int(config["num_classes"]) != expected_classes:
        raise ValueError(
            f"Configuration has {config['num_classes']} classes, expected {expected_classes}"
        )
    # The detector checkpoint already contains the backbone weights.
    config["HGNetv2"]["pretrained"] = False
    global_config = upstream.merge_config(config, inplace=False)
    model = upstream.create(config["model"], global_config)
    postprocessor = upstream.create(config["postprocessor"], global_config)

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as ex:
        raise RuntimeError(f"Unable to load checkpoint {checkpoint_path}: {ex}") from ex
    if "ema" in checkpoint:
        state = checkpoint["ema"].get("module", checkpoint["ema"])
    elif "model" in checkpoint:
        state = checkpoint["model"]
    else:
        raise ValueError(f"Checkpoint {checkpoint_path} has neither 'ema' nor 'model' weights")
    model.load_state_dict(state, strict=True)
    model = model.deploy().to(device)
    postprocessor = postprocessor.deploy().to(device)
    return model, postprocessor


def annotations_from_output(
    labels: Iterable[int | torch.Tensor],
    boxes: Iterable[Sequence[float] | torch.Tensor],
    scores: Iterable[float | torch.Tensor],
    *,
    image_size: tuple[int, int],
    conf_threshold: float,
) -> Iterator[cvataa.DetectionAnnotation]:
    for raw_label, raw_box, raw_score in zip(labels, boxes, scores):
        score = float(raw_score)
        # NaN can reach the top queries if the model produces non-finite logits.
        if not math.isfinite(score) or score < conf_threshold:
            continue
        # The pinned postprocessor returns five box coordinates and a class index.
        box = raw_box.tolist() if isinstance(raw_box, torch.Tensor) else raw_box
        cx, cy, width, height, angle_radians = map(float, box)
        if not all(map(math.isfinite, (cx, cy, width, height, angle_radians))):
            continue
        if width <= 0 or height <= 0:
            continue
        if not rotated_box_intersects_image(cx, cy, width, height, angle_radians, image_size):
            continue
        # CVAT rotates the rectangle around its center. A half-turn preserves its geometry.
        angle_degrees = math.degrees(angle_radians) % 180.0
        yield cvataa.rectangle(
            int(raw_label),
            [cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2],
            rotation=angle_degrees,
        )
