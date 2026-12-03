# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

"""CVAT native function entry point for the DOTA and DIOR-R checkpoints."""

import sys
from pathlib import Path

import cvat_sdk.auto_annotation as cvataa

# CVAT CLI loads --function-file as a standalone module. Add the package's
# parent directory so imports work from both local and agent checkouts.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rtdetrv2_obb.checkpoints import (
    DEFAULT_MODEL_SIZE,
    GROUP_DIOR_R,
    GROUP_DOTA_MULTI_SCALE,
    GROUP_DOTA_SINGLE_SCALE,
    get_checkpoint_spec,
)
from rtdetrv2_obb.classes import DIOR_R_CLASSES, DOTA_CLASSES
from rtdetrv2_obb.inference import DEFAULT_CONF_THRESHOLD, RTDETRv2OBBFunction

_CLASS_NAMES_BY_GROUP = {
    GROUP_DIOR_R: DIOR_R_CLASSES,
    GROUP_DOTA_SINGLE_SCALE: DOTA_CLASSES,
    GROUP_DOTA_MULTI_SCALE: DOTA_CLASSES,
}


def create(
    checkpoint_group: str,
    model_size: str = DEFAULT_MODEL_SIZE,
    checkpoint: str | None = None,
    *,
    device: str = "cpu",
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
) -> cvataa.DetectionFunction:
    """Create a detector with the class order for the selected checkpoint group."""
    spec = get_checkpoint_spec(checkpoint_group, model_size)
    return RTDETRv2OBBFunction(
        class_names=_CLASS_NAMES_BY_GROUP[spec.group],
        checkpoint_spec=spec,
        checkpoint=checkpoint,
        device=device,
        conf_threshold=conf_threshold,
    )
