# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

"""Load model configurations from the RiO-DETR checkout."""

import sys
from pathlib import Path
from typing import Any

from .checkpoints import UPSTREAM_DIR


def load_upstream_config(config_path: Path) -> Any:
    upstream_dir = str(UPSTREAM_DIR)
    if upstream_dir not in sys.path:
        sys.path.insert(0, upstream_dir)

    from engine.core import YAMLConfig

    return YAMLConfig(str(config_path))
