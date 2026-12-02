# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

"""Load model configurations from the RiO-DETR checkout."""

from importlib import import_module
from pathlib import Path
from typing import Any

UPSTREAM_DIR = Path(__file__).resolve().with_name("RiO-DETR")


def load_upstream_config(config_path: Path) -> Any:
    # The checkout's hyphenated directory name requires importing by module name.
    core = import_module(".RiO-DETR.engine.core", __package__)
    return core.YAMLConfig(str(config_path))
