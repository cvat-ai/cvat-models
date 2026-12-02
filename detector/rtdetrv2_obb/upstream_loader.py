# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

"""Load model configurations from the pinned RiO-DETR checkout."""

from __future__ import annotations

import subprocess
from importlib import import_module
from pathlib import Path
from typing import Any

UPSTREAM_COMMIT = "125c132d41946378e4f0e6067f0f8d28ade008fc"
UPSTREAM_DIR = Path(__file__).resolve().with_name("RiO-DETR")


def _verify_upstream_checkout(path: Path) -> None:
    if not (path / "engine" / "core" / "workspace.py").is_file():
        raise RuntimeError(
            f"RiO-DETR is not cloned at {path}. Follow the git clone step in detector/rtdetrv2_obb/README.md."
        )
    try:
        revision = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError) as ex:
        raise RuntimeError(f"Unable to verify the RiO-DETR checkout at {path}") from ex
    if revision != UPSTREAM_COMMIT:
        raise RuntimeError(
            f"RiO-DETR checkout at {path} is revision {revision}, expected {UPSTREAM_COMMIT}"
        )


def load_upstream_config(config_path: Path) -> Any:
    _verify_upstream_checkout(UPSTREAM_DIR)
    # The checkout's hyphenated directory name requires importing by module name.
    core = import_module(".RiO-DETR.engine.core", __package__)
    return core.YAMLConfig(str(config_path))
