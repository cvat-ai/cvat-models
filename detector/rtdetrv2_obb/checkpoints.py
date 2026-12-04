# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

"""Official checkpoint metadata and the verified local checkpoint cache."""

import hashlib
import json
import os
import tempfile
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

CHECKPOINTS_DIR = Path(__file__).resolve().parent / "checkpoints"
UPSTREAM_DIR = Path(__file__).resolve().with_name("RiO-DETR")

GROUP_DOTA_SINGLE_SCALE = "dota_1_ss"
GROUP_DOTA_MULTI_SCALE = "dota_1_ms"
GROUP_DIOR_R = "diorr"

DEFAULT_MODEL_SIZE = "X"

CHECKPOINT_GROUPS = {
    GROUP_DIOR_R: 800,
    GROUP_DOTA_SINGLE_SCALE: 1024,
    GROUP_DOTA_MULTI_SCALE: 1024,
}


@dataclass(frozen=True)
class CheckpointSpec:
    group: str
    model_size: str
    url: str
    filename: str
    byte_size: int
    sha256: str
    config_path: Path
    input_size: int

    def path(self, checkpoint_root: Path = CHECKPOINTS_DIR) -> Path:
        return checkpoint_root / self.group / self.filename

    @property
    def model_name(self) -> str:
        return f"RT-DETRv2-OBB-{self.model_size}"


def get_checkpoint_specs(group: str) -> dict[str, CheckpointSpec]:
    try:
        input_size = CHECKPOINT_GROUPS[group]
    except KeyError as ex:
        groups = ", ".join(sorted(CHECKPOINT_GROUPS))
        raise ValueError(f"Unsupported checkpoint group {group!r}; choose from {groups}") from ex

    manifest_path = UPSTREAM_DIR / "model_zoo" / "rtdetrv2_obb" / group / "manifest.json"

    try:
        with manifest_path.open(encoding="utf-8") as source:
            models = json.load(source)["models"]
    except FileNotFoundError as ex:
        raise FileNotFoundError(
            f"Checkpoint manifest is missing at {manifest_path}. Run ./clone_upstream.sh first."
        ) from ex

    return {
        model["variant"]: CheckpointSpec(
            group=group,
            model_size=model["variant"],
            url=model["download_url"],
            filename=model["file"],
            byte_size=model["size_bytes"],
            sha256=model["sha256"],
            config_path=UPSTREAM_DIR / model["config"],
            input_size=input_size,
        )
        for model in models
    }


def get_checkpoint_spec(group: str, model_size: str) -> CheckpointSpec:
    checkpoints = get_checkpoint_specs(group)
    try:
        return checkpoints[model_size.upper()]
    except KeyError as ex:
        sizes = ", ".join(checkpoints)
        raise ValueError(
            f"Unsupported model size {model_size!r} for {group}; choose from {sizes}"
        ) from ex


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_is_valid(path: Path, spec: CheckpointSpec) -> bool:
    if not path.is_file() or path.stat().st_size != spec.byte_size:
        return False
    return _file_sha256(path) == spec.sha256


def download_checkpoint(
    spec: CheckpointSpec,
    *,
    checkpoint_root: Path = CHECKPOINTS_DIR,
    opener: Callable[[str], BinaryIO] = urllib.request.urlopen,
) -> Path:
    """Reuse a verified cached checkpoint or download and verify its replacement."""
    destination = spec.path(checkpoint_root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if checkpoint_is_valid(destination, spec):
        print(f"Using verified checkpoint: {destination}")
        return destination

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            digest = hashlib.sha256()
            byte_count = 0
            print(f"Downloading {spec.model_name} ({spec.group}) from {spec.url}")
            with opener(spec.url) as response:
                while chunk := response.read(1024 * 1024):
                    temporary.write(chunk)
                    digest.update(chunk)
                    byte_count += len(chunk)

        if byte_count != spec.byte_size:
            raise RuntimeError(
                f"Downloaded size mismatch for {spec.filename}: expected {spec.byte_size}, got {byte_count}"
            )
        actual_sha256 = digest.hexdigest()
        if actual_sha256 != spec.sha256:
            raise RuntimeError(
                f"Downloaded SHA-256 mismatch for {spec.filename}: "
                f"expected {spec.sha256}, got {actual_sha256}"
            )

        # Publish only validated data. The temporary file lives on the same filesystem.
        os.replace(temporary_path, destination)
        temporary_path = None
        print(f"Saved verified checkpoint: {destination}")
        return destination
    except OSError as ex:
        raise RuntimeError(f"Failed to download {spec.url}: {ex}") from ex
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
