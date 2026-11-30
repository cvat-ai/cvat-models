# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

"""Official checkpoint metadata and the verified local checkpoint cache."""

import hashlib
import os
import tempfile
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

CHECKPOINTS_DIR = Path(__file__).resolve().parent / "checkpoints"
HF_BASE_URL = "https://huggingface.co/RicePasteM/RT-DETR-OBB/resolve/main"

GROUP_DOTA_SINGLE_SCALE = "dota-single-scale"
GROUP_DOTA_MULTI_SCALE = "dota-multi-scale"
GROUP_DIOR_R = "dior-r"

DEFAULT_MODEL_SIZE = "X"


@dataclass(frozen=True)
class CheckpointSpec:
    group: str
    model_size: str
    remote_directory: str
    filename: str
    byte_size: int
    sha256: str
    config_filename: str
    input_size: int

    @property
    def url(self) -> str:
        return f"{HF_BASE_URL}/{self.remote_directory}/{self.filename}"

    def path(self, checkpoint_root: Path = CHECKPOINTS_DIR) -> Path:
        return checkpoint_root / self.group / self.filename

    @property
    def model_name(self) -> str:
        return f"RT-DETRv2-OBB-{self.model_size}"

    def config_path(self, upstream_root: Path) -> Path:
        return upstream_root / "configs" / "rtdetrv2_obb" / self.config_filename


# The pinned RiO-DETR checkout lists the file names, sizes, and hashes in
# model_zoo/rtdetrv2_obb/<dataset>/manifest.json.
_CHECKPOINT_SPECS = (
    CheckpointSpec(
        group=GROUP_DIOR_R,
        model_size="N",
        remote_directory="diorr",
        filename="rtdetrv2_obb_hgnetv2_n_diorr.pth",
        byte_size=16_227_426,
        sha256="6d00665413e48d60bc942defb7c12204b3d080cfd08b9a7b407dc4d80e80f0fc",
        config_filename="rtdetrv2_obb_hgnetv2_n_diorr.yml",
        input_size=800,
    ),
    CheckpointSpec(
        group=GROUP_DIOR_R,
        model_size="S",
        remote_directory="diorr",
        filename="rtdetrv2_obb_hgnetv2_s_diorr.pth",
        byte_size=33_172_282,
        sha256="b37c73b8030c1ef784e8f35ca9fab3285e3e60ba6c6035057ea38257ffee01f1",
        config_filename="rtdetrv2_obb_hgnetv2_s_diorr.yml",
        input_size=800,
    ),
    CheckpointSpec(
        group=GROUP_DIOR_R,
        model_size="M",
        remote_directory="diorr",
        filename="rtdetrv2_obb_hgnetv2_m_diorr.pth",
        byte_size=77_014_180,
        sha256="2a6384fe713679e4c3269d5176e8549c773fdfa87bb818da782e79b2b372d362",
        config_filename="rtdetrv2_obb_hgnetv2_m_diorr.yml",
        input_size=800,
    ),
    CheckpointSpec(
        group=GROUP_DIOR_R,
        model_size="L",
        remote_directory="diorr",
        filename="rtdetrv2_obb_hgnetv2_l_diorr.pth",
        byte_size=112_683_971,
        sha256="3a403d589585403091a6b154a32499d7ccf6e3196c7ac8b91e9bf1c182457125",
        config_filename="rtdetrv2_obb_hgnetv2_l_diorr.yml",
        input_size=800,
    ),
    CheckpointSpec(
        group=GROUP_DIOR_R,
        model_size="X",
        remote_directory="diorr",
        filename="rtdetrv2_obb_hgnetv2_x_diorr.pth",
        byte_size=255_542_330,
        sha256="67ef7436857489460b6abd9cce984c723dfe4f183f62ad0e43ba49136b2711e8",
        config_filename="rtdetrv2_obb_hgnetv2_x_diorr.yml",
        input_size=800,
    ),
    CheckpointSpec(
        group=GROUP_DOTA_SINGLE_SCALE,
        model_size="N",
        remote_directory="dota_1_ss",
        filename="rtdetrv2_obb_hgnetv2_n_dota_1_ss.pth",
        byte_size=16_251_702,
        sha256="b87de5d18f7abfa0ea83aaa27e5f7a4d6545553c6ee559afbff9ac95a7d41006",
        config_filename="rtdetrv2_obb_hgnetv2_n_dota_1_ss.yml",
        input_size=1024,
    ),
    CheckpointSpec(
        group=GROUP_DOTA_SINGLE_SCALE,
        model_size="S",
        remote_directory="dota_1_ss",
        filename="rtdetrv2_obb_hgnetv2_s_dota_1_ss.pth",
        byte_size=33_289_786,
        sha256="ef0c728aaeb4d85950134431617fb576b3ad6a9ac85878088ce97c0075df2026",
        config_filename="rtdetrv2_obb_hgnetv2_s_dota_1_ss.yml",
        input_size=1024,
    ),
    CheckpointSpec(
        group=GROUP_DOTA_SINGLE_SCALE,
        model_size="M",
        remote_directory="dota_1_ss",
        filename="rtdetrv2_obb_hgnetv2_m_dota_1_ss.pth",
        byte_size=77_127_788,
        sha256="2cbfc60909a7d1209192f35881aed407f8790317fe9ce051cefa3e17ed88e0c6",
        config_filename="rtdetrv2_obb_hgnetv2_m_dota_1_ss.yml",
        input_size=1024,
    ),
    CheckpointSpec(
        group=GROUP_DOTA_SINGLE_SCALE,
        model_size="L",
        remote_directory="dota_1_ss",
        filename="rtdetrv2_obb_hgnetv2_l_dota_1_ss.pth",
        byte_size=112_792_183,
        sha256="503b790952f1d8b3ad9773b5a61a175246b8ba81aae50dbf02f1fc3c5b792cdd",
        config_filename="rtdetrv2_obb_hgnetv2_l_dota_1_ss.yml",
        input_size=1024,
    ),
    CheckpointSpec(
        group=GROUP_DOTA_SINGLE_SCALE,
        model_size="X",
        remote_directory="dota_1_ss",
        filename="rtdetrv2_obb_hgnetv2_x_dota_1_ss.pth",
        byte_size=255_633_982,
        sha256="9121e1da4c79e37fa204d8caaad3107e6edc4b8780d9d936f0747fd35330476d",
        config_filename="rtdetrv2_obb_hgnetv2_x_dota_1_ss.yml",
        input_size=1024,
    ),
    CheckpointSpec(
        group=GROUP_DOTA_MULTI_SCALE,
        model_size="M",
        remote_directory="dota_1_ms",
        filename="rtdetrv2_obb_hgnetv2_m_dota_1_ms.pth",
        byte_size=77_127_788,
        sha256="a01e166b85ad6b7a19390c26c6a1773350ae483c1d7ec7379f9658752b6d5b21",
        config_filename="rtdetrv2_obb_hgnetv2_m_dota_1_ms.yml",
        input_size=1024,
    ),
    CheckpointSpec(
        group=GROUP_DOTA_MULTI_SCALE,
        model_size="X",
        remote_directory="dota_1_ms",
        filename="rtdetrv2_obb_hgnetv2_x_dota_1_ms.pth",
        byte_size=255_633_982,
        sha256="034c52993da3cfb8d3643a44e69ea56d1907cdd6c8e7907590def041a5c57008",
        config_filename="rtdetrv2_obb_hgnetv2_x_dota_1_ms.yml",
        input_size=1024,
    ),
)
CHECKPOINTS = {(spec.group, spec.model_size): spec for spec in _CHECKPOINT_SPECS}


def get_checkpoint_spec(group: str, model_size: str) -> CheckpointSpec:
    normalized_size = model_size.upper()
    try:
        return CHECKPOINTS[(group, normalized_size)]
    except KeyError as ex:
        supported = ", ".join(
            spec.model_size for spec in CHECKPOINTS.values() if spec.group == group
        )
        if not supported:
            groups = ", ".join(sorted({spec.group for spec in CHECKPOINTS.values()}))
            raise ValueError(
                f"Unsupported checkpoint group {group!r}; choose from {groups}"
            ) from ex
        raise ValueError(
            f"Unsupported model size {model_size!r} for {group}; choose from {supported}"
        ) from ex


def _file_digest(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def checkpoint_is_valid(path: Path, spec: CheckpointSpec) -> bool:
    if not path.is_file() or path.stat().st_size != spec.byte_size:
        return False
    return _file_digest(path) == (spec.byte_size, spec.sha256)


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
            temporary.flush()
            os.fsync(temporary.fileno())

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
