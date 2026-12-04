#!/usr/bin/env python3

# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

"""Command-line tool for populating the official checkpoint cache."""

import argparse
from pathlib import Path

from checkpoints import (
    CHECKPOINT_GROUPS,
    CHECKPOINTS_DIR,
    download_checkpoint,
    get_checkpoint_spec,
    get_checkpoint_specs,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official RT-DETRv2-OBB checkpoints")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all", action="store_true", help="download all checkpoints")
    selection.add_argument(
        "--group",
        choices=sorted(CHECKPOINT_GROUPS),
        help="download checkpoints from the selected group",
    )
    parser.add_argument(
        "--model-size",
        metavar="SIZE",
        help="download one size from the selected group",
    )
    parser.add_argument("--checkpoint-root", type=Path, default=CHECKPOINTS_DIR)
    args = parser.parse_args()

    if args.model_size is not None and args.group is None:
        parser.error("--model-size requires --group")

    try:
        if args.model_size is not None:
            selected = [get_checkpoint_spec(args.group, args.model_size)]
        else:
            groups = CHECKPOINT_GROUPS if args.all else (args.group,)
            selected = [spec for group in groups for spec in get_checkpoint_specs(group).values()]
    except (FileNotFoundError, ValueError) as ex:
        parser.error(str(ex))

    for spec in selected:
        download_checkpoint(spec, checkpoint_root=args.checkpoint_root)
    print(f"Verified {len(selected)} checkpoint(s)")


if __name__ == "__main__":
    main()
