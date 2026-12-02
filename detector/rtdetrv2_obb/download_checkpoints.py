#!/usr/bin/env python3

# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

"""Command-line tool for populating the official checkpoint cache."""

import argparse
from pathlib import Path

from checkpoints import CHECKPOINTS, CHECKPOINTS_DIR, download_checkpoint, get_checkpoint_spec


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official RT-DETRv2-OBB checkpoints")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all", action="store_true", help="download all checkpoints")
    selection.add_argument(
        "--group",
        choices=sorted({spec.group for spec in CHECKPOINTS.values()}),
        help="download checkpoints from the selected group",
    )
    parser.add_argument(
        "--model-size",
        choices=sorted({spec.model_size for spec in CHECKPOINTS.values()}),
        help="download one size from the selected group",
    )
    parser.add_argument("--checkpoint-root", type=Path, default=CHECKPOINTS_DIR)
    args = parser.parse_args()

    if args.model_size is not None:
        if args.group is None:
            parser.error("--model-size requires --group")
        try:
            selected = [get_checkpoint_spec(args.group, args.model_size)]
        except ValueError as ex:
            parser.error(str(ex))
    else:
        selected = [spec for spec in CHECKPOINTS.values() if args.all or spec.group == args.group]

    for spec in selected:
        download_checkpoint(spec, checkpoint_root=args.checkpoint_root)
    print(f"Verified {len(selected)} checkpoint(s)")


if __name__ == "__main__":
    main()
