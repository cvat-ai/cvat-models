<!--
SPDX-FileCopyrightText: 2026 Sparrow Contributors
SPDX-License-Identifier: MIT
-->

# Sparrow

This CVAT detection function uses [Sparrow](https://github.com/Solenvo/sparrow)
to annotate individual objects with masks or bounding boxes. The default model
recognizes the 80 COCO classes. The function also accepts local fine-tuned checkpoints.

## Annotate a task

From this directory, install the dependencies in a virtual environment. Use a
CVAT CLI version compatible with your server.

```sh
python -m pip install cvat-cli -r requirements.txt
```

Set `CVAT_SERVER_URL` to your server URL and
[authenticate the CLI](https://docs.cvat.ai/docs/api_sdk/cli/).
For a first run, create a small task with a `person` label of type **Mask** or **Any**.
Replace `42` with its task ID.

```sh
cvat-cli --server-host "$CVAT_SERVER_URL" task auto-annotate 42 \
    --function-file func.py --allow-unmatched-labels --conf-threshold 0.5
```

CVAT matches class names to task labels. `--allow-unmatched-labels` skips classes
absent from the task. This command **appends** annotations. Repeating it on the
same task can create duplicates.

| Desired result | Task label type | Extra CLI option |
| --- | --- | --- |
| One mask per instance, including holes and disconnected parts | Mask or Any | None |
| Editable outlines, one polygon per external contour | Polygon or Any | `--conv-mask-to-poly` |
| Bounding boxes only, without decoding masks | Rectangle or Any | `-p output=str:rectangle` |

Polygons approximate the boundary and fill holes. For exact mask pixels or
objects partly hidden behind others, keep the default mask output.

## Model options

- `-p model=str:sparrow` selects the default 2.72M-parameter model. Other presets are
  `sparrow-l` and `sparrow-scratch`. Sparrow downloads and verifies the weights on first use.
  To use a local checkpoint, pass `-p model=str:/path/to/best.pt`. Class names
  in the checkpoint must be unique and nonempty.
- `-p device=str:cpu` is the default. For GPU inference, install a compatible
  CUDA build of PyTorch and use `-p device=str:cuda` or `-p device=str:cuda:0`.
  Sparrow selects the backend. On supported NVIDIA systems, its optional CUDA
  kernels need Triton and `nvcc`. The first inference can take longer while kernels compile.
- `-p output=str:mask` or `-p output=str:rectangle` selects the output type.
  By default segmentation checkpoints produce masks and detection checkpoints
  produce rectangles. A detection checkpoint cannot produce masks.

When CVAT supplies a confidence threshold, the function passes it to Sparrow,
including an explicit zero. Otherwise the model default applies.

## Run as a native agent

On CVAT instances that support [native functions](https://docs.cvat.ai/docs/annotation/auto-annotation/ai-models/#native-functions),
register the function once. Use the same workspace and model options when
starting the agent. Replace `8` with the returned function ID.

```sh
cvat-cli --server-host "$CVAT_SERVER_URL" function create-native "Sparrow" \
    --function-file func.py
cvat-cli --server-host "$CVAT_SERVER_URL" function run-agent 8 \
    --function-file func.py
```

Keep the agent running while annotating. It reuses the loaded model across frames.
For video tasks, follow the native-functions guide to install OpenH264.

## Tests

Run `python -m unittest -v test_func` from this directory. The tests use synthetic
predictions and the CVAT SDK. They require no server, weights or GPU.

The adapter is licensed under MIT. Sparrow and the three listed pretrained
checkpoints are available under [Apache-2.0](https://github.com/Solenvo/sparrow/blob/main/LICENSE).
