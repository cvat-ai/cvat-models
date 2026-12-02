<!--
Copyright (C) CVAT.ai Corporation
SPDX-License-Identifier: MIT
-->

# RT-DETRv2-OBB

The RT-DETRv2-OBB model is trained specifically for object detection in aerial imagery.
This directory provides CVAT auto-annotation functions for the public RT-DETRv2 oriented-box
baseline from [RicePasteM/RiO-DETR](https://github.com/RicePasteM/RiO-DETR). The function code is provided under the MIT license while cloned upstream source and official
-[RT-DETR-OBB checkpoints](https://huggingface.co/RicePasteM/RT-DETR-OBB) provided under the Apache
-License 2.0.


## Supported checkpoints

| Model variant | Sizes | Input size |
| --- | --- | --- |
| DOTA-v1.0 single-scale | N, S, M, L, X | 1024 × 1024 |
| DOTA-v1.0 multi-scale | M, X | 1024 × 1024 |
| DIOR-R | N, S, M, L, X | 800 × 800 |

The default agent configuration uses the DOTA-v1.0 multi-scale X checkpoint.

## Local preparation

From the directory containing this README, clone the pinned RiO-DETR revision and install
the function's dependencies, including RiO-DETR's requirements:

```shell
./clone_upstream.sh
python -m pip install -r requirements.txt
```

The function downloads and caches the selected checkpoint on first use. To prepare all
12 checkpoints in advance, run:

```shell
python download_checkpoints.py --all
```

Download one checkpoint or a whole group with:

```shell
python download_checkpoints.py --group dota-single-scale --model-size X
python download_checkpoints.py --group dior-r
```

## Use with CVAT CLI

From the directory containing this README, use the following options for DIOR-R:

```text
--function-file func.py \
    -p dataset=str:dior-r
```

Supported parameters are:

- `dataset`: required dataset and class mapping: `dota` or `dior-r`.
- `checkpoint_group`: optional for DOTA. Choose `dota-single-scale` (the function default) or
  `dota-multi-scale`. Omit this option for DIOR-R.
- `model_size`: model size from the table above. Defaults to `X`.
- `checkpoint`: optional local checkpoint path. The group and model size still select the matching
  architecture configuration.
- `device`: PyTorch device, defaulting to `cpu`; use `cuda` for GPU inference.
- `conf_threshold`: fallback confidence threshold, defaulting to `0.4`. A threshold supplied by a
  CVAT annotation request takes precedence.

Use these parameters when registering the function. See the
[native-functions guide](https://docs.cvat.ai/docs/annotation/auto-annotation/ai-models/#native-functions)
for dependency installation, authentication, and direct CLI registration. See the
[Docker Compose agent guide](https://docs.cvat.ai/docs/guides/compose-agents-userguide/)
for image building and agent deployment instructions. When building the agent image locally, pass
`--build-arg CVAT_VERSION=<version>` to select the CLI and SDK package version.
Set the agent's dataset through `MODEL_CONFIG_PARAMS`.
If you switch datasets, deregister and recreate the CVAT function so that CVAT registers the new label list.

## Output behavior and limitations

The function returns rotated CVAT rectangles. Rectangles that extend beyond the image keep their original geometry.

The checkpoints were trained on aerial images:

- **DOTA-v1.0** contains aerial and satellite images ranging from about 800 × 800 to 4,000 × 4,000 pixels. RiO-DETR uses 1,024 × 1,024 patches for training.
- **DIOR-R** uses 800 × 800 images from DIOR with oriented bounding boxes.

In both datasets, some classes commonly contain objects only 10–50 pixels wide and tall.

Inference runs on the whole image, resized to fit the checkpoint's input size.
