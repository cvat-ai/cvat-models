<!--
Copyright (C) CVAT.ai Corporation
SPDX-License-Identifier: MIT
-->

# RT-DETRv2-OBB

This directory provides CVAT auto-annotation functions for the public RT-DETRv2 oriented-box
baseline from [RicePasteM/RiO-DETR](https://github.com/RicePasteM/RiO-DETR).

The CVAT adapter and deployment files are distributed under CVAT's MIT license. The separately
cloned upstream source and official
[RT-DETR-OBB checkpoints](https://huggingface.co/RicePasteM/RT-DETR-OBB) remain under the Apache
License 2.0.

## Supported checkpoints

| Model variant | Sizes | Input size |
| --- | --- | --- |
| DOTA-v1.0 single-scale | N, S, M, L, X | 1024 × 1024 |
| DOTA-v1.0 multi-scale | M, X | 1024 × 1024 |
| DIOR-R | N, S, M, L, X | 800 × 800 |

The agent configuration uses DIOR-R X by default. DOTA uses the X single-scale model unless a
different checkpoint variant is selected.

## Local preparation

Run these commands from the directory containing this README. To use the function directly,
clone the upstream repository at the target revision:

```shell
./clone_upstream.sh
```

The function downloads and caches the selected checkpoint on first use. To prepare all
12 checkpoints in advance, run:

```shell
python download_checkpoints.py --download-all
```

Download one checkpoint or a whole group with:

```shell
python download_checkpoints.py --group dota-single-scale --model-size X
python download_checkpoints.py --group dior-r
```

Downloads use public URLs and require no Hugging Face token.

## Use with CVAT CLI

From the directory containing this README, use the following options for DIOR-R:

```text
--function-file func.py \
    -p dataset=str:dior-r
```

Supported parameters are:

- `dataset`: required dataset and class mapping: `dota` or `dior-r`.
- `checkpoint_group`: optional model variant. DOTA accepts `dota-single-scale` (the default) or
  `dota-multi-scale`; DIOR-R uses `dior-r`.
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
for image building and agent deployment instructions. For an agent, set the dataset through
`MODEL_CONFIG_PARAMS`. If you switch datasets, deregister and recreate the CVAT function
so that CVAT registers the new label list.

## Output behavior and limitations

The function returns rotated CVAT rectangles. Rectangles that extend beyond the image keep
their original geometry. Rectangles wholly outside the image are discarded.

The function resizes each image to fit the checkpoint input size. For tiled inference on large
aerial images, split images before running the function and merge the tile predictions afterward.
