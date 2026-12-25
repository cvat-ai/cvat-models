# SPDX-FileCopyrightText: 2026 Sparrow Contributors
# SPDX-License-Identifier: MIT

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from cvat_sdk.masks import decode_mask
from PIL import Image

import func


class SparrowTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(func, "Sparrow")
        self.addCleanup(patcher.stop)
        self.load = patcher.start()
        self.model = self.load.return_value
        self.model.names = {0: "bird", 1: "cat"}
        self.model.task = "segment"
        self.image = Image.new("RGB", (23, 14), (255, 0, 0))
        self.context = SimpleNamespace(conf_threshold=None, conv_mask_to_poly=False)

    def predict(self, labels, *, crops=None, boxes=None):
        result = SimpleNamespace(
            boxes=SimpleNamespace(cls=np.array(labels), xyxy=np.asarray(boxes)),
            masks=SimpleNamespace(iter_crops=lambda: crops) if crops is not None else None,
        )
        self.model.predict.return_value = [result]

    def test_mask_preserves_holes_islands_offsets_and_last_pixel(self):
        bitmap = np.zeros((14, 23), bool)
        bitmap[6:12, 12:20] = True
        bitmap[7:10, 13:15] = False
        bitmap[-1, -1] = True
        crop = bitmap[4:, 8:]
        self.predict([0, 1], crops=[(np.zeros_like(crop), 0, 0), (crop, 8, 4)])

        fn = func.create()
        self.assertEqual(
            [(s.id, s.name, s.type) for s in fn.spec.labels],
            [(0, "bird", "mask"), (1, "cat", "mask")],
        )
        (shape,) = fn.detect(self.context, self.image)
        self.assertEqual((shape.label_id, shape.type.value, shape.frame), (1, "mask", 0))
        self.assertEqual(shape.points[-4:], [12, 6, 22, 13])
        decoded = decode_mask(shape.points, image_width=23, image_height=14)
        np.testing.assert_array_equal(decoded, bitmap)

    def test_polygon_conversion_keeps_separate_parts_and_tiny_contours(self):
        crop = np.ones((3, 5), bool)
        crop[:, 3:] = False
        crop[-1, -1] = True
        self.predict([1], crops=[(crop, 18, 11)])
        self.context.conv_mask_to_poly = True
        shapes = func.create().detect(self.context, self.image)
        bounds = []
        for shape in shapes:
            self.assertEqual((shape.label_id, shape.type.value), (1, "polygon"))
            vertices = np.reshape(shape.points, (-1, 2))
            self.assertGreaterEqual(len(vertices), 3)
            bounds.append((*vertices.min(axis=0), *vertices.max(axis=0)))
        self.assertCountEqual(bounds, [(18, 11, 21, 14), (22, 13, 23, 14)])

    def test_rectangles_clip_invalid_geometry_and_skip_mask_computation(self):
        self.predict([1, 0, 0], boxes=[[-2, 1.5, 25, 30], [5, 2, 4, 4], [1, 1, np.inf, 5]])
        fn = func.create(output="rectangle")
        (shape,) = fn.detect(self.context, self.image)
        self.assertEqual((shape.type.value, shape.label_id), ("rectangle", 1))
        self.assertEqual(shape.points, [0, 1.5, 23, 14])
        self.assertFalse(self.model.predict.call_args.kwargs["masks"])

    def test_reuses_model_and_forwards_threshold_including_zero(self):
        fn = func.create(device="cuda")
        self.predict([])
        for mode, threshold in [("RGB", None), ("L", 0.0), ("RGBA", 0.8)]:
            image = self.image.convert(mode)
            self.context.conf_threshold = threshold
            self.assertEqual(fn.detect(self.context, image), [])
            call = self.model.predict.call_args
            self.assertEqual(call.kwargs["conf"], threshold)
            np.testing.assert_array_equal(call.args[0], np.asarray(image.convert("RGB")))
        self.load.assert_called_once_with("sparrow", device="cuda", quiet=True)

    def test_local_detection_checkpoint(self):
        self.model.task = "detect"
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "my model.pt")
            path.touch()
            fn = func.create(model=str(path))
            self.assertEqual(fn.spec.labels[0].type, "rectangle")
            self.assertEqual(self.load.call_args.args[0], str(path.resolve()))
            with self.assertRaisesRegex(ValueError, "segmentation"):
                func.create(model=str(path), output="mask")

    def test_invalid_inputs_fail_before_loading(self):
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            func.create(model="sparow")
        with self.assertRaisesRegex(ValueError, "output"):
            func.create(output="polygon")
        self.load.assert_not_called()

    def test_ambiguous_names_and_missing_masks_fail_explicitly(self):
        for names in ({}, {0: "  "}, {0: "cat", 1: "cat"}):
            self.model.names = names
            with self.assertRaises(ValueError):
                func.create()
        self.model.names = {0: "bird"}
        self.predict([0])
        with self.assertRaisesRegex(ValueError, "without instance masks"):
            func.create().detect(self.context, self.image)
