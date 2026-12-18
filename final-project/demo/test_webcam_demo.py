"""Camera-free tests. Run from final-project with python -m unittest demo.test_webcam_demo."""
import csv
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

if __package__:
    from . import webcam_demo as demo
    from .demo_model import METHODS, DemoPredictor, normalize_lighting, overlay
    from .face_landmarks import ASSET, Face, Tracker, transform
else:
    import webcam_demo as demo
    from demo_model import METHODS, DemoPredictor, normalize_lighting, overlay
    from face_landmarks import ASSET, Face, Tracker, transform

FER_CSV = Path(__file__).resolve().parents[1] / "data" / "fer2013.csv"


class WebcamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.predictor = DemoPredictor("mini_xception", 42)
        cls.frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def test_masks_and_scaling(self):
        sample = np.arange(48 * 48, dtype=np.uint8).reshape(48, 48)
        for mask, count in enumerate((0, 234, 70, 143, 552)):
            hidden, visible = overlay(mask, 50)
            self.assertEqual(hidden.sum(), count)
            self.assertTrue(torch.all((visible >= 0) & (visible <= 1)))
            labels = []
            for method in METHODS:
                inputs, scores = self.predictor.predict([sample, sample], mask, 50, method, False)
                self.assertEqual(scores.shape, (2, 7))
                np.testing.assert_allclose(scores.sum(1), 1, atol=1e-6)
                np.testing.assert_array_equal(inputs[0], np.where(hidden, 127, sample))
                labels.append(scores[0].argmax())
            self.assertEqual(len(set(labels)), 1)

    def test_always_display_top_expression_and_score(self):
        for scores, expected in (
            ([.12, .13, .12, .15, .24, .12, .12], "Sadness  24%"),
            ([.10, .11, .13, .27, .14, .12, .13], "Happiness  27%"),
            ([.44, .40, .04, .03, .03, .03, .03], "Anger  44%"),
            ([.05, .05, .05, .70, .05, .05, .05], "Happiness  70%"),
        ):
            self.assertEqual(demo.prediction_label(np.array(scores)), expected)

    def test_webcam_average_and_original_mode(self):
        crops = [np.full((48, 48), 42, np.uint8), np.arange(48 * 48, dtype=np.uint8).reshape(48, 48)]
        inputs, scores = self.predictor.predict(crops, 4, 50, "softmax", True)
        normalized = [normalize_lighting(crop) for crop in crops]
        expected = [m.predict(normalized, 4, 50)[1] for m in self.predictor.members]
        self.assertEqual(len(expected), 3)
        np.testing.assert_allclose(scores, np.mean(expected, axis=0))
        np.testing.assert_array_equal(inputs[0], np.where(overlay(4, 50)[0], 127, 128))
        raw, baseline = self.predictor.predict(crops, 0, 50, "softmax", False)
        np.testing.assert_array_equal(raw, np.stack(crops))
        np.testing.assert_allclose(baseline, self.predictor.single.predict(crops)[1])

    def test_mode_and_zoom_controls(self):
        args = demo.arguments([])
        self.assertTrue(args.enhanced)
        demo.controls(ord("c"), args)
        self.assertFalse(args.enhanced)
        self.assertEqual(args.method, "softmax")
        demo.controls(ord("e"), args)
        self.assertTrue(args.enhanced)
        for expected in (90, 80, 70, 100):
            demo.controls(ord("z"), args)
            self.assertEqual(args.crop, expected)
        self.assertEqual(demo.crop_box((10, 20, 100, 100), 80), (20, 36, 80, 80))
        for flags in (["--study"], ["--model", "cnn"], ["--seed", "42"], ["--method", "joint"]):
            self.assertFalse(demo.arguments(flags).enhanced)

    def test_face_limit_and_center(self):
        detector = Mock()
        detector.detectMultiScale.return_value = [(5, 5, 50, 50), (120, 90, 120, 120)]
        args = demo.arguments(["--max-faces", "1", "--no-mirror"])
        boxes = demo.face_boxes(self.frame[:, :, 0], detector, args)
        self.assertEqual(boxes, [(120, 90, 120, 120)])
        demo.controls(ord("f"), args)
        self.assertEqual(demo.face_boxes(self.frame[:, :, 0], detector, args), [(164, 84, 312, 312)])
        self.assertFalse(args.mirror)

    def test_pause_and_cleanup(self):
        args = demo.arguments(["--camera", "2", "--backend", "dshow", "--center", "--study"])
        camera = Mock()
        camera.read.return_value = (True, self.frame)
        keys = [ord(key) for key in " 4+cq"]
        with patch.object(cv2, "VideoCapture", return_value=camera) as capture, \
             patch.object(cv2, "namedWindow"), patch.object(cv2, "resizeWindow"), \
             patch.object(cv2, "imshow"), patch.object(cv2, "destroyAllWindows"), \
             patch.object(cv2, "waitKey", side_effect=keys), \
             patch.object(cv2, "getWindowProperty", return_value=1):
            demo.live(args, Mock(), self.predictor)
        capture.assert_called_once_with(2, cv2.CAP_DSHOW)
        camera.read.assert_called_once()
        camera.release.assert_called_once()
        self.assertEqual((args.mask, args.coverage, args.method), (4, 75, "logit"))

    def test_camera_failure_releases_device(self):
        camera = Mock()
        camera.isOpened.return_value = False
        with patch.object(cv2, "VideoCapture", return_value=camera), \
             patch.object(cv2, "destroyAllWindows"), self.assertRaisesRegex(RuntimeError, "camera 3"):
            demo.live(demo.arguments(["--camera", "3"]), Mock(), self.predictor)
        camera.release.assert_called_once()

    def test_landmark_controls_keep_study_separate(self):
        args = demo.arguments(["--study"])
        for key in "gr":
            demo.controls(ord(key), args)
        self.assertTrue(args.mesh and args.regions)
        self.assertFalse(args.enhanced or args.align)
        for key in "ecf":
            demo.controls(ord("a"), args)
            self.assertTrue(args.align and args.enhanced)
            self.assertFalse(args.center)
            demo.controls(ord(key), args)
            self.assertFalse(args.align)

    def test_aligned_crop_and_tracked_coverage(self):
        points = np.full((478, 2), 60, dtype=np.float32)
        points[[33, 133]] = (33, 32)
        points[[362, 263]] = (78, 42)
        points[[10, 152]] = [(55, 8), (60, 105)]
        points[[61, 291, 0, 17]] = [(38, 70), (77, 80), (55, 68), (55, 85)]
        points[[234, 454, 172, 397]] = [(12, 60), (101, 56), (18, 88), (92, 93)]
        face = Face(points, 100)
        aligned = transform(points, face.matrix)
        self.assertAlmostEqual(aligned[33, 1], aligned[263, 1], places=4)
        self.assertTrue((aligned >= 0).all() and (aligned < 48).all())
        self.assertEqual(face.image(self.frame[:, :, 0]).shape, (48, 48))
        for region in range(1, 5):
            area = int(face.mask(region, 100).sum())
            self.assertGreater(area, 0)
            for coverage in (25, 50, 75):
                self.assertEqual(face.mask(region, coverage).sum(), round(area * coverage / 100))
        hidden = face.mask(3, 50)
        inputs, _ = self.predictor.predict([self.frame[:48, :48, 0]], 3, 50, "softmax", True, [hidden])
        np.testing.assert_array_equal(inputs[0] == 127, hidden)

    def test_missing_landmarks_fall_back_to_detector(self):
        args = demo.arguments(["--align", "--mesh"])
        detector = Mock()
        detector.detectMultiScale.return_value = []
        tracker = Tracker(1)
        with patch.object(tracker, "open", side_effect=FileNotFoundError("no mesh")), patch("sys.stderr"):
            demo.compose(self.frame, args, detector, self.predictor, False, 0, tracker)
        detector.detectMultiScale.assert_called_once()
        self.assertFalse(args.align or args.mesh)
        self.assertEqual(tracker.error, "no mesh")

    @unittest.skipUnless(ASSET.exists() and FER_CSV.exists(),
                         "Optional integration test requires local Face Landmarker and FER2013")
    def test_real_mesh_is_display_only_and_reuses_paused_frame(self):
        with FER_CSV.open() as f:
            pixels = next(csv.DictReader(f))["pixels"]
        face = cv2.resize(np.fromstring(pixels, sep=" ", dtype=np.uint8).reshape(48, 48),
                          (320, 320), interpolation=cv2.INTER_CUBIC)
        image = cv2.copyMakeBorder(face, 110, 110, 300, 300, cv2.BORDER_REPLICATE)
        frame = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        tracker = Tracker(1)
        self.addCleanup(tracker.close)
        args = demo.arguments(["--center", "--study"])
        original = demo.compose(frame, args, None, self.predictor, True, 0, tracker)
        args.mesh = True
        grid = demo.compose(frame, args, None, self.predictor, True, 0, tracker)
        ts = tracker.timestamp
        self.assertGreaterEqual(len(tracker.points[0]), 468)
        args.regions = True
        regions = demo.compose(frame, args, None, self.predictor, True, 0, tracker)
        self.assertEqual(ts, tracker.timestamp)
        np.testing.assert_array_equal(original[:540, 920:], regions[:540, 920:])
        self.assertFalse(np.array_equal(original[:540, :920], grid[:540, :920]))
        self.assertFalse(np.array_equal(grid[:540, :920], regions[:540, :920]))

