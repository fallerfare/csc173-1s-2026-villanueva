"""Optional, local MediaPipe landmarks for the CSC173 webcam demo."""

from hashlib import sha256
from pathlib import Path
from time import monotonic_ns
from urllib.request import urlopen

import cv2
import numpy as np

ASSET = Path(__file__).resolve().parent / "data" / "face_landmarker.task"
URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"

# BGR colors for eyes, nose, mouth and lower face.
COLORS = [(244, 220, 60), (78, 204, 255), (171, 108, 255), (115, 218, 110)]


def model_bytes(download=False):
    if ASSET.is_file() and sha256(data := ASSET.read_bytes()).hexdigest() == SHA256:
        return data
    if not download:
        raise FileNotFoundError("Missing or invalid landmark model. Run run_demo.cmd --setup-mesh.")
    with urlopen(URL, timeout=60) as response:
        data = response.read()
    if sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected Face Landmarker checksum. Download was discarded.")
    ASSET.parent.mkdir(exist_ok=True)
    ASSET.write_bytes(data)
    return data


def transform(points, matrix):
    return cv2.transform(np.asarray(points, dtype=np.float32)[None], matrix)[0]


class Face:
    """Geometry in source pixels and in a face-aligned 48 x 48 image."""

    def __init__(self, points, crop):
        self.points = points
        left, right = points[[33, 133]].mean(0), points[[362, 263]].mean(0)
        dx, dy = right - left
        angle = np.degrees(np.arctan2(dy, dx))
        eyes = (left + right) / 2
        # Level the eyes, then center the full face so a turned head keeps its chin.
        self.matrix = cv2.getRotationMatrix2D(tuple(map(float, eyes)), float(angle), 1.)
        upright = transform(points, self.matrix)
        lo, hi = upright.min(0), upright.max(0)
        self.size = max(float((hi - lo).max()) * 1.10, 1.)
        self.matrix[:, 2] -= (lo + hi) / 2
        self.matrix *= 48 / self.size
        self.matrix[:, 2] += 23.5
        # Zoom about the same lower-face anchor used by the original demo.
        self.matrix[:, 2] -= np.array([24., 38.4]) * (1 - crop / 100)
        self.matrix *= 100 / crop
        self.inverse = cv2.invertAffineTransform(self.matrix)
        self.outline = transform([[0, 0], [47, 0], [47, 47], [0, 47]], self.inverse)
        self.box = cv2.boundingRect(self.outline)
        p = transform(points, self.matrix)

        def bounds(ids, pad):
            lo, hi = p[ids].min(0) - pad, p[ids].max(0) + pad
            return np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]], np.float32)

        self.regions = [
            bounds([33, 263, 159, 386, 145, 374, 105, 334], 2),
            bounds([6, 98, 327, 2], 1),
            bounds([61, 291, 0, 17], 2),
            cv2.convexHull(p[[116, 345, 454, 397, 365, 379, 400, 152, 176, 150, 136, 172, 234]])[:, 0],
        ]

    def image(self, gray):
        # Oversample before area reduction to avoid aliasing fine details.
        matrix = self.matrix * 3
        matrix[:, 2] += 1  # Each 48 x 48 pixel is centered in a 3 x 3 block.
        large = cv2.warpAffine(gray, matrix, (144, 144),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.resize(large, (48, 48), interpolation=cv2.INTER_AREA)

    def mask(self, region, coverage):
        """Select the requested fraction of the tracked region inside the crop."""
        hidden = np.zeros((48, 48), np.uint8)
        if not region:
            return hidden.astype(bool)
        cv2.fillConvexPoly(hidden, np.rint(self.regions[region - 1]).astype(np.int32), 1)
        y, x = np.where(hidden)
        if len(y):
            distance = np.maximum(abs((x - x.mean()) / max(np.ptp(x), 1)),
                                  abs((y - y.mean()) / max(np.ptp(y), 1)))
            discard = np.argsort(distance, kind="stable")[round(len(y) * coverage / 100):]
            hidden[y[discard], x[discard]] = 0
        return hidden.astype(bool)


class Tracker:
    """Load the model on first use. Hold a single result while the frame is paused."""

    def __init__(self, max_faces):
        self.max_faces = max_faces
        self.task = self.previous = None
        self.error = None
        self.timestamp = -1

    def open(self):
        import mediapipe as mp

        vision = mp.tasks.vision
        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=model_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=self.max_faces,
            output_face_blendshapes=False,
        )
        edges = vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION
        self.edges = np.array(sorted({tuple(sorted((e.start, e.end))) for e in edges}))
        self.mp = mp
        self.task = vision.FaceLandmarker.create_from_options(options)

    def detect(self, frame, source, args):
        if self.task is None:
            self.open()
        if self.previous is not frame or self.mirrored != args.mirror:
            rgb = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            if w > 960:
                rgb = cv2.resize(rgb, (960, round(h * 960 / w)), interpolation=cv2.INTER_AREA)
            image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
            self.timestamp = max(self.timestamp + 1, monotonic_ns() // 1_000_000)
            result = self.task.detect_for_video(image, self.timestamp)
            self.points = [np.array([(p.x * w, p.y * h) for p in face], np.float32)
                           for face in result.face_landmarks]
            self.previous, self.mirrored = frame, args.mirror
        return sorted((Face(p, args.crop) for p in self.points), key=lambda f: -f.size)

    def draw(self, view, faces, scale, args):
        def pixels(points):
            return np.rint(points * scale).astype(np.int32)

        if args.mesh:
            # Render on a separate layer. The CNN never sees the grid lines.
            layer = view.copy()
            for face in faces:
                cv2.polylines(layer, pixels(face.points)[self.edges], False,
                              (244, 242, 192), 1, cv2.LINE_AA)
            cv2.addWeighted(layer, .54, view, .46, 0, dst=view)
        for face in faces:
            if args.regions:
                for i in (3, 0, 1, 2):
                    poly = pixels(transform(face.regions[i], face.inverse))
                    cv2.polylines(view, [poly], True, COLORS[i],
                                  3 if i + 1 == args.mask else 2, cv2.LINE_AA)
            if args.align and args.mask:
                # Project the actual array sent to the CNN back onto the preview.
                hidden = face.mask(args.mask, args.coverage).astype(np.uint8)
                contours, _ = cv2.findContours(hidden, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    poly = pixels(transform(contour[:, 0], face.inverse))
                    cv2.fillPoly(view, [poly], (127, 127, 127))
                    cv2.polylines(view, [poly], True, COLORS[args.mask - 1], 1, cv2.LINE_AA)

    def close(self):
        if self.task is not None:
            self.task.close()
        self.task = self.previous = None

