"""Live FER2013 demo. Run python webcam_demo.py --help for camera settings."""

import argparse
import sys
from time import monotonic

import cv2
import numpy as np
import torch

if __package__:
    from .demo_model import LABELS, MASKS, METHODS, MODELS, DemoPredictor
    from .face_landmarks import COLORS, Tracker, model_bytes
else:
    from demo_model import LABELS, MASKS, METHODS, MODELS, DemoPredictor
    from face_landmarks import COLORS, Tracker, model_bytes

WINDOW = "CSC173 - Facial expression recognition"
BACKENDS = {"auto": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}
WHITE, GOLD, GRAY = (248, 248, 248), (89, 205, 255), (193, 191, 190)
BURGUNDY = (35, 28, 118)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--camera", type=int, default=0, help="Local camera index")
    parser.add_argument("--backend", choices=BACKENDS, default="auto", help="Capture backend")
    parser.add_argument("--width", type=int, default=1280, help="Requested camera width")
    parser.add_argument("--height", type=int, default=720, help="Requested camera height")
    parser.add_argument("--fps", type=int, default=30, help="Requested capture rate")
    parser.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=True, help="Mirror the input")
    parser.add_argument("--center", action="store_true", help="Use a manual center crop instead of detection")
    parser.add_argument("--mesh", action="store_true", help="Show the facial wireframe (G)")
    parser.add_argument("--regions", action="store_true", help="Outline the four tracked facial regions (R)")
    parser.add_argument("--align", action="store_true", help="Use eye-level crops and tracked masks in Webcam mode (A)")
    parser.add_argument("--setup-mesh", action="store_true", help="Download and verify the landmark model, then exit")
    parser.add_argument("--max-faces", type=int, default=4, help="Maximum faces, largest first")
    parser.add_argument("--study", action="store_true", help="Start with a single unmodified study run")
    parser.add_argument("--model", choices=MODELS, help="Select a study classifier (normally mini_xception)")
    parser.add_argument("--seed", type=int, choices=[42, 43, 44], help="Select a study seed (normally 42)")
    parser.add_argument("--method", choices=METHODS, help="Select a study probability method (normally softmax)")
    parser.add_argument("--crop", type=int, choices=[100, 90, 80, 70], default=100,
                        help="Percentage of the face box width to retain")
    parser.add_argument("--mask", type=int, choices=range(5), default=0, help="0 original, 1 eyes, 2 nose, 3 mouth, 4 lower face")
    parser.add_argument("--coverage", type=int, choices=[25, 50, 75], default=50, help="Percent of target region")
    parser.add_argument("--check", action="store_true", help="Check inference without opening a camera or window")
    args = parser.parse_args(argv)
    args.enhanced = not (args.study or args.model or args.seed or args.method)
    if args.align and (args.center or not args.enhanced):
        parser.error("--align requires Webcam mode without --center or a study model selection.")
    args.model = args.model or "mini_xception"
    args.seed = args.seed or 42
    args.method = args.method or "softmax"
    if args.camera < 0 or min(args.width, args.height, args.fps, args.max_faces) < 1:
        parser.error("Use a nonnegative camera index and positive dimensions, FPS and face limit.")
    return args


def crop_box(box, percent):
    """Optional zoom anchored near the mouth to trim excess hair/background."""
    x, y, w, h = box
    dw, dh = round(w * (100 - percent) / 100), round(h * (100 - percent) / 100)
    return x + dw // 2, y + round(.8 * dh), w - dw, h - dh


def face_boxes(gray, detector, args):
    h, w = gray.shape
    if args.center:
        side = round(min(h, w) * 0.65)
        return [crop_box(((w - side) // 2, (h - side) // 2, side, side), args.crop)]
    scale = min(1.0, 640 / w)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    boxes = detector.detectMultiScale(cv2.equalizeHist(small), scaleFactor=1.12,
                                      minNeighbors=5, minSize=(45, 45))
    largest = sorted(boxes, key=lambda box: box[2] * box[3], reverse=True)[:args.max_faces]
    return [crop_box(tuple(round(v / scale) for v in box), args.crop) for box in largest]


def prediction_label(probs):
    top = probs.argmax()
    return f"{LABELS[top]}  {probs[top]:.0%}"


def text(img, label, x, y, size=0.55, color=WHITE, bold=1):
    cv2.putText(img, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, bold, cv2.LINE_AA)


def compose(frame, args, detector, predictor, paused, fps, tracker):
    """Prepare one preview. The camera frame remains untouched when paused."""
    src = cv2.flip(frame, 1) if args.mirror else frame
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    faces = []
    if args.mesh or args.regions or args.align:
        try:
            faces = tracker.detect(frame, src, args)
            tracker.error = None
        except (ImportError, OSError, ValueError, RuntimeError, cv2.error) as error:
            tracker.error = str(error)
            print(f"Landmarks unavailable: {error}", file=sys.stderr)
            tracker.close()
            args.mesh = args.regions = args.align = False
    else:
        tracker.previous = None
    boxes = [face.box for face in faces] if args.align else face_boxes(gray, detector, args)
    canvas = np.full((704, 1280, 3), (31, 28, 28), np.uint8)
    h, w = gray.shape
    scale = min(920 / w, 540 / h)
    dw, dh = round(w * scale), round(h * scale)
    left, top = (920 - dw) // 2, (540 - dh) // 2
    view = canvas[top:top+dh, left:left+dw]
    view[:] = cv2.resize(src, (dw, dh))
    if faces:
        tracker.draw(view, faces, scale, args)
    canvas[:540, 920:] = (43, 38, 38)
    text(canvas, "EXPRESSION SCORES", 944, 36, .67, WHITE, 2)
    if boxes:
        tracked_masks = None
        if args.align:
            crops = [face.image(gray) for face in faces]
            tracked_masks = [face.mask(args.mask, args.coverage) for face in faces]
        else:
            crops = [cv2.resize(gray[y:y+bh, x:x+bw], (48, 48), interpolation=cv2.INTER_AREA)
                     for x, y, bw, bh in boxes]
        inputs, scores = predictor.predict(crops, args.mask, args.coverage, args.method,
                                          args.enhanced, tracked_masks)
        for i, ((x, y, bw, bh), probs) in enumerate(zip(boxes, scores)):
            x1, y1 = left + round(x * scale), top + round(y * scale)
            x2, y2 = left + round((x + bw) * scale), top + round((y + bh) * scale)
            color = GOLD if i == 0 else WHITE
            if args.align:
                outline = np.rint(faces[i].outline * scale).astype(np.int32)
                cv2.polylines(view, [outline], True, color, 2, cv2.LINE_AA)
            else:
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label = prediction_label(probs)
            width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .59, 2)[0][0] + 18
            x1 = max(0, min(x1, 918 - width))
            y1 = max(0, y1 - 31 if y1 > 32 else y1)
            cv2.rectangle(canvas, (x1, y1), (x1 + width, y1 + 30), BURGUNDY, -1)
            text(canvas, label, x1+8, y1+21, .59, color, 2)
        for x, crop, label in [(944, crops[0], "Camera crop"), (1110, inputs[0], "Model input")]:
            canvas[64:208, x:x+144] = cv2.resize(crop, (144, 144), interpolation=cv2.INTER_NEAREST)[:, :, None]
            text(canvas, label, x, 232, .52, GRAY)
        for j, (label, prob) in enumerate(zip(LABELS, scores[0])):
            y = 276 + j * 36
            color = GOLD if j == scores[0].argmax() else WHITE
            text(canvas, label, 944, y, .53, color)
            canvas[y-11:y-2, 1048:1184] = (81, 76, 76)
            canvas[y-11:y-2, 1048:1048+round(136*prob)] = color
            text(canvas, f"{prob:5.1%}", 1192, y, .49, color)
        source = "Aligned" if args.align else "Fixed center" if args.center else "Largest face"
        text(canvas, f"{source}   |   Crop {args.crop}%", 944, 523, .48, GRAY)
    else:
        text(canvas, "Looking for a face", 944, 215, .75, GOLD, 2)
        text(canvas, "Face the camera in good light.", 944, 259, .55)
        hint = "Press A to align to the mesh." if faces and args.enhanced else "Press F for a fixed center crop."
        text(canvas, hint, 944, 290, .53)
    state = "PAUSED" if paused else f"LIVE  {fps:.0f} FPS"
    mask = f"{MASKS[args.mask]} {args.coverage}%" if args.mask else "Original"
    if args.enhanced:
        mode = "Webcam   |   Mini-Xception x3 + lighting"
    else:
        method = {"softmax": "Raw softmax", "logit": "Logit scaling", "joint": "Joint (synthetic visibility)"}[args.method]
        mode = f"Study   |   {MODELS[args.model]} / {args.seed}   |   {method}"
    canvas[540:584] = BURGUNDY
    text(canvas, f"{state}   Cam {args.camera}   |   {mask}   |   {mode}", 20, 569, .59, WHITE, 2)
    for x, key, label, active in [(20, "G", "Mesh", args.mesh), (185, "R", "Regions", args.regions),
                                   (380, "A", "Align + track", args.align)]:
        text(canvas, f"{key}  {label}  {'ON' if active else 'OFF'}", x, 613, .53,
             GOLD if active else GRAY, 2 if active else 1)
    if tracker.error:
        text(canvas, "Landmarks unavailable. Try run_demo.cmd --setup-mesh", 635, 613, .52, GOLD)
    elif not faces and (args.mesh or args.regions or args.align):
        text(canvas, "Waiting for facial landmarks", 635, 613, .52, GOLD)
    else:
        text(canvas, "Tracked masks" if args.align else "Fixed masks", 635, 613, .52)
        text(canvas, "Local only   /   No recording", 948, 613, .52, GRAY)
    text(canvas, "0 Original", 20, 651)
    for j, (x, name) in enumerate(zip((145, 250, 360, 485), MASKS[1:])):
        text(canvas, f"{j+1} {name}", x, 651, .55, COLORS[j] if args.regions else WHITE)
    text(canvas, "+/- Coverage     E Webcam/Study     C Calibration     Z Zoom", 655, 651)
    text(canvas, "F Center    M Mirror    Space Pause    Q Exit       |       Expression labels only. Scores do not establish feelings.", 20, 686, .51, GRAY)
    return canvas


def controls(key, args):
    if ord("0") <= key <= ord("4"):
        args.mask = key - ord("0")
    elif key in (ord("+"), ord("="), ord("-")):
        args.coverage = max(25, min(75, args.coverage + (-25 if key == ord("-") else 25)))
    elif key in (ord("m"), ord("M")):
        args.mirror = not args.mirror
    elif key in (ord("f"), ord("F")):
        args.center = not args.center
        args.align = False
    elif key in (ord("g"), ord("G")):
        args.mesh = not args.mesh
    elif key in (ord("r"), ord("R")):
        args.regions = not args.regions
    elif key in (ord("a"), ord("A")):
        args.align = not args.align
        if args.align:
            args.enhanced, args.center = True, False
    elif key in (ord("z"), ord("Z")):
        args.crop = 100 if args.crop == 70 else args.crop - 10
    elif key in (ord("e"), ord("E")):
        args.enhanced = not args.enhanced
        args.align = False
    elif key in (ord("c"), ord("C")):
        args.align = False
        if args.enhanced:
            args.enhanced = False
            args.method = "softmax"
        else:
            args.method = METHODS[(METHODS.index(args.method) + 1) % len(METHODS)]


def live(args, detector, predictor):
    tracker = Tracker(args.max_faces)
    camera = cv2.VideoCapture(args.camera, BACKENDS[args.backend])
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Cannot open camera {args.camera}. Close other camera apps, check camera "
                               "permissions, or try --camera 1 or --backend dshow.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        camera.set(cv2.CAP_PROP_FPS, args.fps)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1152, 634)
        paused, fps, last = False, 0, monotonic()
        while True:
            if not paused:
                ok, frame = camera.read()
                if not ok or frame is None:
                    raise RuntimeError("Camera returned no frame. Try --width 640 --height 480 or another --backend.")
                now = monotonic()
                fps = .9 * fps + .1 / max(now - last, .001)
                last = now
            cv2.imshow(WINDOW, compose(frame, args, detector, predictor, paused, fps, tracker))
            key = cv2.waitKey(30 if paused else 1) & 255
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == 32:
                paused = not paused
                last = monotonic()
            else:
                controls(key, args)
    finally:
        camera.release()
        cv2.destroyAllWindows()
        tracker.close()


def main():
    args = arguments()
    if args.setup_mesh:
        model_bytes(download=True)
        print("Face Landmarker model verified. Start with --mesh or press G.")
        return
    torch.set_num_threads(2)
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if detector.empty():
        raise RuntimeError("OpenCV's frontal face detector is missing. Reinstall opencv-python.")
    predictor = DemoPredictor(args.model, args.seed)
    print(f"Study mode: {MODELS[args.model]} / seed {args.seed} / run {predictor.single.run_id}", flush=True)
    if args.enhanced:
        print("Starting in webcam mode: lighting normalization and Mini-Xception seeds 42, 43, 44.", flush=True)
    if args.check:
        if args.mesh or args.regions or args.align:
            tracker = Tracker(args.max_faces)
            try:
                blank = np.zeros((240, 320, 3), np.uint8)
                tracker.detect(blank, blank, args)
                print("Face Landmarker inference ready.")
            finally:
                tracker.close()
        sample = np.arange(48 * 48, dtype=np.uint8).reshape(48, 48)
        for method, enhanced in [(m, False) for m in METHODS] + [("softmax", True)]:
            _, scores = predictor.predict([sample], 4, 50, method, enhanced)
            if scores.shape != (1, 7) or not np.isclose(scores.sum(), 1):
                raise RuntimeError("Invalid output from " + method)
        print("Detector, webcam ensemble and study modes ready. No camera was opened.")
    else:
        live(args, detector, predictor)


if __name__ == "__main__":
    try:
        main()
    except (ImportError, OSError, ValueError, RuntimeError, cv2.error, KeyError) as error:
        sys.exit(f"Demo error: {error}")
    except KeyboardInterrupt:
        pass
