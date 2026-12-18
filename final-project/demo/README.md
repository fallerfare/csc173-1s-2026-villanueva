# Webcam demo

On the prepared Windows machine, double-click [run_demo.cmd](run_demo.cmd) in this folder. From PowerShell in `final-project/demo`, use these commands to select the camera or check the installation.

```powershell
.\run_demo.cmd --check
.\run_demo.cmd --camera 0
.\run_demo.cmd --camera 1 --backend dshow --width 1280 --height 720 --fps 30
```

The first command checks the model, calibration heads and detector without opening the camera. For a new checkout, create a standalone environment once from this folder.

```powershell
python -m venv ..\.venv-demo
..\.venv-demo\Scripts\python.exe -m pip install -r requirements-demo.txt
.\run_demo.cmd --setup-mesh
.\run_demo.cmd --check --mesh
```

The last two commands prepare the optional [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker?tab=Python). Setup downloads Google's pretrained model to `data/face_landmarker.task` and verifies its checksum. The camera loop works offline. If upgrading an older demo environment, uninstall `opencv-python` before installing the updated requirements because the contrib build supplies the same `cv2` module.

## Controls

The [webcam demo](webcam_demo.py) runs locally on CPU using the [saved full runs](../outputs/full/runs/). It requires no dataset, notebook execution or retraining. Press **E** to switch between two modes.

- **Webcam** starts by default. It adjusts the brightness and contrast of the 48 × 48 face crop before applying the simulated covering. It averages raw softmax scores from Mini-Xception seeds 42, 43 and 44. This combination was added for the demo and was outside the reported experiments.
- **Study** uses one classifier with the notebook's original input scaling. Run `.\run_demo.cmd --study` for Mini-Xception seed 42. Selecting a `--model`, `--seed` or `--method` also starts Study mode. For example, `.\run_demo.cmd --model cnn --seed 43 --method logit` selects the Custom CNN with logit-only calibration. Use `--help` for all settings.

The label always shows the highest-scoring expression and its percentage, even when scores are low or close together. The sidebar shows all seven scores.

| Key | Action |
| --- | --- |
| G | Toggle the triangular face mesh |
| R | Toggle tracked outlines for eyes, nose, mouth and lower face |
| A | Toggle aligned cropping and landmark-based coverings in Webcam mode |
| 0 / 1 / 2 / 3 / 4 | Original / eyes / nose / mouth / lower face |
| + / − | Adjust coverage to 25%, 50% or 75% of the selected region |
| E | Toggle Webcam and Study modes |
| C | Enter Study mode at raw softmax, then cycle logit-only, joint and raw scores |
| Z | Cycle through 100%, 90%, 80% and 70% crop widths, retaining more of the lower face |
| F | Switch between automatic detection and a fixed center crop |
| M | Toggle mirroring |
| Space | Pause or resume the preview |
| Q / Esc | Release the camera and exit |

**Landmark demonstration.** Start with `.\run_demo.cmd --mesh --regions --align` or toggle each option during the demo. All three start off by default. **G** and **R** draw only on the preview. The region colors match keys **1–4**. With **A** off, simulated coverings still use the original grid. With **A** on, the tracker levels the eyes, crops around the face and positions the chosen covering using the detected features. The gray patch on the preview follows the mask in the model input. Coverage is a fraction of the tracked region inside the crop.

**A** switches to Webcam mode and turns off the fixed center crop. **E**, **C** and **F** turn alignment off. If tracking loses the face, press **A** again or use **F**. The study used fixed regions. Landmark-based crops and coverings are demonstration features, and their effect on accuracy remains untested. The demo requests landmarks only and leaves blendshape output disabled.

Use light from in front of the face. If hair or background fills much of the crop, pause and press **Z** to tighten it. Keep the eyes and mouth visible in the camera crop. The starting width is configurable with `--crop 90`. For a physical mask or sunglasses, try **F** if detection fails and position the face inside the gold square. This mode classifies whatever is inside the square, even an empty background. Joint scaling uses only the simulated overlay to compute visibility. With no overlay, it assumes full visibility. Use raw softmax or logit-only scaling for real accessories.

The demo does not record or upload frames. Pausing holds the current frame in memory and keeps the camera open. Use consenting participants. The study evaluated FER2013 images. Accuracy on live webcam footage remains unmeasured. The scores describe expression categories and cannot establish a person's feelings.

If a camera fails to open, close other camera apps, check Windows camera permissions for desktop apps, try another camera index or switch between `--backend dshow` and `--backend msmf`. Capture dimensions and FPS are requests that the device may adjust. For slower machines try `--width 640 --height 480 --max-faces 1`.

## Camera-free tests

Run this command in `final-project/demo` to test the controls, models, masks and camera cleanup.

```powershell
..\.venv-demo\Scripts\python.exe -m unittest test_webcam_demo
```

The optional integration test reads `../data/fer2013.csv` and `data/face_landmarker.task`. The launcher uses the environment at `../.venv-demo` and the saved classifiers in `../outputs/full/runs/`.
