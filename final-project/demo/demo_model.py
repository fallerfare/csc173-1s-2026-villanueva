"""Inference-only equivalents of the RegionAwareFER.ipynb models and masks."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

RUNS = Path(__file__).resolve().parents[1] / "outputs" / "full" / "runs"
LABELS = ("Anger", "Disgust", "Fear", "Happiness", "Sadness", "Surprise", "Neutral")
MODELS = {"mini_xception": "Mini-Xception", "cnn": "Custom CNN", "mobilenet": "MobileNetV3-Small"}
MASKS = ("Original", "Eyes", "Nose", "Mouth", "Lower face")
METHODS = ("softmax", "logit", "joint")


def conv(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
                         nn.BatchNorm2d(outputs), nn.ReLU())


def separable(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, inputs, 3, padding=1, groups=inputs, bias=False),
                         nn.Conv2d(inputs, outputs, 1, bias=False), nn.BatchNorm2d(outputs))


class XceptionBlock(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.main = nn.Sequential(separable(inputs, outputs), nn.ReLU(),
                                  separable(outputs, outputs), nn.MaxPool2d(3, 2, 1))
        self.skip = nn.Sequential(nn.Conv2d(inputs, outputs, 1, 2, bias=False),
                                  nn.BatchNorm2d(outputs))

    def forward(self, x):
        return torch.relu(self.main(x) + self.skip(x))


def backbone(name, dropout):
    if name == "mobilenet":
        from torchvision.models import mobilenet_v3_small
        model = mobilenet_v3_small(weights=None, num_classes=7, dropout=dropout)
        model.features[0][0] = nn.Conv2d(1, 16, 3, stride=2, padding=1, bias=False)
        return model
    if name == "mini_xception":
        layers = nn.Sequential(conv(1, 8), conv(8, 8), XceptionBlock(8, 16),
                               XceptionBlock(16, 32), XceptionBlock(32, 64), XceptionBlock(64, 128))
        channels = 128
    elif name == "cnn":
        layers = nn.Sequential(conv(1, 24), nn.MaxPool2d(2), conv(24, 48), nn.MaxPool2d(2),
                               conv(48, 96), nn.MaxPool2d(2))
        channels = 96
    else:
        raise ValueError(f"Unknown model {name}")
    return nn.Sequential(layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Dropout(dropout), nn.Linear(channels, 7))


def find_run(model, seed):
    choices = []
    for path in RUNS.glob("*/manifest.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if (record["status"] == "COMPLETED" and record["architecture"] == model
                and record["seed"] == seed and record["configuration"]["mode"] == "full"
                and record["run_id"] == path.parent.name):
            choices.append(record)
    if not choices:
        raise ValueError(f"No completed {model} run with seed {seed} under {RUNS}")
    return max(choices, key=lambda r: r["ended"])


def weights(record, relative):
    path = RUNS / record["run_id"] / relative
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["hashes"][relative]:
        raise ValueError(f"Checkpoint checksum mismatch for {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["run_id"] != record["run_id"]:
        raise ValueError(f"Checkpoint run mismatch for {path}")
    return state["weights"]


# Fixed 48 x 48 regions used for the four visibility inputs in the notebook.
REGION = np.full((48, 48), 3, dtype=np.uint8)
REGION[10:23, 6:42] = 0
REGION[23:33, 17:31] = 1
REGION[33:44, 11:37] = 2


@lru_cache(maxsize=16)
def overlay(mask, coverage):
    """Return the notebook's solid rectangle and its exact synthetic visibility."""
    hidden = np.zeros_like(REGION, dtype=bool)
    if mask:
        target = np.indices(REGION.shape)[0] >= 25 if mask == 4 else REGION == mask - 1
        y, x = np.where(target)
        distance = np.maximum(abs((y - y.mean()) / np.ptp(y)), abs((x - x.mean()) / np.ptp(x)))
        keep = np.argsort(distance, kind="stable")[:round(coverage / 100 * len(y))]
        hidden[y[keep], x[keep]] = True
    visible = 1 - np.bincount(REGION[hidden], minlength=4) / np.bincount(REGION.ravel())
    return hidden, torch.tensor(visible, dtype=torch.float32)


class Predictor:
    def __init__(self, model="mini_xception", seed=42):
        record = find_run(model, seed)
        self.run_id = record["run_id"]
        config = record["configuration"]
        self.net = backbone(model, config["dropout"])
        self.net.load_state_dict(weights(record, "best.pt"))
        self.net.eval()
        self.heads = {}
        for method, dims in (("logit", 7), ("joint", 11)):
            width = config["temperature_width"]
            head = nn.Module()
            head.net = nn.Sequential(nn.Linear(dims, width), nn.Tanh(), nn.Linear(width, 1))
            head.load_state_dict(weights(record, f"calibrators/{method}.pt"))
            self.heads[method] = head.net.eval()

    @torch.inference_mode()
    def predict(self, crops, mask=0, coverage=50, method="softmax"):
        """Batch faces as grayscale uint8 [N,48,48]. Return inputs and class probabilities."""
        hidden, visible = overlay(mask, coverage)
        inputs = np.stack(crops)
        inputs[:, hidden] = 127
        x = torch.from_numpy(inputs).unsqueeze(1).float().div_(127.5).sub_(1)
        z = self.net(x)
        if method != "softmax":
            features = z if method == "logit" else torch.cat((z, visible.expand(len(z), -1)), dim=1)
            temperature = nn.functional.softplus(self.heads[method](features)) + 0.001
            z = z / temperature
        return inputs, z.softmax(1).numpy()


def normalize_lighting(crop):
    """Center brightness and limit the gain on low-contrast webcam crops."""
    gain = min(1.7, 54 / max(float(crop.std()), 1.0))
    adjusted = (crop.astype(np.float32) - crop.mean()) * gain + 128
    return np.clip(adjusted, 0, 255).astype(np.uint8)


class DemoPredictor:
    """Keep the notebook's single-run path separate from webcam enhancements."""

    def __init__(self, model, seed):
        self.model = model
        self.seed = seed
        self.single = Predictor(model, seed)
        self.members = None

    def predict(self, crops, mask, coverage, method, enhanced, tracked_masks=None):
        if not enhanced:
            if tracked_masks is not None:
                raise ValueError("Tracked masks are only available in Webcam mode.")
            return self.single.predict(crops, mask, coverage, method)
        if self.members is None:
            self.members = [
                self.single if self.model == "mini_xception" and self.seed == seed
                else Predictor("mini_xception", seed)
                for seed in (42, 43, 44)
            ]
        # Normalize before adding the overlay to keep the same underlying image
        # across all mask choices on a paused frame.
        adjusted = [normalize_lighting(crop) for crop in crops]
        if tracked_masks is not None:
            for crop, hidden in zip(adjusted, tracked_masks, strict=True):
                crop[hidden] = 127
            mask = 0  # The tracked covering already replaced the notebook grid.
        results = [member.predict(adjusted, mask, coverage) for member in self.members]
        return results[0][0], np.mean([probs for _, probs in results], axis=0)
