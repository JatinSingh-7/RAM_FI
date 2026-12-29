"""Pinned, frozen classifiers and window-level evidence extraction."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

import numpy as np
import torch
from PIL import Image


@dataclass(frozen=True)
class Specialist:
    name: str
    kind: str
    repo: str
    revision: str
    fake_index: int
    labels: tuple[str, str]
    license: str

    def __post_init__(self):
        if (
            self.kind not in ("image", "audio", "video")
            or self.fake_index not in (0, 1)
            or len(self.labels) != 2
            or not self.license
            or not self.name
            or not re.fullmatch("[a-f0-9]{40}", self.revision)
        ):
            raise ValueError(
                "Provide a pinned binary classifier and verified label mapping"
            )


VISION = Specialist(
    "vit",
    "image",
    "prithivMLmods/Deep-Fake-Detector-v2-Model",
    "3a99ae26f52c7ac7c3a53103b6cf3a8b617f7093",
    1,
    ("Realism", "Deepfake"),
    "apache-2.0",
)
VOICE = Specialist(
    "wav2vec2",
    "audio",
    "MelodyMachine/Deepfake-audio-detection",
    "8fa126974c64f5ba601484de0446ddf1839f58f9",
    0,
    ("fake", "real"),
    "apache-2.0",
)


class FrozenClassifier:
    def __init__(self, spec, device="cpu", offline=False):
        from transformers import (
            AutoFeatureExtractor,
            AutoImageProcessor,
            AutoModelForAudioClassification,
            AutoModelForImageClassification,
            AutoModelForVideoClassification,
        )

        self.spec = spec
        self.device = device
        params = dict(
            revision=spec.revision, local_files_only=offline, trust_remote_code=False
        )
        model_cls = {
            "image": AutoModelForImageClassification,
            "audio": AutoModelForAudioClassification,
            "video": AutoModelForVideoClassification,
        }[spec.kind]
        processor_cls = (
            AutoFeatureExtractor if spec.kind == "audio" else AutoImageProcessor
        )
        options = {} if spec.kind == "audio" else {"use_fast": False}
        self.processor = processor_cls.from_pretrained(spec.repo, **params, **options)
        model, info = model_cls.from_pretrained(
            spec.repo, use_safetensors=True, output_loading_info=True, **params
        )
        if info["missing_keys"] or info["mismatched_keys"]:
            raise ValueError(f"Incomplete model weights for {spec.name}")
        if model.config.id2label != dict(enumerate(spec.labels)):
            raise ValueError(f"Checkpoint label mismatch for {spec.name}")
        self.model = model.eval().requires_grad_(False).to(device)

    @torch.inference_mode()
    def __call__(self, frames, audio):
        if self.spec.kind == "audio":
            if audio is None or len(audio) < 4000:
                return None
            if self.processor.sampling_rate != 16000:
                raise ValueError("Expected a 16 kHz model")
            rms = float(np.sqrt(np.mean(audio**2)))
            if rms < 1e-4:
                return None
            quality = float(
                np.clip((20 * np.log10(rms) + 65) / 40, 0, 1)
                * (1 - np.mean(np.abs(audio) >= 0.999))
            )
            batch = self.processor(audio, sampling_rate=16000, return_tensors="pt")
        else:
            if not frames:
                return None
            images = [Image.fromarray(rgb) for _, rgb in frames]
            if self.spec.kind == "video":
                n = self.model.config.num_frames
                if len(images) < n:
                    return None
                images = [
                    images[i] for i in np.linspace(0, len(images) - 1, n, dtype=int)
                ]
            quality = float(
                np.mean(
                    [
                        min(1, min(im.size) / 224)
                        * min(1, float(np.asarray(im.convert("L")).std()) / 35)
                        for im in images
                    ]
                )
            )
            batch = self.processor(images, return_tensors="pt")
        result = self.model(**batch.to(self.device), output_hidden_states=True)
        k = self.spec.fake_index
        logits = result.logits.float()
        odds = logits[:, k] - logits[:, 1 - k]
        h = result.hidden_states[-1].float()
        h = h.mean(tuple(range(h.ndim - 1)))
        descriptor = torch.nn.functional.adaptive_avg_pool1d(
            h[None, None], 32
        ).flatten()
        descriptor = torch.nn.functional.normalize(descriptor, dim=0)
        feature = [
            odds.mean().item(),
            quality,
            odds.std(unbiased=False).item(),
            *descriptor.cpu().tolist(),
        ]
        if not np.isfinite(feature).all():
            raise ValueError("Non-finite model output")
        return feature, odds.cpu().tolist()

    def occlusion(self, image, cells=4):
        """Compare log odds to a grid of mean-color patch replacements."""
        if self.spec.kind != "image":
            raise ValueError("Only valid for image classifiers")
        baseline = self([(0.0, image)], None)[1][0]
        h, w = image.shape[:2]
        fill = np.mean(image, axis=(0, 1)).astype(np.uint8)
        matrix = np.empty((cells, cells), dtype=float)
        for i in range(cells):
            probes = []
            for j in range(cells):
                masked = image.copy()
                masked[
                    i * h // cells : (i + 1) * h // cells,
                    j * w // cells : (j + 1) * w // cells,
                ] = fill
                probes.append((0.0, masked))
            matrix[i] = baseline - np.array(self(probes, None)[1])
        return matrix


class Panel:
    def __init__(self, specs=(VISION, VOICE), device="cpu", offline=False):
        if not specs or len({s.name for s in specs}) != len(specs):
            raise ValueError("Specialists must have unique names")
        self.specs = specs
        self.device = device
        self.offline = offline
        self.loaded = {}

    @property
    def widths(self):
        return {spec.name: 35 for spec in self.specs}

    def config(self):
        return [asdict(s) for s in self.specs]

    def run(self, frames, audio):
        features, traces, self.details = {}, {}, {}
        for spec in self.specs:
            if (spec.kind == "audio" and audio is None) or (
                spec.kind != "audio" and not frames
            ):
                continue
            try:
                if spec.name not in self.loaded:
                    self.loaded[spec.name] = FrozenClassifier(
                        spec, self.device, self.offline
                    )
                pair = self.loaded[spec.name](frames, audio)
                self.details[spec.name] = {
                    "status": "OK" if pair is not None else "LOW_QUALITY"
                }
            except Exception as exc:
                self.details[spec.name] = {
                    "status": "UNAVAILABLE",
                    "reason": type(exc).__name__,
                }
                continue
            if pair is not None:
                features[spec.name], traces[spec.name] = pair
        return features, traces
