"""Local-only research specialists. Model files are never sourced from a case."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from scipy.special import expit

from .evidence import sha256
from .specialists import Panel, Specialist

GEND = Specialist(
    "gend_pe",
    "image",
    "yermandy/GenD_PE_L",
    "4fd5a38cf071af2640d314110826ed5cd25cab88",
    1,
    ("real", "fake"),
    "MIT",
)
AASIST = Specialist(
    "aasist_l",
    "audio",
    "clovaai/aasist",
    "a04c9863f63d44471dde8a6abcb3b082b07cd1d1",
    0,
    ("spoof", "bonafide"),
    "MIT",
)
HASHES = {
    "aasist/data_utils.py": "788c9151e7f9c072dea09bab661ff77bf855b0b99edf9b79bcaa69daa1151192",
    "aasist/models/AASIST.py": "9e0d3e80937dd0577beea7883098465a479da23a198ebc0d712abcc59b0bec50",
    "aasist/config/AASIST-L.conf": "9e2e2610b2260b421bf2083646dde4747a6a5cdd138015066d83bc61b6b214cf",
    "aasist/models/weights/AASIST-L.pth": "814331d088032bb4c3fa61cc014789eadeed464209dd094ab3a2dd6ffbdce27a",
    "aasist/models/weights/AASIST.pth": "51d2d9cf0738172f61e2a384ec50a54a55363240f67c971ed55a92435bc1a1c0",
    "GenD/src/hf/modeling_gend.py": "4b76b83df8d0f5c59082e97ececeb67735eb79a1fa0fc09d9299710179b75ad0",
    "pe/config.json": "c04ccdd62714a25884a65dde2086fd740006159455be4afb200c78808bc8ea67",
    "pe/model.safetensors": "e2367f8db3a6b76f8d5cc5857f1ed0ea0993b33c9e1f428d3b06e5ca95de2213",
    "yunet.onnx": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
}
WEIGHTS = {
    "gend_pe": "pe/model.safetensors",
    "aasist_l": "aasist/models/weights/AASIST-L.pth",
}


def asset(name: str) -> Path:
    path = Path(os.getenv("RAM_FI_MODELS", "checkpoints")) / name
    if not path.is_file() or sha256(path) != HASHES[name]:
        raise ValueError(f"Missing or mismatched {name}")
    return path


def module(name):
    spec = importlib.util.spec_from_file_location(Path(name).stem, asset(name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def packed(hidden, logits, fake, quality):
    raw = logits.detach().float().cpu().numpy()
    odds = raw[:, fake] - raw[:, 1 - fake]
    desc = torch.nn.functional.adaptive_avg_pool1d(
        hidden.float().mean(0)[None, None], 32
    )
    desc = torch.nn.functional.normalize(desc.flatten(), dim=0)
    p = expit(odds)
    stats = [float(f(p)) for f in (np.mean, np.max, np.median, np.std)]
    stats += [float(np.quantile(p, 0.9)), float(p[-1] - p[0])]
    feature = [
        float(odds.mean()),
        quality,
        float(odds.std()),
        *desc.cpu().tolist(),
        *stats,
    ]
    if not np.isfinite(feature).all():
        raise ValueError("Nonfinite expert response")
    return feature, odds.tolist(), raw.tolist()


class Aasist:
    def __init__(self, device):
        config = json.loads(asset("aasist/config/AASIST-L.conf").read_text())[
            "model_config"
        ]
        self.length = config["nb_samp"]
        self.pad = module("aasist/data_utils.py").pad
        self.model = module("aasist/models/AASIST.py").Model(config)
        self.model.load_state_dict(
            torch.load(
                asset(WEIGHTS[AASIST.name]), map_location="cpu", weights_only=True
            )
        )
        self.model.eval().to(device)
        self.device = device

    @torch.inference_mode()
    def run(self, frames, audio, detail):
        if len(audio) < 4000 or np.mean(audio**2) < 1e-8:
            detail["reason"] = "short_or_silent"
            return None
        # Include a tail-aligned crop for windows longer than the official length.
        tail = max(0, len(audio) - self.length)
        offsets = sorted(set(range(0, tail, self.length // 2)) | {tail})
        scores = []
        for offset in offsets:
            chunk = audio[offset:offset+self.length]
            samples = self.pad(chunk, self.length) if len(chunk) < self.length else chunk
            scores.append(
                self.model(torch.as_tensor(samples, device=self.device).float()[None])
            )
        h, logits = [torch.cat(z) for z in zip(*scores)]
        detail.update(
            sample_offsets=offsets,
            consumed_samples=min(self.length, len(audio)),
            repeated_padding=len(audio) < self.length,
        )
        quality = float(
            min(1, len(audio) / self.length) * (1 - np.mean(abs(audio) >= 0.999))
        )
        return packed(h, logits, 0, quality)


def iou(a, b):
    area = lambda r: max(0, r[2] - r[0]) * max(0, r[3] - r[1])
    intersection = area(
        [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]
    )
    return intersection / max(1, area(a) + area(b) - intersection)


class GenD:
    def __init__(self, device):
        import cv2
        import timm
        from safetensors.torch import load_file

        self.detector = cv2.FaceDetectorYN.create(
            str(asset("yunet.onnx")), "", (320, 320), 0.75
        )
        gend = module("GenD/src/hf/modeling_gend.py")
        config = gend.GenDConfig.from_json_file(str(asset("pe/config.json")))
        weights = load_file(str(asset(WEIGHTS[GEND.name])))
        # A complete state dict already includes every backbone parameter.
        # Suppress the redundant timm base download during construction only.
        factory = timm.create_model

        def local_model(name, **kw):
            kw["pretrained"] = False
            return factory(name, **kw)

        with patch.object(timm, "create_model", local_model):
            self.model = gend.GenD(config)
        self.model.load_state_dict(weights, strict=True, assign=True)
        self.model.eval().to(device)
        self.device = device
        self.reset()

    def reset(self):
        self.cache = {}
        self.tracks = {}
        self.counter = 0

    def faces(self, t, rgb):
        import cv2

        h, w = rgb.shape[:2]
        self.detector.setInputSize((w, h))
        rows = self.detector.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1]
        used = set()
        for row in [] if rows is None else rows:
            x, y, bw, bh = map(float, row[:4])
            box = [x, y, x + bw, y + bh]
            if min(bw, bh) < 20:
                continue
            overlap, track = max(
                (
                    (iou(box, prev), k)
                    for k, (stamp, prev) in self.tracks.items()
                    if k not in used and 0 <= t - stamp <= 1
                ),
                default=(0, None),
            )
            if overlap < 0.25:
                self.counter += 1
                track = self.counter
            self.tracks[track] = (t, box)
            used.add(track)
            # Same five-point destination and context as GenD detector.align_face.
            points = row[4:14].reshape(5, 2)
            dst = np.array(
                [[0.34, 0.46], [0.66, 0.46], [0.5, 0.64], [0.37, 0.82], [0.63, 0.82]],
                np.float32,
            )
            a, b = np.triu_indices(5, 1)
            distances = lambda p: np.linalg.norm(p[a] - p[b], axis=1)
            side = round(float(np.mean(distances(points) / distances(dst))) * 1.3)
            if not 16 <= side <= 2 * max(w, h):
                continue
            transform = cv2.estimateAffinePartial2D(
                points, (dst + 0.15) * side / 1.3, method=cv2.LMEDS
            )[0]
            if transform is None:
                continue
            crop = cv2.warpAffine(rgb, transform, (side, side))
            yield (
                crop,
                dict(
                    track=track,
                    box=box,
                    time=t,
                    frame_size=[w, h],
                    confidence=float(row[-1]),
                    track_iou=overlap,
                    visible_fraction=min(1, bh / h),
                ),
            )

    @torch.inference_mode()
    def run(self, frames, audio, detail):
        observations = []
        for t, rgb in frames:
            if t not in self.cache:
                results = []
                crops = list(self.faces(t, rgb))
                if not crops:
                    crops = [(rgb, dict(time=t, track=None, context_only=True))]
                for crop, info in crops:
                    extractor = self.model.feature_extractor
                    x = (
                        extractor.preprocess(Image.fromarray(crop))
                        .unsqueeze(0)
                        .to(self.device)
                    )
                    h = extractor(x)
                    results.append((h.cpu(), self.model.model(h).cpu(), info))
                self.cache[t] = results
            observations.extend(self.cache[t])
        h, s, info = zip(*observations)
        detail["observations"] = list(info)
        detail["face_count"] = sum(r["track"] is not None for r in info)
        quality = np.mean(
            [
                r.get("confidence", 0.15) * min(1, r.get("visible_fraction", 0.25) * 3)
                for r in info
            ]
        )
        return packed(torch.cat(h), torch.cat(s), 1, float(quality))


class ResearchPanel(Panel):
    """Cache the backbones across files. Reset all identity-free tracks at each file."""

    def __init__(self, device="cpu"):
        super().__init__((GEND, AASIST), device, True)
        self.failed = {}

    @property
    def widths(self):
        return {"gend_pe": 41, "aasist_l": 41}

    def begin(self):
        if "gend_pe" in self.loaded:
            self.loaded["gend_pe"].reset()

    def run(self, frames, audio):
        features, traces, self.details = {}, {}, {}
        for spec, cls in ((GEND, GenD), (AASIST, Aasist)):
            name = spec.name
            detail = self.details[name] = {"status": "MISSING_INPUT", "logits": None}
            if (spec.kind == "audio" and audio is None) or (
                spec.kind == "image" and not frames
            ):
                continue
            start = perf_counter()
            try:
                if name in self.failed:
                    detail.update(status="UNAVAILABLE", reason=self.failed[name])
                    continue
                if name not in self.loaded:
                    self.loaded[name] = cls(self.device)
                output = self.loaded[name].run(frames, audio, detail)
                if output is not None:
                    features[name], traces[name], detail["logits"] = output
                    detail["status"] = "OK"
                else:
                    detail["status"] = "LOW_QUALITY"
            except Exception as exc:
                reason = f"{type(exc).__name__}: {str(exc)[:180]}"
                if name not in self.loaded:
                    self.failed[name] = reason
                detail.update(status="UNAVAILABLE", reason=reason)
            finally:
                detail["seconds"] = perf_counter() - start
        return features, traces
