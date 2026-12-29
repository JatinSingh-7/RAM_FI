"""Make an explicitly synthetic, non-speech alignment fixture. Contains no human media."""

import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf


def main():
    root = Path("artifacts/smoke")
    root.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(17)
    noise = rng.normal(0, 0.07, 16000 * 6).astype("float32")
    for i in range(6):
        segment = noise[i * 16000 : (i + 1) * 16000]
        spectrum = np.fft.rfft(segment)
        spectrum[600 * (i + 1) :] *= 0.03
        segment[:] = np.fft.irfft(spectrum)
    path = root / "original.wav"
    sf.write(path, noise, 16000)
    sf.write(root / "excerpt.wav", noise[16000:80000] * 0.82, 16000)
    approved = dict(
        id="synthetic-1",
        tier=1,
        organization="Local test fixture",
        url="urn:ram-fi:smoke:17",
        subject="Generated noise without speech",
        approved_by="fixture generator",
        license="project-generated test data",
        verified=True,
        path=path.name,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    (root / "registry.json").write_text(json.dumps([approved]))


if __name__ == "__main__":
    main()
