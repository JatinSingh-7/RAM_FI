"""Run actual pinned weights on generated, unlabeled probes. No accuracy estimate."""
import numpy as np

from ram_fi.specialists import Panel

panel = Panel()
probe = np.random.default_rng(41)
frames = [(0.,probe.integers(0,256,(240,260,3),dtype=np.uint8))]
audio = probe.normal(size=32000).astype("float32") * .01
features, traces = panel.run(frames,audio)
assert set(features) == set(panel.widths)
for name, width in panel.widths.items():
    assert len(features[name]) == width and np.isfinite(features[name]).all()
    print(name, "passed frozen inference", width, "features")
