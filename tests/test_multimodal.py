"""Exercise aligned decoding and evidence logic independently of network access."""
import tempfile
import unittest
from pathlib import Path

import av
import numpy as np
import torch

from ram_fi.fusion import Fusion, Architecture
from ram_fi.media import decode, Sampling
from ram_fi.report import score
from ram_fi.specialists import FrozenClassifier, VISION


class AVTests(unittest.TestCase):
    def test_av_sync(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"aligned.mkv"
            with av.open(str(path),"w") as out:
                video = out.add_stream("mpeg4",rate=10)
                video.width,video.height = 96,64
                audio = out.add_stream("pcm_s16le",rate=16000)
                audio.layout = "mono"
                for i in range(20):
                    vf = av.VideoFrame.from_ndarray(np.full((64,96,3),i,dtype="uint8"),format="rgb24")
                    vf.pts = i
                    for packet in video.encode(vf):
                        out.mux(packet)
                    values = np.full((1,1600),i*50,dtype=np.int16)
                    af = av.AudioFrame.from_ndarray(values,format="s16",layout="mono")
                    af.sample_rate = 16000
                    af.pts = i*1600
                    for packet in audio.encode(af):
                        out.mux(packet)
                for stream in (video,audio):
                    for packet in stream.encode():
                        out.mux(packet)
            meta,wins = decode(path,Sampling(window=1,fps=2))
            self.assertEqual(len(wins),2)
            self.assertAlmostEqual(wins[1][2][0][0],1.)
            self.assertAlmostEqual(float(wins[1][3][0]),500./32768,places=5)
            self.assertEqual(meta["decoded_audio_samples"],32000)

    def test_joint_attribution(self):
        net = Fusion(Architecture({"vision":2,"audio":2},hidden=16)).eval()
        wins = [dict(start=0.,experts={"vision":[1.,.7],"audio":[-.5,.8]}),
                dict(start=1.,experts={"audio":[.1,.4]})]
        result = score(net,{"temperature":1.,"threshold":.5},wins,"cpu")
        self.assertEqual(set(result["ablation_delta"]),{"vision","audio"})
        self.assertAlmostEqual(sum(w["time_weight"] for w in wins),1.,places=5)
        self.assertEqual(wins[1]["weights"],{"audio":1.})

    def test_occlusion_grid(self):
        # Local analytical probe for region indexing, independent of pretrained accuracy.
        class Probe(FrozenClassifier):
            spec = VISION
            def __init__(self):
                pass

            def __call__(self,frames,audio):
                return None,[float(rgb[0,0,0]) for _,rgb in frames]
        pixels = np.zeros((12,12,3),dtype=np.uint8)
        pixels[0,0] = 255
        matrix = Probe().occlusion(pixels)
        self.assertEqual(matrix.shape,(4,4))
        self.assertGreater(matrix[0,0],0)
        self.assertEqual(np.count_nonzero(matrix),1)
