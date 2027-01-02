import json
from pathlib import Path
import tempfile
import unittest
import wave

import av
import numpy as np
from PIL import Image

from ram_fi.media import Sampling, decode
from ram_fi.evidence import verify
from ram_fi.report import analyze
from ram_fi.specialists import Panel


class MediaTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def test_video_pts_and_limit(self):
        path = self.root/"v.mp4"
        with av.open(str(path),"w") as media:
            stream = media.add_stream("mpeg4",rate=10)
            stream.width,stream.height = 96,64
            for i in range(30):
                frame = av.VideoFrame.from_ndarray(np.full((64,96,3),i,dtype="uint8"),format="rgb24")
                for packet in stream.encode(frame):
                    media.mux(packet)
            for packet in stream.encode():
                media.mux(packet)
        meta,windows = decode(path,Sampling(fps=2,window=1,max_seconds=2))
        self.assertTrue(meta["truncated"])
        self.assertEqual(len(windows),2)
        np.testing.assert_allclose([t for w in windows for t,_ in w[2]],[0,.5,1,1.5])

    def test_still(self):
        path = self.root/"example.jpg"
        Image.new("RGB",(640,480),"red").save(path)
        meta,windows = decode(path,Sampling(window=2.0))
        self.assertEqual(meta["sampled_frames"],1)
        self.assertEqual(windows[0][2][0][1].shape,(288,384,3))

    def test_audio_and_missing_visual(self):
        from ram_fi.specialists import VISION
        path = self.root/"x.wav"
        with wave.open(str(path),"wb") as dest:
            dest.setparams((1,2,8000,0,"NONE","NONE"))
            dest.writeframes(np.zeros(24000,dtype="<i2").tobytes())
        meta,windows = decode(path,Sampling(window=2.0))
        self.assertEqual(len(windows),2)
        self.assertEqual(meta["decoded_audio_samples"],48000)
        result = analyze(path,self.root/"review",Panel([VISION]),Sampling())
        self.assertEqual(result["decision"],"Inconclusive")
        verify(self.root/"review",result["manifest_sha256"],path)
        self.assertTrue((self.root/"review"/"audio-0000.png").exists())
        report = json.loads((self.root/"review"/"report.json").read_text())
        self.assertNotIn("prediction",report)
