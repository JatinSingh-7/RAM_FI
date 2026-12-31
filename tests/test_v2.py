import unittest
from types import SimpleNamespace
import numpy as np
import torch
from ram_fi.fusion import Architecture, Fusion
from ram_fi.media import Sampling
from ram_fi.official import Aasist
from ram_fi.review import assess, HIGH, REVIEW

class V2Regression(unittest.TestCase):
    def test_applicability(self):
        for name,other,video in [('gend_pe','aasist_l',1),('aasist_l','gend_pe',0)]:
            win={'experts':{name:[1.,.9]},'details':{other:{'status':'MISSING_INPUT'}}}
            meta=dict(audio_streams=1-video,video_streams=video)
            p=dict(fake_probability=.95,threshold=.6)
            self.assertEqual(assess([win],p,True,[other],meta)['label'],HIGH)
            self.assertEqual(assess([win],p,False,[other],meta)['label'],REVIEW)
            self.assertEqual(assess([win],p,True,[other],dict(audio_streams=1,video_streams=1))['label'],REVIEW)

    def test_constant_context(self):
        torch.manual_seed(23)
        m=Fusion(Architecture({'a':2},hidden=16,version=2)).eval()
        x=torch.tensor([[[[1.,.8]]],[[[-1.,.9]]]])
        mask=torch.ones(2,1,1,dtype=torch.bool)
        sec=torch.zeros(2,1)
        ctx=torch.zeros(2,1,15)
        ctx[0,0,0]=1
        m.fit_scaler([(x,mask,sec,None,None,ctx,None)])
        shifted=ctx.clone()
        shifted[...,7:]=1
        torch.testing.assert_close(m(x,mask,sec,ctx)['logit'],m(x,mask,sec,shifted)['logit'])
        self.assertGreater(m.ctx_scale[0].item(),0.1)

    def test_audio_context(self):
        self.assertGreaterEqual(Sampling().window,64600/16000)
        # Ensure genuine samples are used when the input exceeds one receptive field.
        stub=SimpleNamespace(length=64600,device='cpu',pad=lambda a,n:a[:n],
            model=lambda x:(torch.zeros(1,8),torch.zeros(1,2)))
        details={}
        Aasist.run(stub,[],np.ones(65000,dtype='float32')*.3,details)
        self.assertFalse(details['repeated_padding'])
        self.assertEqual(details['sample_offsets'][-1],400)
