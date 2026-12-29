import unittest

import torch

from ram_fi.fusion import Architecture, Fusion, drop_modalities, objective


class FusionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(53)
        torch.set_num_threads(1)
        self.net = Fusion(Architecture({"vision": 5, "audio": 3, "sync": 2}, hidden=16))
        self.x = torch.randn(2,4,3,5)
        self.x[...,1] = torch.rand(2,4,3)
        self.mask = torch.tensor([[[1,1,1],[0,1,0],[1,1,0],[0,0,0]],
                                  [[1,0,0],[0,0,0],[1,0,0],[1,0,0]]], dtype=torch.bool)
        self.t = torch.arange(4).float().repeat(2,1)

    def test_padding_and_unavailable_channels(self):
        self.net.eval()
        r = self.net(self.x, self.mask, self.t)
        noisy = self.x.masked_fill(~self.mask.unsqueeze(-1), float("nan"))
        other = self.net(noisy, self.mask, self.t)
        torch.testing.assert_close(r["logit"], other["logit"])
        self.assertTrue((r["weights"][~self.mask] == 0).all())
        self.assertTrue((r["time_weights"][~self.mask.any(-1)] == 0).all())
        torch.testing.assert_close(r["weights"].sum(-1), self.mask.any(-1).float())
        torch.testing.assert_close(r["time_weights"].sum(1), torch.ones(2))
        small = self.net(self.x[:1,:3], self.mask[:1,:3], self.t[:1,:3])
        torch.testing.assert_close(r["logit"][:1], small["logit"])

    def test_finite_backward(self):
        r = self.net(self.x, self.mask, self.t)
        y = torch.tensor([0.,1.])
        objective(r, y, torch.tensor([[0.,0.,0.,-1.],[1.,-1.,0.,1.]])).backward()
        for p in self.net.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_empty_sample_rejected(self):
        self.mask[1] = False
        with self.assertRaises(ValueError):
            self.net(self.x, self.mask, self.t)

    def test_dropout(self):
        for p in [0., 0.5, 1.]:
            dropped = drop_modalities(self.mask, p)
            self.assertTrue(dropped.any((1,2)).all())
            self.assertFalse((dropped & ~self.mask).any())
