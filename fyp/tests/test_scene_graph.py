"""Run directly with Python; tests need no detector or pytest installation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
import torch
from scene_graph import graph_inputs, PlayerGraph, graph_loss
torch.set_num_threads(1)


class GraphTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.p = np.random.default_rng(3).uniform(10, 500, (5,6,2))
        self.b = np.full((5,2), np.nan)

    def batch(self, **kwargs):
        return {k:v.unsqueeze(0) for k,v in graph_inputs(self.p,self.b,**kwargs).items()}

    def test_missing_edges_and_gradients(self):
        g = self.batch()
        self.assertEqual(g['pb'].count_nonzero(), 0)
        self.assertEqual(g['court'].count_nonzero(), 0)
        self.assertEqual(g['nodes'][...,2:4].count_nonzero(), 0)
        model = PlayerGraph().eval()
        outputs = model(g)
        a = graph_loss(outputs, torch.tensor([1]), g['ball_gate'])
        b = graph_loss((outputs[0],outputs[1],outputs[2]*100), torch.tensor([1]),g['ball_gate'])
        torch.testing.assert_close(a,b)
        a.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_permutation_invariance(self):
        model = PlayerGraph().eval()
        g = self.batch()
        permutation = [3,0,5,1,4,2]
        gp = graph_inputs(self.p[:,permutation], self.b)
        gp = {k:v.unsqueeze(0) for k,v in gp.items()}
        with torch.no_grad():
            torch.testing.assert_close(model(g)[0], model(gp)[0], atol=1e-6, rtol=1e-5)

    def test_empty_and_metric_mask(self):
        self.p[:] = np.nan
        model = PlayerGraph().eval()
        self.assertTrue(torch.isfinite(model(self.batch())[0]).all())
        self.p[:] = 1
        g = self.batch(reference=900, landmarks=[[0,0],[900,900]])
        self.assertGreater(g['court'].count_nonzero(),0)

    def test_exchange_disabled_without_ball(self):
        both, neither = PlayerGraph().eval(), PlayerGraph(exchange='none').eval()
        neither.load_state_dict(both.state_dict())
        with torch.no_grad():
            torch.testing.assert_close(both(self.batch())[0], neither(self.batch())[0])

    def test_interpolated_ball_is_not_observed(self):
        self.b[:] = [100,100]
        g = self.batch(ball_conf=np.full(5,.3), measured_ball=np.zeros(5,bool))
        self.assertGreater(g['pb'].count_nonzero(),0)
        self.assertEqual(g['ball_gate'].count_nonzero(),0)

    def test_fixed_reference_scale_invariance(self):
        self.b[:] = [100,100]
        a = graph_inputs(self.p, self.b, reference=900)
        b = graph_inputs(self.p*2, self.b*2, reference=1800)
        for key in a:
            torch.testing.assert_close(a[key],b[key])
        self.assertEqual(int(a['pp'][..., -1].sum()), 5*30)

    def test_vectorized_reset_matches_recurrence(self):
        model = PlayerGraph().eval()
        fast = self.batch()
        reference = {k:v.clone() for k,v in fast.items()}
        # The initial hidden state is zero even if its link bit is set.
        reference['links'][:,0,0] = 1
        with torch.no_grad():
            torch.testing.assert_close(model(fast)[0],model(reference)[0],atol=1e-6,rtol=1e-5)

    def test_invalid_optional_metadata(self):
        g = self.batch(player_conf=np.full((5,6),np.nan),
                       ball_conf=np.full(5,np.nan), reference=900,
                       landmarks=[[np.nan,np.nan]])
        self.assertTrue(all(torch.isfinite(value).all() for value in g.values()))
        self.assertEqual(g['court'].count_nonzero(),0)
        self.assertEqual(g['ball_gate'].count_nonzero(),0)

    def test_mixed_batch_loss_masks_missing_example(self):
        main=torch.randn(2,4,requires_grad=True)
        hr=torch.randn(2,4,requires_grad=True)
        hoi=torch.randn(2,4,requires_grad=True)
        gate=torch.tensor([[0.,0.,0.],[1.,.5,1.]])
        labels=torch.tensor([0,1])
        loss=graph_loss((main,hr,hoi),labels,gate)
        altered=hoi.detach().clone(); altered[0]=torch.tensor([100.,-90.,20.,-1.])
        torch.testing.assert_close(loss,graph_loss((main,hr,altered),labels,gate))
        loss.backward()
        torch.testing.assert_close(hoi.grad[0],torch.zeros(4))
        self.assertGreater(float(hoi.grad[1].abs().sum()),0.)

    def test_relation_only_ignores_ball(self):
        model=PlayerGraph(width=16,mode='relation_only').eval()
        missing=self.batch()
        self.b[:]=[100,100]
        observed=self.batch()
        with torch.no_grad():
            torch.testing.assert_close(model(missing)[0],model(observed)[0])

    def test_mean_relation_control_ignores_frame_order(self):
        model=PlayerGraph(width=16,mode='relation_only',temporal='mean').eval()
        original=self.batch()
        shuffled={k:v[:,[2,4,0,1,3]] for k,v in original.items()}
        with torch.no_grad():
            torch.testing.assert_close(model(original)[0],model(shuffled)[0])

    def test_mixed_batch_ball_mask_blocks_only_absent_example(self):
        main=torch.randn(2,4,requires_grad=True)
        hr=torch.randn(2,4,requires_grad=True)
        hoi=torch.randn(2,4,requires_grad=True)
        labels=torch.tensor([0,2])
        gate=torch.tensor([[0.,0.],[1.,1.]])
        graph_loss((main,hr,hoi),labels,gate).backward()
        torch.testing.assert_close(hoi.grad[0],torch.zeros(4))
        self.assertGreater(float(hoi.grad[1].abs().sum()),0)


if __name__ == '__main__':
    unittest.main()
