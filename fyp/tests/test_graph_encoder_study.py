import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
import tempfile
import numpy as np
import torch
from scene_graph import EdgeAttention,graph_inputs
from graph_encoder_study import FactorizedEdgeAttention,SpatialPool,ChannelNormalizer,geometry_features,EncoderStudy
from infer_graph_encoder_study import load_encoder


class EncoderTests(unittest.TestCase):
    def test_factorized_forward_and_gradients(self):
        torch.manual_seed(8)
        a=EdgeAttention(5); b=FactorizedEdgeAttention(5); b.load_state_dict(a.state_dict())
        x=torch.randn(2,3,6,5,requires_grad=True); xx=x.detach().clone().requires_grad_()
        e=torch.randn(2,3,6,6,6); e[...,-1]=(torch.rand(2,3,6,6)>.3)
        u=a(x,e); v=b(xx,e)
        torch.testing.assert_close(u,v,atol=3e-7,rtol=3e-6)
        u.square().sum().backward(); v.square().sum().backward()
        torch.testing.assert_close(x.grad,xx.grad,atol=1e-6,rtol=1e-5)
        for p,q in zip(a.parameters(),b.parameters()): torch.testing.assert_close(p.grad,q.grad,atol=3e-6,rtol=1e-5)

    def test_pool_masks_and_permutations(self):
        x=torch.randn(2,3,6,8); mask=torch.ones(2,3,6,1); mask[0,0]=0; mask[1,1,2]=0
        for kind in ('mean','attention','meanmax'):
            pool=SpatialPool(8,kind); actual=pool(x,mask)
            torch.testing.assert_close(actual,pool(x.flip(-2),mask.flip(-2)))
            changed=x.clone(); changed[mask.squeeze(-1)==0]=1e5
            torch.testing.assert_close(actual,pool(changed,mask)); self.assertTrue(torch.isfinite(actual).all())
            self.assertEqual(float(actual[0,0].detach().abs().sum()),0.)

    def test_geometry_and_train_only_normalization(self):
        rng=np.random.default_rng(4); p=rng.normal(size=(3,6,2)); b=rng.normal(size=(3,2))
        geo=geometry_features(p,b)
        torch.testing.assert_close(geo,geometry_features(p*3+100,b*3+100),atol=1e-5,rtol=1e-5)
        g=graph_inputs(p,b); g['geometry']=geo; g={k:v.unsqueeze(0).repeat(2,*([1]*v.ndim)) for k,v in g.items()}
        g['nodes'][1,...,0]=999
        norm=ChannelNormalizer().fit(g,[0]); out=norm.transform(g)
        self.assertLess(abs(float(out['nodes'][0,...,0].mean())),1e-6)
        self.assertGreater(float(out['nodes'][1,...,0].mean()),100)
        torch.testing.assert_close(out['nodes'][...,4:],g['nodes'][...,4:])
        missing={k:v.clone() for k,v in g.items()}; missing['valid'].zero_(); missing['pb'].zero_(); missing['pp'].zero_()
        missing['geometry'].zero_(); transformed=norm.transform(missing)
        for key in ('nodes','pp','pb'): self.assertEqual(float(transformed[key][...,:2].abs().sum()),0.)

    def test_spacing_ratios_distinguish_direction_only_collision(self):
        # Synthetic representational counterexample, not a labelled clip.
        p=np.stack([np.arange(6,dtype=float),np.ones(6)],-1)[None]
        q=p.copy(); q[0,:,0]=[0,1,1.5,3.9,4,5]
        ball=np.array([[10.,1.]])
        original,changed=graph_inputs(p,ball),graph_inputs(q,ball)
        for key in original: torch.testing.assert_close(original[key],changed[key],atol=0,rtol=0)
        self.assertGreater(float((geometry_features(p,ball)-geometry_features(q,ball)).abs().max()),.01)

    def test_paired_capacity_and_initialization(self):
        models=[]
        for kind in ('mean','attention','meanmax'):
            torch.manual_seed(42); models.append(EncoderStudy(pooling=kind))
        for name,value in models[0].state_dict().items():
            for m in models[1:]: torch.testing.assert_close(value,m.state_dict()[name])

    def test_numpy_group_checkpoint_loads_with_weights_only(self):
        model=EncoderStudy(width=8)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'fold.pt'
            torch.save(dict(version='encoder_study_v1',config=dict(width=8),state_dict=model.state_dict(),
                            normalization={},test_group=np.str_('(1)'),classes=['CA','CD','DS','SB']),path)
            loaded,_,checkpoint=load_encoder(path)
            self.assertEqual(checkpoint['test_group'],'(1)')
            self.assertIs(type(checkpoint['test_group']),str)
            for p,q in zip(model.parameters(),loaded.parameters()): torch.testing.assert_close(p,q)


if __name__=='__main__': unittest.main()
