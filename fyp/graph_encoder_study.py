"""Controlled encoder pilot, separate from the legacy prototype/checkpoints.

Geometry consists of uncalibrated coordinate ratios, never verified motion,
court coordinates or physical identities. No cross-stream exchange is used.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scene_graph import EdgeAttention, PlayerGraph

GEOMETRY_NAMES=['pair_mean','pair_std','pair_min','pair_max','span_x','span_y',
                'cov_xy','ball_dx','ball_dy','ball_distance_mean','players_available','ball_available']


def geometry_features(players,ball):
    """Use one observed clip scale, preserving within-clip formation spread.

    Scale is median within-frame maximum separation, not a court calibration.
    No finite differencing, identity matching or ball interpolation is used.
    """
    p=np.asarray(players,float); b=np.asarray(ball,float)
    out=np.zeros((len(p),12),np.float32); maxima=[]
    for row in p:
        q=row[np.isfinite(row).all(-1)]
        if len(q)>1: maxima.append(np.linalg.norm(q[:,None]-q[None],axis=-1).max())
    scale=max(float(np.median(maxima)) if maxima else 0.,1e-6)
    for t,row in enumerate(p):
        q=row[np.isfinite(row).all(-1)]
        out[t,10]=len(q)/6
        if len(q)>1:
            d=np.linalg.norm(q[:,None]-q[None],axis=-1)[np.triu_indices(len(q),1)]/scale
            out[t,:4]=[d.mean(),d.std(),d.min(),d.max()]
            out[t,4:6]=np.ptp(q,axis=0)/scale
            centered=(q-q.mean(0))/scale
            out[t,6]=(centered[:,0]*centered[:,1]).mean()
        if len(q) and np.isfinite(b[t]).all():
            out[t,7:9]=(b[t]-q.mean(0))/scale
            out[t,9]=np.linalg.norm(b[t]-q,axis=-1).mean()/scale
            out[t,11]=1
    return torch.tensor(out)


class ChannelNormalizer:
    """Training-fold channel statistics shared across slots and frames.

    Current pilot requires absent verified metric/motion channels. Availability
    bits stay unchanged; masked numeric values remain zero after scaling.
    """
    def masks(self,g,key):
        if key=='nodes': return g['valid'][...,None].expand_as(g[key][...,:2])
        if key in ('pp','pb'): return g[key][...,-1:].expand_as(g[key][...,:2])
        geo=g['geometry']
        return torch.cat([(geo[...,10:11]>1/6).expand(*geo.shape[:-1],7),
                          (geo[...,11:12]>0).expand(*geo.shape[:-1],3)],-1)

    def fit(self,g,indices):
        if g['links'].any() or g['nodes'][...,2:4].any() or g['nodes'][...,6].any():
            raise ValueError('This pilot is specific to the uncalibrated legacy corpus')
        self.stats={}
        for key,n in [('nodes',2),('pp',2),('pb',2),('geometry',10)]:
            x=g[key][indices][...,:n]; mask=self.masks(g,key)[indices].bool()
            mean=[]; std=[]
            for c in range(n):
                values=x[...,c][mask[...,c]]
                mean.append(values.mean() if len(values) else torch.tensor(0.))
                std.append(values.std(unbiased=False).clamp_min(1e-4) if len(values) else torch.tensor(1.))
            self.stats[key]=(torch.stack(mean),torch.stack(std))
        return self

    def transform(self,g):
        result={k:v.clone() for k,v in g.items()}
        for key,(mean,std) in self.stats.items():
            result[key][...,:len(mean)]=(g[key][...,:len(mean)]-mean)/std*self.masks(g,key)
        return result


class FactorizedEdgeAttention(EdgeAttention):
    """Same layer algebra, avoiding repeated projection of replicated nodes."""
    def forward(self,x,edges):
        linear=self.message[0]; w=x.shape[-1]
        z=F.relu(F.linear(x,linear.weight[:,:w]).unsqueeze(-2)+
                 F.linear(x,linear.weight[:,w:2*w]).unsqueeze(-3)+
                 F.linear(edges,linear.weight[:,2*w:],linear.bias))
        mask=edges[...,-1:]
        weights=torch.softmax(self.score(z).masked_fill(mask==0,-1e4),-2)*mask
        weights=weights/weights.sum(-2,keepdim=True).clamp_min(1e-8)
        return self.update(torch.cat([x,(z*weights).sum(-2)],-1))


class SpatialPool(nn.Module):
    def __init__(self,width,kind):
        super().__init__(); self.kind=kind
        self.query=nn.Linear(width,1); self.project=nn.Linear(2*width,width)

    def forward(self,x,mask):
        count=mask.sum(-2).clamp_min(1)
        mean=(x*mask).sum(-2)/count
        if self.kind=='attention':
            a=torch.softmax(self.query(x).masked_fill(mask==0,-1e4),-2)*mask
            pooled=(x*a).sum(-2)/a.sum(-2).clamp_min(1e-8)
            pair=torch.cat([pooled,pooled],-1)
        elif self.kind=='meanmax':
            maximum=x.masked_fill(mask==0,-1e4).max(-2).values
            maximum=torch.where(mask.sum(-2)>0,maximum,torch.zeros_like(maximum))
            pair=torch.cat([mean,maximum],-1)
        else: pair=torch.cat([mean,mean],-1)
        return self.project(pair)*(mask.sum(-2)>0)


class EncoderStudy(PlayerGraph):
    def __init__(self,width=32,pooling='mean',geometry=False,exchange='none',**kwargs):
        if exchange!='none': raise ValueError('Encoder pilot fixes exchange to none')
        super().__init__(width=width,exchange=exchange,**kwargs)
        self.pooling,self.geometry=pooling,geometry
        for layer in self.layers: layer.__class__=FactorizedEdgeAttention
        self.rpool=SpatialPool(width,pooling); self.ipool=SpatialPool(width,pooling)
        self.geometry_encoder=nn.Sequential(nn.Linear(24,width),nn.ReLU())
        self.head=nn.Linear(3*width,4)

    def encode(self,g):
        valid=g['valid'].unsqueeze(-1)
        if g['links'].any(): raise ValueError('Pilot has no verified temporal identities')
        x=F.relu(self.nodes(g['nodes'])+self.court(g['court']))*valid
        for layer in self.layers: x=layer(x,g['pp'])*valid
        flat=x.reshape(-1,self.width)
        x=self.temporal_node(flat,torch.zeros_like(flat)).reshape_as(x)*valid
        r=self.rpool(x,valid)
        pbmask=g['pb'][...,-1:]
        messages=self.interaction(torch.cat([x,g['pb']],-1))
        i=self.ipool(messages,pbmask)
        gate=g['ball_gate'].unsqueeze(-1)
        i=i*gate+self.missing*(1-gate)
        spatial=torch.cat([r,i],-1).flatten(1)
        r=self.rtime(r)[0].mean(1); i=self.itime(i)[0].mean(1)
        geo=g['geometry']
        summary=torch.cat([geo.mean(1),geo.std(1,unbiased=False)],-1)
        if not self.geometry: summary=torch.zeros_like(summary)
        global_feature=self.geometry_encoder(summary)
        fused=torch.cat([r,i,global_feature],-1)
        return r,i,fused,spatial

    def forward(self,g):
        r,i,fused,_=self.encode(g)
        return self.head(self.dropout(fused)),self.hr(self.dropout(r)),self.hi(self.dropout(i))
