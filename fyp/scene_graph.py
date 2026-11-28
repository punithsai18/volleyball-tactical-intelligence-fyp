"""Missingness-aware geometric player graph; separate raw-track input contract.

Legacy CSVs have no verified calibration, confidence or identity provenance.
Their availability is a proxy, velocities and metric/court edges stay masked.
No inferred ball observations are added. Run train_scene_graph.py to evaluate.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

GRAPH_VERSION = "player_graph_v1"


def graph_inputs(players, ball, *, reference=None, landmarks=None,
                 player_conf=None, ball_conf=None, measured_ball=None,
                 identity_links=None, motion_registered=False, fps=30):
    """Build typed PP/PB/PC edges. Coordinates/reference must share units.

    Explicit confidence permits interpolated observations without treating them
    as measured. identity_links[t,i] validates the link from t-1 to t.
    """
    p, b = np.asarray(players, float), np.asarray(ball, float)
    if p.ndim != 3 or p.shape[1:] != (6, 2) or b.shape != (len(p), 2):
        raise ValueError("Expected players (T,6,2) and ball (T,2)")
    valid = np.isfinite(p).all(-1)
    bv = np.isfinite(b).all(-1)
    pc = valid.astype(float) if player_conf is None else np.clip(np.nan_to_num(player_conf, nan=0., posinf=0., neginf=0.), 0, 1) * valid
    bc = bv.astype(float) if ball_conf is None else np.clip(np.nan_to_num(ball_conf, nan=0., posinf=0., neginf=0.), 0, 1) * bv
    measured = bv if measured_ball is None else np.asarray(measured_ball, bool) & bv
    scale_ok = reference is not None and np.isfinite(reference) and reference > 0
    scale = float(reference) if scale_ok else 1.
    clean, ball_clean = np.nan_to_num(p), np.nan_to_num(b)
    links = np.zeros_like(valid)
    if identity_links is not None:
        links[1:] = np.asarray(identity_links, bool)[1:] & valid[1:] & valid[:-1]
    velocity = np.zeros_like(clean)
    if motion_registered and scale_ok:
        velocity[1:] = (clean[1:] - clean[:-1]) * fps / scale * links[1:, :, None]
    # Ordinal position survives unverified scale without inventing metres.
    rank = np.zeros_like(clean)
    for t in range(len(p)):
        for i in range(6):
            if valid[t, i]:
                rank[t, i] = ((clean[t, valid[t]] < clean[t, i]).sum(0) / max(valid[t].sum(), 1))
    node = np.concatenate([rank, velocity, pc[..., None], valid[..., None],
                           np.full((*valid.shape, 1), scale_ok),
                           np.full((*valid.shape, 1), player_conf is not None)], -1)

    def edge(delta, mask, confidence):
        distance = np.linalg.norm(delta, axis=-1)
        direction = delta / np.maximum(distance[..., None], 1e-8)
        return np.concatenate([direction, (distance / scale * scale_ok)[..., None],
                               np.exp(-.5 * (distance / scale / .25)**2)[..., None] * scale_ok,
                               confidence[..., None], mask[..., None]], -1) * mask[..., None]

    pp_mask = valid[:, :, None] & valid[:, None, :] & ~np.eye(6, dtype=bool)[None]
    pp = edge(clean[:, None] - clean[:, :, None], pp_mask, pc[:, :, None] * pc[:, None])
    pb_mask = valid & bv[:, None]
    pb = edge(ball_clean[:, None] - clean, pb_mask, pc * bc[:, None])
    # Fixed landmark nodes are optional; unknown calibration produces no PC edges.
    court = np.zeros((len(p), 6, 6), float)
    if landmarks is not None and scale_ok:
        lm = np.asarray(landmarks, float).reshape(-1, 2)
        lm = lm[np.isfinite(lm).all(-1)]
        if len(lm):
            distances = np.linalg.norm(clean[:, :, None] - lm[None, None], axis=-1) / scale
            court[..., :3] = np.stack([distances.min(-1), distances.mean(-1), distances.max(-1)], -1)
            court[..., 3] = 1
            court *= valid[..., None]
    return {k: torch.tensor(v, dtype=torch.float32) for k, v in
            dict(nodes=node, pp=pp, pb=pb, court=court, valid=valid,
                 ball_gate=measured * bc, links=links).items()}


class EdgeAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(width * 2 + 6, width), nn.ReLU())
        self.score = nn.Linear(width, 1)
        self.update = nn.Sequential(nn.Linear(width * 2, width), nn.ReLU())

    def forward(self, x, edges):
        n = x.shape[-2]
        a = x.unsqueeze(-2).expand(*x.shape[:-2], n, n, x.shape[-1])
        z = self.message(torch.cat([a, a.transpose(-3, -2), edges], -1))
        mask = edges[..., -1:]
        weights = torch.softmax(self.score(z).masked_fill(mask == 0, -1e4), -2) * mask
        weights = weights / weights.sum(-2, keepdim=True).clamp_min(1e-8)
        return self.update(torch.cat([x, (z * weights).sum(-2)], -1))


class PlayerGraph(nn.Module):
    def __init__(self, width=64, lag=2, exchange="both", mode='two_stream', temporal='gru', dropout=.2):
        super().__init__()
        if lag < 1:
            raise ValueError("lag must be positive")
        self.width, self.lag, self.exchange = width, lag, exchange
        if mode not in ('two_stream', 'relation_only') or temporal not in ('gru', 'mean'):
            raise ValueError('Unsupported graph mode or temporal encoder')
        self.mode, self.temporal = mode, temporal
        self.nodes = nn.Linear(8, width)
        self.layers = nn.ModuleList([EdgeAttention(width) for _ in range(2)])
        self.court = nn.Linear(6, width, bias=False)
        self.interaction = nn.Sequential(nn.Linear(width + 6, width), nn.ReLU(), nn.Linear(width, width))
        self.missing = nn.Parameter(torch.zeros(width))
        self.temporal_node = nn.GRUCell(width, width)
        self.ir = nn.Linear(width * 2 + 1, width)
        self.ri = nn.Linear(width * 2 + 1, width)
        self.rtime, self.itime = nn.GRU(width, width, batch_first=True), nn.GRU(width, width, batch_first=True)
        self.hr, self.hi, self.head = nn.Linear(width, 4), nn.Linear(width, 4), nn.Linear(width * 2, 4)
        self.dropout = nn.Dropout(dropout)

    def forward(self, g):
        valid = g['valid'].unsqueeze(-1)
        x = torch.relu(self.nodes(g['nodes']) + self.court(g['court'])) * valid
        for layer in self.layers:
            x = layer(x, g['pp']) * valid
        # Only confirmed identity links carry per-player temporal state.
        if not bool(g['links'].any()):
            # Exact vectorization of independent, reset GRUCell evaluations.
            flat = x.reshape(-1, self.width)
            x = self.temporal_node(flat, torch.zeros_like(flat)).reshape_as(x) * valid
        else:
            state = torch.zeros_like(x[:, 0])
            temporal = []
            for t in range(x.shape[1]):
                state = self.temporal_node(x[:, t].reshape(-1, self.width),
                    (state * g['links'][:, t, :, None]).reshape(-1, self.width)).reshape_as(state) * valid[:, t]
                temporal.append(state)
            x = torch.stack(temporal, 1)
        count = valid.sum(-2).clamp_min(1)
        r = (x * valid).sum(-2) / count
        if self.mode == 'relation_only':
            pooled = self.rtime(r)[0].mean(1) if self.temporal == 'gru' else r.mean(1)
            logits = self.hr(self.dropout(pooled))
            return logits, logits, torch.zeros_like(logits)
        pbmask = g['pb'][..., -1:]
        i = (self.interaction(torch.cat([x, g['pb']], -1)) * pbmask).sum(-2) / pbmask.sum(-2).clamp_min(1)
        gate = g['ball_gate'].unsqueeze(-1)
        i = i * gate + self.missing * (1 - gate)
        lag_r, lag_i, lag_gate = torch.zeros_like(r), torch.zeros_like(i), torch.zeros_like(gate)
        lag_r[:, self.lag:] = r[:, :-self.lag]
        lag_i[:, self.lag:] = i[:, :-self.lag]
        lag_gate[:, self.lag:] = gate[:, :-self.lag]
        rr, ii = r, i
        if self.exchange in ('both', 'ir'):
            rr = r + lag_gate * torch.sigmoid(self.ir(torch.cat([r, lag_i, gate], -1))) * lag_i
        if self.exchange in ('both', 'ri'):
            ii = i + gate * torch.sigmoid(self.ri(torch.cat([i, lag_r, gate], -1))) * lag_r
        r = self.rtime(rr)[0].mean(1) if self.temporal == 'gru' else rr.mean(1)
        i = self.itime(ii)[0].mean(1) if self.temporal == 'gru' else ii.mean(1)
        return self.head(self.dropout(torch.cat([r, i], -1))), self.hr(self.dropout(r)), self.hi(self.dropout(i))


def graph_loss(outputs, labels, ball_gate, weights=None, kl_weight=.1):
    main, hr, hoi = outputs
    ce = nn.functional.cross_entropy
    visible = ball_gate.mean(1)
    loss = ce(main, labels, weight=weights) + .3 * ce(hr, labels, weight=weights)
    loss += .3 * (ce(hoi, labels, weight=weights, reduction='none') * visible).mean()
    p, q = hr.log_softmax(-1), hoi.log_softmax(-1)
    symmetric = .5 * ((p.exp() * (p-q)).sum(-1) + (q.exp() * (q-p)).sum(-1))
    return loss + kl_weight * (symmetric * visible).mean()


def load_graph_checkpoint(path, device='cpu'):
    """Load a trained raw-track model without confusing it with 18-D classifiers."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint['graph_version'] != GRAPH_VERSION:
        raise ValueError('Incompatible graph input contract')
    model = PlayerGraph(checkpoint['width'], checkpoint['lag'], checkpoint['exchange'],
                        mode=checkpoint.get('mode','two_stream'),
                        temporal=checkpoint.get('temporal','gru'),
                        dropout=checkpoint.get('dropout',.2)).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model, checkpoint['classes']
