"""Trainable score-routing decoder. Supply the NumPy reference parameters."""
from math import sqrt

import torch
from torch import nn
from torch.nn.functional import layer_norm

from rtt import check_match_gain


class Decoder(nn.Module):
    def __init__(self, cfg, parameters, *, meeting_bias=None, conflict_offset=None, match_gain=None):
        super().__init__()
        check_match_gain(cfg, meeting_bias, conflict_offset, match_gain)
        self.match_gain = match_gain
        self.cfg = cfg
        self.meeting_bias = meeting_bias
        if conflict_offset is not None and (meeting_bias != 1 or type(conflict_offset) is not int
                                                or conflict_offset not in (1, 3)):
            raise ValueError("Conflict links require repeated-name bias one and offset 1 or 3")
        self.conflict_offset = conflict_offset
        (self.embedding, self.positions, self.q, self.k, self.v, self.o,
         self.up, self.down) = (nn.Parameter(torch.tensor(a)) for a in parameters)
        self.head = nn.Parameter(self.embedding.new_zeros(cfg.width, 256))

    def forward(self, texts, *, freeze=False, replay=None, self_mass=None, force_change=False,
                attention=None):
        """Right-pad UTF-8 bytes. Return last-real-byte logits and per-pass traces."""
        data = [t.encode() for t in texts]
        if not data or any(not 1 <= len(t) <= 64 for t in data):
            raise ValueError("Need a batch of prompts of 1 to 64 UTF-8 bytes")
        cfg = self.cfg
        if attention is not None and (
                self.training or torch.is_grad_enabled() or cfg.k or cfg.gain
                or self.meeting_bias is not None or freeze or replay is not None
                or len(attention) != cfg.steps):
            raise ValueError("Full attention replay requires unbiased dense evaluation, one matrix per pass")
        if force_change and (not cfg.k or freeze or replay is not None):
            raise ValueError("Forced changes require sparse selection without freeze or replay")
        if replay is not None and (freeze or len(replay) != cfg.steps):
            raise ValueError("Replay requires one mask per pass and no freeze")
        if self_mass is not None and (replay is None or len(self_mass) != cfg.steps):
            raise ValueError("Self-mass matching requires replay and targets for every pass")
        device = self.embedding.device
        size = max(map(len, data))
        ids = torch.tensor([list(t.ljust(size, b"\0")) for t in data], device=device)
        lengths = torch.tensor(list(map(len, data)), device=device)
        pos = torch.arange(size, device=device)
        valid = pos < lengths[:, None]
        earlier = (pos[:, None] > pos) & valid[:, :, None]
        diagonal = pos[:, None] == pos
        if self.meeting_bias is not None:
            letters = (ids >= ord("A")) & (ids <= ord("M"))
            matches = earlier & letters[:, :, None] & (ids[:, :, None] == ids[:, None, :])
            bias = matches.to(self.embedding.dtype) * self.meeting_bias
            if self.conflict_offset is not None:
                # Second endpoints are at 3, 5, ... . Skip the first in both arms.
                second = letters & (pos >= 5) & (pos % 2 == 1)
                link = pos[:, None] - pos == self.conflict_offset
                bias += second[:, :, None] & letters[:, None, :] & link
            ids = ids.masked_fill(letters, ord("A"))
        x = (self.embedding[ids] + 0.25 * self.positions[:size]) * valid[:, :, None]
        trace = []
        for step in range(cfg.steps):
            h = layer_norm(x, (cfg.width,))
            scores = ((h @ self.q) @ (h @ self.k).transpose(1, 2)) / sqrt(cfg.width)
            if self.meeting_bias is not None:
                scores = scores + bias
            support = earlier
            if cfg.k:
                # Select on detached scores. Ties go to the earliest byte.
                ranked = scores.detach().masked_fill(~earlier, -torch.inf)
                order = ranked.argsort(dim=-1, descending=True, stable=True)
                keys = order[..., :cfg.k]
                support = torch.zeros_like(earlier).scatter_(-1, keys, True) & earlier
                if force_change and step and size > cfg.k:
                    same = (support == trace[-1]["support"]).all(-1)
                    swap = same & valid & (pos > cfg.k)
                    # Only replace the last winner when the top set would repeat.
                    last = torch.where(swap, order[..., cfg.k], keys[..., -1])
                    support.scatter_(-1, keys[..., -1:], False)
                    support.scatter_(-1, last[..., None], True)
                    support &= earlier
            if freeze and step:
                support = trace[0]["support"]
            if replay is not None:
                donor = replay[step]
                if (donor.shape != support.shape or donor.dtype != torch.bool
                        or (donor & ~earlier).any()
                        or not torch.equal(donor.sum(-1), support.sum(-1))):
                    raise ValueError("Replay must preserve causality, padding and key budgets")
                support = donor
            if attention is not None:
                weights = attention[step]
                allowed = earlier | (diagonal & valid[:, :, None])
                if (weights.shape != scores.shape or weights.dtype != scores.dtype
                        or weights.device != device or (weights < 0).any()
                        or (weights[~allowed] != 0).any()
                        or not torch.allclose(weights.sum(-1), valid.to(x.dtype), rtol=0, atol=1e-12)):
                    raise ValueError("Expected normalized causal attention with zero padding")
            elif self_mass is None:
                logits = scores.masked_fill(~(support | diagonal), -torch.inf)
                weights = logits.softmax(-1) * valid[:, :, None]
            else:
                target = self_mass[step]
                if (target.shape != valid.shape or target.dtype != scores.dtype
                        or not target.isfinite().all() or (target[:, 0] != 1).any()
                        or (target[~valid] != 0).any() or (target < 0).any() or (target > 1).any()):
                    raise ValueError("Invalid self mass for recipient or padding")
                # First and padded rows need a finite softmax, then zero prior mass.
                allowed = support | (diagonal & ~support.any(-1, keepdim=True))
                prior = scores.masked_fill(~allowed, -torch.inf).softmax(-1) * support
                weights = torch.diag_embed(target) + prior * (1 - target[:, :, None])
            values = h @ self.v
            message = weights @ values
            if cfg.gain:
                # For each query, u[b] times the sum of u[a] over links b -> a.
                # Strict causality visits each linked pair once, with no self terms.
                u = (weights * support).unsqueeze(-1) * values[:, None]
                linked = support.to(x.dtype)[:, None] @ u
                message = message + cfg.gain * (u * linked).sum(2)
            if self.match_gain is not None:
                mass = (weights * matches).sum(-1)
                message[..., 0] += self.match_gain * mass
            x = x + 0.5 * (message @ self.o)
            x = x + 0.5 * (torch.tanh(layer_norm(x, (cfg.width,)) @ self.up) @ self.down)
            trace.append(dict(states=x, support=support, scores=scores,
                              self_mass=weights.diagonal(dim1=1, dim2=2)))
            if not self.training:
                trace[-1]["attention"] = weights
            if self.match_gain is not None:
                trace[-1]["match_mass"] = mass
        query = x[torch.arange(len(data), device=device), lengths - 1]
        return query @ self.head, trace
