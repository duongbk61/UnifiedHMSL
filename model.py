import torch
import torch.nn as nn
import torch.nn.functional as F

from attention_conv import TypeAwareConv
from utils import slog

TARGET = {'Ponzi': 'CA', 'Phish': 'EOA'}

_BASE = dict(gen=True, raw=True, icvae=True, slog=True, triplet=True, cpa='learned', fuse='tcg')
VARIANTS = {
    'full': dict(_BASE),
    'no_icvae': dict(_BASE, icvae=False),
    'no_slog': dict(_BASE, slog=False),
    'no_triplet': dict(_BASE, triplet=False),
    'no_cpa': dict(_BASE, cpa=None),
    'cpa_fixed_gate': dict(_BASE, cpa='fixed'),
    'no_tcg': dict(_BASE, fuse='half'),
    'mean_fusion': dict(_BASE, cpa=None, fuse='half'),
    'concat_fusion': dict(_BASE, cpa=None, fuse='concat'),
    'matched_fusion': dict(_BASE, cpa=None, fuse='mlp'),
    'gen_only': dict(_BASE, raw=False, cpa=None, fuse=None),
    'raw_only': dict(_BASE, gen=False, icvae=False, triplet=False, cpa=None, fuse=None),
}


class CrossPathAttention(nn.Module):
    def __init__(self, d, dropout, fixed_gate=False):
        super().__init__()
        self.v_c, self.v_g = nn.Linear(d, d), nn.Linear(d, d)
        if not fixed_gate:
            self.q_g, self.k_c = nn.Linear(d, d), nn.Linear(d, d)
            self.q_c, self.k_g = nn.Linear(d, d), nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        self.scale = d ** -0.5
        self.fixed_gate = fixed_gate

    def forward(self, h_g, h_c):
        if self.fixed_gate:
            a_gc = h_g.new_full((h_g.size(0), 1), 0.5)
            a_cg = h_c.new_full((h_c.size(0), 1), 0.5)
        else:
            a_gc = torch.sigmoid((self.q_g(h_g) * self.k_c(h_c)).sum(-1, keepdim=True) * self.scale)
            a_cg = torch.sigmoid((self.q_c(h_c) * self.k_g(h_g)).sum(-1, keepdim=True) * self.scale)
        h_g_new = h_g + a_gc * self.drop(self.v_c(h_c))
        h_c_new = h_c + a_cg * self.drop(self.v_g(h_g))
        return h_g_new, h_c_new, a_gc, a_cg


class TaskConditionedGate(nn.Module):
    def __init__(self, in_dim, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x_bar, h_g, h_c):
        alpha = torch.sigmoid(self.net(x_bar))
        return alpha * h_g + (1 - alpha) * h_c, alpha


class UnifiedHMSL(nn.Module):
    def __init__(self, metadata, in_dims, tasks, variant='full', hidden=128, margin=0.3,
                 dropout=0.3, tcg_hidden=64, fusion_hidden=260):
        super().__init__()
        self.cfg = VARIANTS[variant]
        self.node_types = list(metadata[0])
        self.margin = margin
        d = hidden
        cfg = self.cfg

        if cfg['gen']:
            self.lin_dict = nn.ModuleDict({nt: nn.Linear(in_dims[nt], d) for nt in self.node_types})
            self.lin_dict_mean = nn.ModuleDict({nt: nn.Linear(d, d) for nt in self.node_types})
            self.q_lin = nn.ModuleDict({nt: nn.Linear(d, d) for nt in self.node_types})
            self.k_lin = nn.ModuleDict({nt: nn.Linear(d, d) for nt in self.node_types})
            self.v_lin = nn.ModuleDict({nt: nn.Linear(d, d) for nt in self.node_types})
        if cfg['raw']:
            self.raw_lin = nn.ModuleDict({nt: nn.Linear(in_dims[nt], d) for nt in self.node_types})
        if cfg['gen'] and cfg['raw']:
            if cfg['cpa'] is not None:
                self.cpa = nn.ModuleDict({nt: CrossPathAttention(d, dropout, cfg['cpa'] == 'fixed')
                                          for nt in self.node_types})
            if cfg['fuse'] == 'tcg':
                self.tcg = nn.ModuleDict({nt: TaskConditionedGate(in_dims[nt], tcg_hidden, dropout)
                                          for nt in self.node_types})
            elif cfg['fuse'] == 'concat':
                self.fuse_lin = nn.ModuleDict({nt: nn.Linear(2 * d, d) for nt in self.node_types})
            elif cfg['fuse'] == 'mlp':
                self.fuse_lin = nn.ModuleDict({nt: nn.Sequential(nn.Linear(2 * d, fusion_hidden), nn.Tanh(),
                                                                 nn.Dropout(dropout), nn.Linear(fusion_hidden, d))
                                               for nt in self.node_types})

        self.conv1 = TypeAwareConv(d, d, metadata)
        self.conv2 = TypeAwareConv(d, d, metadata)
        self.heads = nn.ModuleDict({task: nn.Linear(d, 2) for task in tasks})

    def attend(self, u, nt):
        u = u.transpose(0, 1)
        q, k, v = self.q_lin[nt](u), self.k_lin[nt](u), self.v_lin[nt](u)
        att = torch.softmax(torch.matmul(k, q.transpose(1, 2)), dim=-1)
        return torch.matmul(att, v).mean(dim=1)

    def generative_path(self, views, nt):
        z = torch.tanh(self.lin_dict[nt](views))
        u = torch.tanh(self.lin_dict_mean[nt](z.mean(dim=1)))
        return z, self.attend(u, nt)

    def triplet(self, z, nt):
        anchor = self.attend(z[:, 1], nt)
        positive = self.attend(z[:, 2], nt)
        negative = self.attend(z[:, 0], nt)
        return F.triplet_margin_loss(anchor, positive, negative, margin=self.margin, p=2, reduction='none')

    def fuse(self, nt, h_g, h_c, x_bar):
        gates = {}
        if h_c is None:
            return h_g, gates
        if h_g is None:
            return h_c, gates
        if hasattr(self, 'cpa'):
            h_g, h_c, gates['alpha_gc'], gates['alpha_cg'] = self.cpa[nt](h_g, h_c)
        mode = self.cfg['fuse']
        if mode == 'tcg':
            h, gates['alpha_tcg'] = self.tcg[nt](x_bar, h_g, h_c)
        elif mode == 'half':
            h = 0.5 * (h_g + h_c)
        else:
            h = self.fuse_lin[nt](torch.cat([h_g, h_c], dim=-1))
        return h, gates

    def forward(self, views, x_raw, edge_index_dict, task):
        h0, gates, tri = {}, {}, []
        for nt in self.node_types:
            h_g = h_c = x_bar = None
            if self.cfg['gen']:
                z, h_g = self.generative_path(views[nt], nt)
                if self.cfg['triplet']:
                    tri.append(self.triplet(z, nt))
            if self.cfg['raw']:
                x_bar = slog(x_raw[nt]) if self.cfg['slog'] else x_raw[nt]
                h_c = self.raw_lin[nt](x_bar)
            h0[nt], gates[nt] = self.fuse(nt, h_g, h_c, x_bar)
        h = self.conv1(h0, edge_index_dict)
        h = self.conv2(h, edge_index_dict)
        logits = self.heads[task](h[TARGET[task]])
        tri = torch.cat(tri) if tri else logits.new_zeros(0)
        loss_tri = tri.mean() if tri.numel() > 0 else logits.new_zeros(())
        return logits, loss_tri, gates


def count_parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
