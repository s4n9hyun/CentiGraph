"""CentiGraph graph Transformer [paper 3.2-3.4, Figure 2, B, C.3].

Tokens: every source is projected to width 512 separately and the projections are added, together with learned view
and token-position embeddings, then LayerNorm. Sources: 152 marker values, 152 measurement indicators, relative
geometry (dx, dy, |d| to the focal cell A), the 256-d frozen image feature (cell crop in the local view, grid tile in
the global view) and, optionally (off in the released model), 10 composition ratios.

Backbone: 8 pre-norm layers, width 512, 8 heads, FFN 2048. Attention covers every pair of tokens in the view (not
only graph edges) and gets a per-head bias from a small network over 7 pairwise geometric features: normalised log
distance, displacement (2), direction (2), adjacency, identity.

Readout: the final-normalised token of A (position 0), h_A in R^512. A cell head maps it to the 256-d cell embedding
(the inference output); a context head maps it to a 256-d context embedding whose L2-normalised dot products with
64 normalised prototypes are the context logits. A two-layer decoder maps the cell embedding back to 152 markers.
"""
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

N_MARKERS = 152
N_COMPOSITION = 10
MAX_TOKENS = 134
N_PAIR = 7


@dataclass
class CentiGraphConfig:
    width: int = 512
    layers: int = 8
    heads: int = 8
    ffn: int = 2048
    emb: int = 256                  # cell and context head output
    prototypes: int = 64
    img_feat: int = 256
    n_markers: int = N_MARKERS
    use_image_features: bool = True
    use_cell_type_ratio_features: bool = False   # composition input; off in the released model [C.3]
    pair_hidden: int = 64           # UNSPECIFIED: hidden width of the pairwise-bias network
    head_hidden: int = 512          # UNSPECIFIED: hidden width of the cell / context heads
    dec_hidden: int = 512           # UNSPECIFIED: hidden width of the two-layer decoder
    dropout: float = 0.0            # UNSPECIFIED

    def to_dict(self):
        return asdict(self)


class Block(nn.Module):
    def __init__(self, c: CentiGraphConfig):
        super().__init__()
        self.h = c.heads
        self.n1 = nn.LayerNorm(c.width)
        self.qkv = nn.Linear(c.width, 3 * c.width)
        self.proj = nn.Linear(c.width, c.width)
        self.n2 = nn.LayerNorm(c.width)
        self.ff = nn.Sequential(nn.Linear(c.width, c.ffn), nn.GELU(), nn.Linear(c.ffn, c.width))
        self.drop = c.dropout

    def forward(self, x, bias):          # x [B, L, D]; bias [B, H, L, L] (incl. -inf for padded keys)
        b, l, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, l, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype),
                                           dropout_p=self.drop if self.training else 0.0)
        x = x + self.proj(a.transpose(1, 2).reshape(b, l, d))
        return x + self.ff(self.n2(x))


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


def pair_features(rel: torch.Tensor, adj: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """rel [B, L, 2] positions relative to A; adj [B, L, L] bool kNN adjacency; valid [B, L].
    Distances and displacements are scaled by the largest included edge distance of the view [C.3]."""
    disp = rel.unsqueeze(1) - rel.unsqueeze(2)                 # [B, L, L, 2]: j - i
    dist = disp.norm(dim=-1)
    edge = adj & valid.unsqueeze(1) & valid.unsqueeze(2)
    scale = torch.where(edge, dist, torch.zeros_like(dist)).flatten(1).amax(1).clamp_min(1e-6)
    scale = scale.view(-1, 1, 1)
    dn = dist / scale
    direction = disp / dist.clamp_min(1e-9).unsqueeze(-1)
    eye = torch.eye(rel.shape[1], device=rel.device, dtype=torch.bool).expand_as(adj)
    return torch.cat([torch.log1p(dn).unsqueeze(-1), disp / scale.unsqueeze(-1), direction,
                      adj.unsqueeze(-1).float(), eye.unsqueeze(-1).float()], -1)


class CentiGraph(nn.Module):
    def __init__(self, c: CentiGraphConfig = CentiGraphConfig()):
        super().__init__()
        self.c = c
        w = c.width
        self.p_marker = nn.Linear(c.n_markers, w)
        self.p_present = nn.Linear(c.n_markers, w)
        self.p_geom = nn.Linear(3, w)
        self.p_image = nn.Linear(c.img_feat, w) if c.use_image_features else None
        self.p_comp = nn.Linear(N_COMPOSITION, w) if c.use_cell_type_ratio_features else None
        self.view_emb = nn.Embedding(2, w)                     # 0 = local, 1 = global
        self.pos_emb = nn.Embedding(MAX_TOKENS, w)
        self.n_in = nn.LayerNorm(w)
        self.pair = mlp(N_PAIR, c.pair_hidden, c.layers * c.heads)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.n_out = nn.LayerNorm(w)
        self.cell_head = mlp(w, c.head_hidden, c.emb)
        self.context_head = mlp(w, c.head_hidden, c.emb)
        self.prototypes = nn.Parameter(torch.randn(c.prototypes, c.emb) * 0.02)

    def tokens(self, v):
        x = self.p_marker(v['markers']) + self.p_present(v['present']) + self.p_geom(v['geom'])
        if self.p_image is not None:
            x = x + self.p_image(v['image'])
        if self.p_comp is not None:
            x = x + self.p_comp(v['comp']) * v['comp_avail'].unsqueeze(-1)   # unavailable ratios masked [C.3]
        l = x.shape[1]
        x = x + self.view_emb(v['view']).unsqueeze(1) + self.pos_emb.weight[:l].unsqueeze(0)
        return self.n_in(x)

    def encode(self, v):
        """v: dict of a padded view batch -> h_A [B, 512]."""
        x = self.tokens(v)
        b, l, _ = x.shape
        valid = v['valid']
        pf = pair_features(v['geom'][..., :2], v['adj'], valid)
        bias = self.pair(pf).view(b, l, l, self.c.layers, self.c.heads).permute(3, 0, 4, 1, 2)
        neg = torch.zeros(b, 1, 1, l, device=x.device, dtype=bias.dtype).masked_fill(~valid.view(b, 1, 1, l),
                                                                                       float('-inf'))
        for i, blk in enumerate(self.blocks):
            x = blk(x, bias[i] + neg)
        return self.n_out(x)[:, 0]

    def cell(self, h):
        return self.cell_head(h)

    def context_logits(self, h):
        z = F.normalize(self.context_head(h), dim=-1)
        return z @ F.normalize(self.prototypes, dim=-1).T       # cosine, in [-1, 1] [B.1]

    def forward(self, v):
        h = self.encode(v)
        return h, self.cell(h), self.context_logits(h)


class Decoder(nn.Module):
    def __init__(self, c: CentiGraphConfig):
        super().__init__()
        self.net = mlp(c.emb, c.dec_hidden, c.n_markers)

    def forward(self, z):
        return self.net(z)
