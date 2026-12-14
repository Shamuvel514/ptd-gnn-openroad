"""Unified PTD-GNN-OpenROAD Neural Architecture.

Architecture fuses:
1. Paper 1 (PTA-GNN): GATs (gate sizing), GATb (stage-wise buffer matrix), GATt (arc delay & path groups)
2. Paper 2 (ISPD '24): Spatial predictors f^PA (intra-gcell) and f^RC (inter-gcell)
3. Novel Coupling:
   - Edge-Featured GATv2 layers incorporating wire RC and spatial distance
   - Differentiable Scatter-Gather Cross-Modal Bridge:
       * Scatters predicted sizing area delta and buffer density onto gcell grid before f^PA/f^RC
       * Gathers predicted gcell f^RC congestion onto graph edges before GATt timing prediction
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class EdgeGATv2Layer(nn.Module):
    """Pure-PyTorch Edge-Featured Multi-Head GATv2 Layer (PyG-independent fallback).

    Computes dynamic attention (Brody et al., ICLR 2022) conditioned on source,
    destination, and edge attributes (Manhattan distance, wire cap, congestion):
        e_ij = a^T LeakyReLU(W_l h_i + W_r h_j + W_e edge_attr_ij)
    """

    def __init__(self, in_dim: int, out_dim: int, edge_dim: int, heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.heads = heads
        self.out_dim = out_dim
        self.head_dim = out_dim // heads
        assert out_dim % heads == 0, "out_dim must be divisible by heads"

        self.w_src = nn.Linear(in_dim, out_dim, bias=False)
        self.w_dst = nn.Linear(in_dim, out_dim, bias=False)
        self.w_edge = nn.Linear(edge_dim, out_dim, bias=False)
        self.attn = nn.Parameter(torch.Tensor(1, heads, self.head_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(out_dim)
        nn.init.xavier_uniform_(self.attn)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        # x: (N, in_dim), edge_index: (2, E), edge_attr: (E, edge_dim)
        n_nodes = x.size(0)
        src, dst = edge_index[0], edge_index[1]

        h_src = self.w_src(x).view(n_nodes, self.heads, self.head_dim)
        h_dst = self.w_dst(x).view(n_nodes, self.heads, self.head_dim)
        h_edge = self.w_edge(edge_attr).view(-1, self.heads, self.head_dim)

        # Edge-level dynamic attention logits
        msg_in = F.leaky_relu(h_src[src] + h_dst[dst] + h_edge, negative_slope=0.2)
        alpha_logits = (msg_in * self.attn).sum(dim=-1)  # (E, heads)

        # Numerically stable segment softmax per destination node
        max_logits = torch.full((n_nodes, self.heads), -1e9, device=x.device, dtype=x.dtype)
        max_logits.scatter_reduce_(0, dst.unsqueeze(-1).expand(-1, self.heads), alpha_logits, reduce="amax", include_self=True)
        exp_logits = torch.exp(alpha_logits - max_logits[dst])
        denom = torch.zeros((n_nodes, self.heads), device=x.device, dtype=x.dtype)
        denom.scatter_add_(0, dst.unsqueeze(-1).expand(-1, self.heads), exp_logits)
        alpha = self.dropout(exp_logits / (denom[dst] + 1e-8))

        # Aggregate weighted source + edge messages
        weighted_msg = (h_src[src] + h_edge) * alpha.unsqueeze(-1)  # (E, heads, head_dim)
        out = torch.zeros((n_nodes, self.heads, self.head_dim), device=x.device, dtype=x.dtype)
        out.scatter_add_(0, dst.unsqueeze(-1).unsqueeze(-1).expand(-1, self.heads, self.head_dim), weighted_msg)
        out = out.reshape(n_nodes, self.out_dim) + self.bias
        return self.norm(out)


class EdgeGATv2Encoder(nn.Module):
    """3-layer Edge-GATv2 backbone matching Paper 1's 3-layer, 8-head depth."""

    def __init__(self, in_dim: int, hidden_dim: int, edge_dim: int, layers: int = 3, heads: int = 8, dropout: float = 0.1):
        super().__init__()
        # Ensure hidden_dim is divisible by heads
        effective_dim = max(hidden_dim, heads)
        if effective_dim % heads != 0:
            effective_dim = ((effective_dim // heads) + 1) * heads
        self.out_dim = effective_dim

        self.in_proj = nn.Linear(in_dim, effective_dim)
        self.layers = nn.ModuleList([
            EdgeGATv2Layer(effective_dim, effective_dim, edge_dim, heads=heads, dropout=dropout)
            for _ in range(layers)
        ])

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.in_proj(x))
        for layer in self.layers:
            h = h + F.elu(layer(h, edge_index, edge_attr))
        return h


class SpatialUNetDRC(nn.Module):
    """Lightweight 2D U-Net predicting gcell DRC hotspot probabilities (Paper 2 f^PA / f^RC)."""

    def __init__(self, in_channels: int, base_ch: int = 32):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, base_ch, 3, padding=1),
            nn.BatchNorm2d(base_ch),
            nn.GELU(),
        )
        self.enc2 = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(base_ch, base_ch * 2, 3, padding=1),
            nn.BatchNorm2d(base_ch * 2),
            nn.GELU(),
        )
        self.bottleneck = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(base_ch * 2, base_ch * 4, 3, padding=1),
            nn.GELU(),
        )
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(base_ch * 4, base_ch * 2, 3, padding=1),
            nn.GELU(),
        )
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(base_ch, 1, 1),
        )

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        # Pad spatial dims to multiples of 4 so pooling/upsampling aligns cleanly
        _, _, h, w = grid.shape
        pad_h = (4 - h % 4) % 4
        pad_w = (4 - w % 4) % 4
        x = F.pad(grid, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else grid

        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        b = self.bottleneck(e2)

        d2 = self.up2(b)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        out = self.dec1(torch.cat([d1, e1], dim=1))
        return torch.sigmoid(out[:, :, :h, :w]).squeeze(1)  # (B, H, W) in [0, 1]


class PTDUnifiedModel(nn.Module):
    """Unified Physical, Timing, and PA/RC DRC Prediction Network."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        # Three specialized GATv2 backbones (Paper 1: GATs=32, GATb=64, GATt=256)
        self.gat_s = EdgeGATv2Encoder(cfg.node_in_dim, cfg.gat_s_hidden, cfg.edge_in_dim, cfg.gat_layers, cfg.gat_heads, cfg.dropout)
        self.gat_b = EdgeGATv2Encoder(cfg.node_in_dim, cfg.gat_b_hidden, cfg.edge_in_dim, cfg.gat_layers, cfg.gat_heads, cfg.dropout)
        self.gat_t = EdgeGATv2Encoder(cfg.node_in_dim, cfg.gat_t_hidden, cfg.edge_in_dim, cfg.gat_layers, cfg.gat_heads, cfg.dropout)

        # Gate sizing classification head
        self.sizing_head = nn.Sequential(
            nn.Linear(self.gat_s.out_dim, 64),
            nn.GELU(),
            nn.Linear(64, cfg.num_drive_classes),
        )

        # Stage-by-stage autoregressive Buffer Matrix head (Paper 1 Sec. 3.4.2)
        self.buf_gru = nn.GRUCell(self.gat_b.out_dim + cfg.buf_drive_classes, self.gat_b.out_dim)
        self.buf_head = nn.Linear(self.gat_b.out_dim, cfg.buf_drive_classes)

        # Dual Spatial U-Nets for PA and RC DRC prediction (Paper 2 Sec. 3)
        # Accepts original grid channels + 2 scattered physical-opt channels (size_delta, buf_density)
        self.unet_pa = SpatialUNetDRC(cfg.pa_in_channels, cfg.unet_base_channels)
        self.unet_rc = SpatialUNetDRC(cfg.rc_in_channels, cfg.unet_base_channels)

        # Embedding fusion timing arc delay predictor (Paper 1 Fig. 4 + RC edge gathering)
        fused_node_dim = self.gat_s.out_dim + self.gat_b.out_dim + self.gat_t.out_dim
        arc_in_dim = fused_node_dim * 2 + cfg.edge_in_dim + 2  # +2 for gathered src/dst RC congestion
        self.arc_delay_mlp = nn.Sequential(
            nn.Linear(arc_in_dim, 128),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Softplus(),  # Timing arc delays are strictly non-negative
        )

    def _scatter_opt_to_grid(
        self,
        pa_grid: torch.Tensor,
        rc_grid: torch.Tensor,
        node_gcell_idx: torch.Tensor,
        size_probs: torch.Tensor,
        buf_probs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Scatter predicted sizing and buffering activity onto the 2D gcell grid."""
        b, _, h, w = pa_grid.shape
        device = pa_grid.device
        # Expected sizing delta proxy & expected buffer count per node
        drive_idx = torch.arange(size_probs.size(-1), device=device, dtype=size_probs.dtype)
        exp_size = (size_probs * drive_idx).sum(dim=-1) / max(1, size_probs.size(-1) - 1)
        exp_buf = (1.0 - buf_probs[:, :, 0]).sum(dim=-1)  # sum over stages of P(buffer != none)

        flat_size_map = torch.zeros((b * h * w,), device=device, dtype=pa_grid.dtype)
        flat_buf_map = torch.zeros((b * h * w,), device=device, dtype=pa_grid.dtype)
        flat_size_map.scatter_add_(0, node_gcell_idx, exp_size)
        flat_buf_map.scatter_add_(0, node_gcell_idx, exp_buf)

        size_2d = flat_size_map.view(b, 1, h, w)
        buf_2d = flat_buf_map.view(b, 1, h, w)

        # Replace/augment the last 2 dynamic channels of PA and RC grids
        pa_aug = torch.cat([pa_grid[:, :-2], size_2d, buf_2d], dim=1)
        rc_aug = torch.cat([rc_grid[:, :-2], size_2d, buf_2d], dim=1)
        return pa_aug, rc_aug

    def forward(
        self,
        node_x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        pa_grid: torch.Tensor,
        rc_grid: torch.Tensor,
        node_gcell_idx: torch.Tensor,
        fanout_pairs: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        # 1. Graph Attention Backbones
        h_s = self.gat_s(node_x, edge_index, edge_attr)
        h_b = self.gat_b(node_x, edge_index, edge_attr)
        h_t = self.gat_t(node_x, edge_index, edge_attr)

        # 2. Gate Sizing Logits
        size_logits = self.sizing_head(h_s)
        size_probs = F.softmax(size_logits, dim=-1)

        # 3. Pipelined Stage-by-Stage Buffer Matrix Prediction
        # If fanout_pairs (M, 2) [driver_idx, sink_idx] provided, condition on driver+sink pair;
        # otherwise predict per-edge or per-node buffer stages.
        if fanout_pairs is not None:
            pair_emb = 0.5 * (h_b[fanout_pairs[:, 0]] + h_b[fanout_pairs[:, 1]])
        else:
            pair_emb = h_b

        hidden = pair_emb
        prev_stage = torch.zeros((pair_emb.size(0), self.cfg.buf_drive_classes), device=node_x.device, dtype=node_x.dtype)
        stage_logits = []
        for _ in range(self.cfg.buf_max_stages):
            hidden = self.buf_gru(torch.cat([pair_emb, prev_stage], dim=-1), hidden)
            logits_k = self.buf_head(hidden)
            stage_logits.append(logits_k)
            prev_stage = F.softmax(logits_k, dim=-1)
        buf_logits = torch.stack(stage_logits, dim=1)  # (M, S, buf_classes)
        buf_probs = F.softmax(buf_logits, dim=-1)

        # Node-level aggregated buffer probabilities for scatter bridge
        if fanout_pairs is not None:
            node_buf_probs = torch.zeros((node_x.size(0), self.cfg.buf_max_stages, self.cfg.buf_drive_classes), device=node_x.device)
            node_buf_probs.index_add_(0, fanout_pairs[:, 0], buf_probs)
        else:
            node_buf_probs = buf_probs

        # 4. Cross-Modal Scatter to 2D Gcell Grid -> Dual U-Net PA/RC DRC Prediction
        pa_aug, rc_aug = self._scatter_opt_to_grid(pa_grid, rc_grid, node_gcell_idx, size_probs, node_buf_probs)
        pa_probs = self.unet_pa(pa_aug)  # (B, H, W)
        rc_probs = self.unet_rc(rc_aug)  # (B, H, W)

        # 5. Gather predicted RC congestion back onto DAG edges -> Congestion-Aware Timing Arc Delay
        flat_rc = rc_probs.reshape(-1)
        src, dst = edge_index[0], edge_index[1]
        edge_rc_src = flat_rc[node_gcell_idx[src]].unsqueeze(-1)
        edge_rc_dst = flat_rc[node_gcell_idx[dst]].unsqueeze(-1)

        fused_node = torch.cat([h_s, h_b, h_t], dim=-1)
        arc_in = torch.cat([fused_node[src], fused_node[dst], edge_attr, edge_rc_src, edge_rc_dst], dim=-1)
        arc_delays = self.arc_delay_mlp(arc_in).squeeze(-1)

        return {
            "size_logits": size_logits,
            "size_probs": size_probs,
            "buf_logits": buf_logits,
            "buf_probs": buf_probs,
            "pa_probs": pa_probs,
            "rc_probs": rc_probs,
            "arc_delays": arc_delays,
        }
