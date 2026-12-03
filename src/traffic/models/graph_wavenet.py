"""Graph WaveNet (Wu, Pan, Long, Jiang, Zhang - IJCAI 2019), written from scratch in PyTorch.

Big picture: traffic has two kinds of structure, and the model has a component for each.

1. **Time** - handled by *dilated causal convolutions* (the "WaveNet" part, borrowed from
   DeepMind's audio model). They slide a small filter along the time axis, looking only at the
   past ("causal"), and skip steps ("dilated") so a few layers cover the whole hour.
2. **Space** - handled by *graph convolutions*. After each time layer, every sensor mixes in
   features from its neighbours on the road graph, so a slowdown at one sensor can influence
   predictions at the sensors upstream and downstream of it.

Graph WaveNet's key extra idea is the **adaptive adjacency matrix**: on top of the given road
graph, it learns a second, hidden graph from data. Example: it can discover that sensor 45
(an on-ramp feeding a freeway interchange) affects sensor 112 on a different freeway, even
though they aren't directly connected in the distance-based road graph.

Tensor layout inside the network: ``[batch, channels, nodes, time]`` (like an image where
"height" = sensors and "width" = time), so ``nn.Conv2d`` with kernel ``(1, k)`` acts as a 1-D
convolution along time applied to every sensor with shared weights.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def propagate(x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
    """One hop of message passing: ``out[w] = sum_v x[v] * adj[v, w]`` for every node w.

    x: ``[B, C, N, T]``, adj: ``[N, N]``. With a row-normalised adjacency, each sensor v splits
    its signal among its neighbours (row v sums to 1), and each sensor w adds up what it
    receives. Example: if row 5 is {7: 0.75, 9: 0.25}, sensor 7 receives 75% of sensor 5's
    signal. This is a diffusion step (a random walk along roads), as in the official code.
    """
    return torch.einsum("bcvt,vw->bcwt", x, adj)


class DiffusionGraphConv(nn.Module):
    """Diffusion graph convolution with K hops per adjacency matrix.

    For each support matrix P we compute ``x, xP, xP^2`` (order=2): the sensor itself, its
    1-hop neighbours, and its 2-hop neighbours. Example: for a sensor on I-405, ``xP`` mixes in
    the sensors ~1 exit away and ``xP^2`` the sensors ~2 exits away. A 1x1 conv then learns how
    much to trust each hop and direction. ``order=2`` with forward, backward, and adaptive
    supports gives 1 + 2*3 = 7 feature blocks concatenated.
    """

    def __init__(self, c_in: int, c_out: int, num_supports: int, order: int = 2, dropout: float = 0.3):
        super().__init__()
        self.order = order
        self.dropout = dropout
        self.mlp = nn.Conv2d(c_in * (order * num_supports + 1), c_out, kernel_size=1)

    def forward(self, x: torch.Tensor, supports: list[torch.Tensor]) -> torch.Tensor:
        out = [x]
        for a in supports:
            h = x
            for _ in range(self.order):
                h = propagate(h, a)
                out.append(h)
        h = self.mlp(torch.cat(out, dim=1))
        return F.dropout(h, self.dropout, training=self.training)


class GraphWaveNet(nn.Module):
    """Graph WaveNet with the shared interface ``[B, 12, N, F] -> [B, horizon, N]`` (mph).

    Args:
        num_nodes: number of sensors (207 for METR-LA).
        supports: ``[S, N, N]`` fixed transition matrices from the road graph (forward/backward),
            or ``None`` (they are then restored from the checkpoint's state dict).
        blocks, layers_per_block, kernel_size: control the temporal receptive field. Dilations
            go 1, 2, 1, 2, ... so with 4 blocks x 2 layers and kernel 2 the receptive field is
            ``1 + 4 * (1 + 2) = 13`` steps - just enough to see the full 12-step (1 h) input.
    """

    def __init__(
        self,
        num_nodes: int,
        supports: torch.Tensor | None = None,
        in_features: int = 3,
        horizon: int = 12,
        residual_channels: int = 32,
        dilation_channels: int = 32,
        skip_channels: int = 256,
        end_channels: int = 512,
        blocks: int = 4,
        layers_per_block: int = 2,
        kernel_size: int = 2,
        dropout: float = 0.3,
        adaptive_embed_dim: int = 10,
        use_road_graph: bool = True,
        use_adaptive_adj: bool = True,
        scaler_mean: float = 0.0,
        scaler_std: float = 1.0,
        **_: object,
    ):
        super().__init__()
        self.horizon = horizon
        self.dropout = dropout
        self.use_adaptive_adj = use_adaptive_adj

        # --- Fixed road-graph supports (buffers: saved with the model, never trained) ---
        num_fixed = 2 if use_road_graph else 0
        if supports is None:
            supports = torch.zeros(num_fixed, num_nodes, num_nodes)
        self.register_buffer("supports", supports[:num_fixed].float().clone())
        self.register_buffer("mean", torch.tensor(float(scaler_mean)))
        self.register_buffer("std", torch.tensor(float(scaler_std)))

        # --- Adaptive adjacency: two learnable node-embedding tables ---
        # A_adp = softmax(relu(E1 @ E2)). Each sensor gets a 10-d "source" vector (E1) and a
        # 10-d "target" vector (E2); if sensor i's source vector aligns with j's target vector,
        # the model learns an edge i -> j. relu drops weak/negative links, softmax normalises
        # each row so it behaves like the other transition matrices.
        if use_adaptive_adj:
            self.node_emb_src = nn.Parameter(torch.randn(num_nodes, adaptive_embed_dim))
            self.node_emb_dst = nn.Parameter(torch.randn(adaptive_embed_dim, num_nodes))
        num_supports = num_fixed + int(use_adaptive_adj)
        if num_supports == 0:
            raise ValueError("Graph WaveNet needs the road graph, the adaptive graph, or both.")

        # Lift the 3 input features (speed, time-of-day, day-of-week) into 32 channels.
        self.start_conv = nn.Conv2d(in_features, residual_channels, kernel_size=1)

        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.graph_convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.receptive_field = 1
        for _b in range(blocks):
            dilation = 1
            for _l in range(layers_per_block):
                self.filter_convs.append(
                    nn.Conv2d(residual_channels, dilation_channels, (1, kernel_size), dilation=(1, dilation))
                )
                self.gate_convs.append(
                    nn.Conv2d(residual_channels, dilation_channels, (1, kernel_size), dilation=(1, dilation))
                )
                self.skip_convs.append(nn.Conv2d(dilation_channels, skip_channels, kernel_size=1))
                self.graph_convs.append(
                    DiffusionGraphConv(dilation_channels, residual_channels, num_supports, dropout=dropout)
                )
                self.norms.append(nn.BatchNorm2d(residual_channels))
                self.receptive_field += (kernel_size - 1) * dilation
                dilation *= 2

        # Output head: turn the summed skip features into 12 future values per sensor.
        self.end_conv_1 = nn.Conv2d(skip_channels, end_channels, kernel_size=1)
        self.end_conv_2 = nn.Conv2d(end_channels, horizon, kernel_size=1)

    def current_supports(self) -> list[torch.Tensor]:
        """Fixed road-graph matrices plus (if enabled) the freshly computed adaptive one."""
        sup = list(self.supports.unbind(0))
        if self.use_adaptive_adj:
            sup.append(self.adaptive_adjacency())
        return sup

    def adaptive_adjacency(self) -> torch.Tensor:
        """The learned ``[N, N]`` graph. Useful to visualise after training."""
        return F.softmax(F.relu(self.node_emb_src @ self.node_emb_dst), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: ``[B, T, N, F]`` (speed channel z-scored) -> ``[B, horizon, N]`` mph."""
        x = x.permute(0, 3, 2, 1)  # -> [B, F, N, T]
        # Left-pad time so the receptive field exactly covers the input (12 -> 13 steps).
        if x.size(3) < self.receptive_field:
            x = F.pad(x, (self.receptive_field - x.size(3), 0))
        x = self.start_conv(x)
        supports = self.current_supports()

        skip: torch.Tensor | int = 0
        for i in range(len(self.filter_convs)):
            residual = x
            # 1) Gated temporal convolution (as in WaveNet / LSTMs' gates):
            #    tanh(.) proposes a feature, sigmoid(.) in [0, 1] decides how much of it passes.
            #    Example: the gate can learn to "open" when speeds start dropping sharply and
            #    stay "closed" during steady free-flow. Each dilated conv shrinks time.
            x = torch.tanh(self.filter_convs[i](residual)) * torch.sigmoid(self.gate_convs[i](residual))

            # 2) Skip connection: every layer contributes directly to the output, so both
            #    short-range (5-10 min) and long-range (1 h) patterns reach the head. We keep
            #    only the most recent timesteps so the shapes line up as time shrinks.
            s = self.skip_convs[i](x)
            skip = s + (skip[..., -s.size(3):] if isinstance(skip, torch.Tensor) else 0)

            # 3) Spatial step: mix information between neighbouring sensors.
            x = self.graph_convs[i](x, supports)

            # 4) Residual connection + batch norm: keeps gradients healthy in a deep stack.
            x = x + residual[..., -x.size(3):]
            x = self.norms[i](x)

        assert isinstance(skip, torch.Tensor)
        h = F.relu(skip)  # [B, skip_channels, N, 1]
        h = F.relu(self.end_conv_1(h))
        h = self.end_conv_2(h)  # [B, horizon, N, 1] - one channel per future step
        out = h.squeeze(-1)
        return out * self.std + self.mean
