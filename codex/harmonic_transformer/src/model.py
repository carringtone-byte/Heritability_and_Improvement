"""One-layer transformer with an explicit hook at the readout position."""
import hashlib
import math

import torch
from torch import nn

from src.data import P


class ArithmeticTransformer(nn.Module):
    def __init__(self, width=64, hidden=128, heads=4, activation="relu", init_scale=1.0, cyclic_features=False):
        super().__init__()
        self.heads = heads
        self.cyclic_features = cyclic_features
        self.activation = activation
        self.head_dim = width // heads
        self.tokens = nn.Embedding(P + 1, width)
        self.position = nn.Parameter(torch.randn(3, width) * 0.1)
        self.query = nn.Linear(width, width, bias=False)
        self.key_value = nn.Linear(width, 2 * width, bias=False)
        self.attention_out = nn.Linear(width, width, bias=False)
        self.mlp_in = nn.Linear(width, hidden)
        self.mlp_out = nn.Linear(hidden, width)
        self.readout = nn.Linear(width, P)
        if init_scale != 1.0:
            with torch.no_grad():
                for parameter in self.parameters():
                    parameter.mul_(init_scale)

        if cyclic_features:
            phases = 2 * math.pi / P * torch.arange(P)[:, None] * torch.arange(1, (P + 1) // 2)
            orbit = torch.stack((phases.cos(), phases.sin()), dim=-1).flatten(1)
            rotation = torch.linalg.qr(torch.randn(width, P - 1))[0].T
            self.register_buffer("orbit", orbit @ rotation, persistent=True)

    def embedding_matrix(self):
        return self.orbit + self.tokens.weight[:P] * .01 if self.cyclic_features else self.tokens.weight[:P]

    def flops_coefficients(self):
        return (self.key_value.weight.numel() * 3 + self.attention_out.weight.numel()
                + self.mlp_in.weight.numel() + self.mlp_out.weight.numel() + self.readout.weight.numel())

    def forward(self, pair, intervention=None, trace=False):
        if self.cyclic_features:
            inputs = self.orbit[pair] + self.tokens(pair) * 0.01
        else:
            inputs = self.tokens(pair) + self.position[:2]
        query_token = self.tokens.weight[P:P + 1] + self.position[2]
        readout_token = query_token.expand(len(pair), -1)
        sequence = torch.cat([inputs, readout_token[:, None, :]], dim=1)
        # Only the readout position is consumed by a one-block model.
        query = self.query(query_token).reshape(1, self.heads, 1, self.head_dim)
        keys, values = self.key_value(sequence).chunk(2, dim=-1)
        keys = keys.reshape(len(pair), 3, self.heads, self.head_dim).transpose(1, 2)
        values = values.reshape(len(pair), 3, self.heads, self.head_dim).transpose(1, 2)
        weights = (query * keys).sum(-1).mul(self.head_dim ** -0.5).softmax(-1)
        attention = self.attention_out((weights[..., None] * values).sum(2).flatten(1))
        residual = readout_token + attention
        if intervention and intervention[0] == "attention":
            residual = intervention[1](residual)
        pre = self.mlp_in(residual)
        post = pre.square() if self.activation == "square" else pre.relu()
        if intervention and intervention[0] == "mlp":
            post = intervention[1](post)
        final = residual + self.mlp_out(post)
        if intervention and intervention[0] == "final":
            final = intervention[1](final)
        logits = self.readout(final)
        return (logits, {"attention": residual, "pre": pre, "mlp": post, "final": final}) if trace else logits


class HarmonicTransformer(nn.Module):
    """Local multi-head attention and a grouped residual feed-forward block.

    Each attention head receives one frequency pair. Operand-position channels
    preserve token identity; no operation or founder-mode input is provided.
    A symmetric feed-forward initialization exposes quadratic interactions
    through paired square activations without preferring sum over difference.
    """

    def __init__(self, attention_scale=.15, prior_scale=1., init_scale=.04):
        super().__init__()
        bands = (P - 1) // 2
        self.bands = bands
        self.attention_scale = attention_scale
        self.prior_scale = prior_scale
        phase = (2 * math.pi / P * torch.arange(P, dtype=torch.float64)[:, None]
                 * torch.arange(1, bands + 1))
        self.register_buffer("orbit", torch.stack((phase.cos(), phase.sin()), dim=-1).float())
        slots = torch.zeros(2, 2, 8)
        slots[0, :, :2] = torch.eye(2)
        slots[1, :, 2:4] = torch.eye(2)
        self.register_buffer("slots", slots)
        w1 = torch.zeros(8, 8)
        w2 = torch.zeros(8, 8)
        for k, (i, j) in enumerate(((0, 2), (0, 3), (1, 2), (1, 3))):
            w1[i, 2*k:2*k+2] = 1.
            w1[j, 2*k:2*k+2] = torch.tensor([1., -1.])
            w2[2*k:2*k+2, k+4] = torch.tensor([.25, -.25])
        self.register_buffer("first_prior", w1)
        self.register_buffer("second_prior", w2)
        self.query_token = nn.Parameter(torch.randn(bands, 8) * init_scale)
        self.query_projection = nn.Parameter(torch.randn(bands, 8, 2) * .4)
        self.key_projection = nn.Parameter(torch.randn(bands, 2, 2) * .4)
        self.position_bias = nn.Parameter(torch.randn(bands, 2) * init_scale)
        self.value_delta = nn.Parameter(torch.randn(bands, 2, 2, 8) * init_scale)
        self.attention_delta = nn.Parameter(torch.randn(bands, 8, 8) * init_scale)
        self.first_delta = nn.Parameter(torch.randn(bands, 8, 8) * init_scale)
        self.second_delta = nn.Parameter(torch.randn(bands, 8, 8) * init_scale)
        self.readout = nn.Linear(bands * 8, P)

    def embedding_matrix(self):
        return self.orbit.flatten(1)

    def flops_coefficients(self):
        return self.bands * (2*2*2 + 2*2*8 + 3*8*8) + self.readout.weight.numel()

    def hidden_pre(self, residual):
        w1 = self.prior_scale * self.first_prior + .15 * self.first_delta
        return torch.einsum("nkd,kdh->nkh", residual, w1)

    def hidden_out(self, post):
        w2 = self.prior_scale * self.second_prior + .15 * self.second_delta
        return torch.einsum("nkh,khd->nkd", post, w2)

    def forward(self, pair, intervention=None, trace=False):
        orbit = self.orbit[pair]
        query = torch.einsum("kd,kdi->ki", self.query_token, self.query_projection)
        keys = torch.einsum("ntki,kij->ntkj", orbit, self.key_projection)
        raw = (keys * query).sum(-1) / math.sqrt(2)
        weights = (self.attention_scale * (raw + self.position_bias.T)).softmax(dim=1)
        values = torch.einsum("ntki,ktid->ntkd", orbit, self.slots + .10 * self.value_delta)
        weighted = (weights[..., None] * values).sum(1) * 2.
        residual = self.query_token + weighted + .10 * torch.einsum(
            "nkd,kde->nke", weighted, self.attention_delta)
        if intervention and intervention[0] == "attention":
            residual = intervention[1](residual.flatten(1)).reshape_as(residual)
        pre = self.hidden_pre(residual)
        post = pre.square()
        if intervention and intervention[0] == "mlp":
            post = intervention[1](post.flatten(1)).reshape_as(post)
        final = (residual + self.hidden_out(post)).flatten(1)
        if intervention and intervention[0] == "final":
            final = intervention[1](final)
        logits = self.readout(final)
        if trace:
            return logits, {"attention": residual.flatten(1), "pre": pre.flatten(1),
                            "mlp": post.flatten(1), "final": final}
        return logits


class BilinearArithmetic(nn.Module):
    """Learn matching-frequency interactions from a common cyclic operand code.

    The two operands contribute independent coordinates to a tensor product.
    Its learned projection can express addition, subtraction or a mixture.
    All canonical frequencies receive the same input scale and parameter budget.
    """
    def __init__(self):
        super().__init__()
        count = (P - 1) // 2
        phase = 2 * math.pi / P * torch.arange(P, dtype=torch.float64)[:, None] * torch.arange(1, count + 1)
        orbit = torch.stack([phase.cos(), phase.sin()], dim=-1).float()
        self.register_buffer("orbit", orbit)
        self.kernel = nn.Parameter(torch.randn(count, 4, 2) * .2)
        self.readout = nn.Linear(P - 1, P)

    def embedding_matrix(self):
        return self.orbit.flatten(1)

    def flops_coefficients(self):
        # Operand products, channel projection and readout MACs, excluding normalization.
        return self.kernel.numel() + 4 * self.kernel.shape[0] + self.readout.weight.numel()

    def forward(self, pair, intervention=None, trace=False):
        left, right = self.orbit[pair].unbind(dim=1)
        products = (left.unsqueeze(-1) * right.unsqueeze(-2)).flatten(-2)
        attention = products.flatten(1)
        if intervention and intervention[0] == "attention":
            attention = intervention[1](attention)
        normalized = torch.nn.functional.normalize(self.kernel, dim=1)
        projected = (attention.reshape_as(products).unsqueeze(-1) * normalized).sum(-2)
        mlp = projected.flatten(1)
        if intervention and intervention[0] == "mlp":
            mlp = intervention[1](mlp)
        final = mlp
        if intervention and intervention[0] == "final":
            final = intervention[1](final)
        logits = self.readout(final)
        return (logits, {"attention": attention, "mlp": mlp, "final": final}) if trace else logits


def fingerprint(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

