"""Drop-in training workloads for attention, linear and recurrent layout experiments.

See docs/sequence.md. A layout changes how a tensor is stored, never its logical
shape, values or optimizer ownership. These plugins use public PyTorch operations.
"""
from __future__ import annotations

from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from optimize_cudnn._workload_models import CausalBlock
from optimize_cudnn.workloads import build_workload


class PackedBlock(CausalBlock):
    """Place Q, K and V in separate contiguous [batch, heads, time, dim] buffers."""

    def forward(self, tokens):
        batch, time, width = tokens.shape
        packed = self.qkv(self.attention_norm(tokens)).view(batch, time, 3, self.heads, width // self.heads)
        q, k, v = packed.permute(2, 0, 3, 1, 4).contiguous().unbind(0)
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attended = attention.transpose(1, 2).reshape(batch, time, width)
        tokens = tokens + self.dropout(self.attention_out(attended))
        return tokens + self.dropout(self.feed_forward(tokens))


class BatchAttention(nn.MultiheadAttention):
    """Project TinyViT's unmasked Q, K and V directly in batch order."""

    def forward(self, query, key, value, key_padding_mask=None, need_weights=True,
                attn_mask=None, average_attn_weights=True, is_causal=False):
        if (query is not key or query is not value or need_weights or key_padding_mask is not None
                or attn_mask is not None or is_causal or query.ndim != 3 or not self.batch_first
                or not self._qkv_same_embed_dim or self.bias_k is not None or self.add_zero_attn):
            return super().forward(query, key, value, key_padding_mask=key_padding_mask,
                                   need_weights=need_weights, attn_mask=attn_mask,
                                   average_attn_weights=average_attn_weights, is_causal=is_causal)
        batch, time, width = query.shape
        projections = F.linear(query, self.in_proj_weight, self.in_proj_bias)
        q, k, v = projections.view(batch, time, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.)
        # Preserve nn.MultiheadAttention's output strides. The residual dropout
        # otherwise assigns its random draws to different tokens on CPU.
        output = attended.permute(2, 0, 1, 3).reshape(time, batch, width)
        return self.out_proj(output).transpose(0, 1), None


def _columns(model):
    """Use column-major weights for internal linear maps, avoiding the tied LM head."""
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, nn.Linear) and layer is not model.head:
                layer.weight.set_(layer.weight.t().contiguous().t())


def _transformer(name, *, layout=False, columns=False, **kwargs):
    data = build_workload(name, **kwargs)
    model = data.model
    # Initializing replacement modules must not consume the dropout RNG stream.
    with torch.random.fork_rng(devices=[]):
        if layout and name == "gpt_small":
            for i, block in enumerate(model.blocks):
                replacement = PackedBlock(block.qkv.in_features, block.heads)
                replacement.load_state_dict(block.state_dict())
                model.blocks[i] = replacement
        elif layout and name == "vit_tiny":
            for layer in model.encoder.layers:
                attn = layer.self_attn
                replacement = BatchAttention(attn.embed_dim, attn.num_heads, dropout=attn.dropout,
                                             batch_first=True)
                replacement.load_state_dict(attn.state_dict())
                layer.self_attn = replacement
    if columns:
        _columns(model)
    # Architecture fingerprints intentionally describe shapes and module types.
    # Distinguish physical layouts even if parameter names and shapes coincide.
    return replace(data, model_fingerprint=f"{data.model_fingerprint}:layout={int(layout)}:columns={int(columns)}")


def gpt_packed(**kwargs):
    return _transformer("gpt_small", layout=True, **kwargs)


def gpt_columns(**kwargs):
    return _transformer("gpt_small", columns=True, **kwargs)


def gpt_packed_columns(**kwargs):
    return _transformer("gpt_small", layout=True, columns=True, **kwargs)


def vit_batch(**kwargs):
    return _transformer("vit_tiny", layout=True, **kwargs)


def vit_columns(**kwargs):
    return _transformer("vit_tiny", columns=True, **kwargs)


def vit_batch_columns(**kwargs):
    return _transformer("vit_tiny", layout=True, columns=True, **kwargs)


class WordLSTM(nn.Module):
    """Two-layer word language model with tied input/output weights."""

    def __init__(self, vocab, *, time_major=False, width=256):
        super().__init__()
        self.embedding = nn.Embedding(vocab, width)
        self.lstm = nn.LSTM(width, width, num_layers=2, batch_first=not time_major)
        self.head = nn.Linear(width, vocab, bias=False)
        self.head.weight = self.embedding.weight
        nn.init.normal_(self.embedding.weight, std=.02)

    def forward(self, tokens):
        if not self.lstm.batch_first:
            # Transpose integer IDs before embedding so cuDNN receives a dense
            # time-major input without first copying a full embedding tensor.
            tokens = tokens.transpose(0, 1).contiguous()
        hidden, _ = self.lstm(self.embedding(tokens))
        if not self.lstm.batch_first:
            hidden = hidden.transpose(0, 1)
        return self.head(hidden.contiguous())


def _lstm(time_major, **kwargs):
    data = build_workload("gpt_small", **kwargs)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(kwargs["seed"])
        model = WordLSTM(data.num_classes, time_major=time_major)
    return replace(data, model=model, model_fingerprint=None)


def lstm_default(**kwargs):
    return _lstm(False, **kwargs)


def lstm_time(**kwargs):
    return _lstm(True, **kwargs)
