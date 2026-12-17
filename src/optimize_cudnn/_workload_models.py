"""Reference architectures for the built-in benchmark workloads."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def build_model(name: str, shape: tuple[int, ...], num_classes: int) -> nn.Module:
    if name == "resnet18":
        from torchvision.models import resnet18

        model = resnet18(weights=None, num_classes=num_classes)
        model.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")
        model.maxpool = nn.Identity()
        return model
    if name == "mobilenet_v3_small":
        from torchvision.models import mobilenet_v3_small

        model = mobilenet_v3_small(weights=None, num_classes=num_classes)
        model.features[0][0].stride = (1, 1)
        return model
    if name == "vit_tiny":
        return TinyViT((shape[0], shape[1]), num_classes)
    if name == "gpt_small":
        return SmallGPT(shape[0], num_classes)
    if name == "unet":
        return UNet(num_classes)
    raise ValueError(f"Unknown built-in model {name!r}.")


class TinyViT(nn.Module):
    def __init__(self, shape: tuple[int, int], num_classes: int) -> None:
        super().__init__()
        patch, width = 8, 192
        patch_count = (shape[0] // patch) * (shape[1] // patch)
        self.projection = nn.Conv2d(3, width, patch, stride=patch)
        self.class_token = nn.Parameter(torch.zeros(1, 1, width))
        self.position = nn.Parameter(torch.empty(1, patch_count + 1, width))
        nn.init.normal_(self.position, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=3,
            dim_feedforward=width * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=4, enable_nested_tensor=False)
        # TransformerEncoder clones its input layer, so initialize the attention
        # and feed-forward projections independently.
        for layer in self.encoder.layers:
            nn.init.xavier_uniform_(layer.self_attn.in_proj_weight)
            nn.init.xavier_uniform_(layer.self_attn.out_proj.weight)
            nn.init.xavier_uniform_(layer.linear1.weight)
            nn.init.xavier_uniform_(layer.linear2.weight)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, num_classes)

    def forward(self, images: Tensor) -> Tensor:
        patches = self.projection(images).flatten(2).transpose(1, 2)
        tokens = torch.cat((self.class_token.expand(images.shape[0], -1, -1), patches), dim=1)
        encoded = self.encoder(tokens + self.position)
        return self.head(self.norm(encoded[:, 0]))


class CausalBlock(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attention_out = nn.Linear(width, width)
        self.feed_forward = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )
        self.dropout = nn.Dropout(0.1)

    def forward(self, tokens: Tensor) -> Tensor:
        batch, time, width = tokens.shape
        projections = self.qkv(self.attention_norm(tokens))
        query, key, value = (
            projection.reshape(batch, time, self.heads, width // self.heads).transpose(1, 2)
            for projection in projections.chunk(3, dim=-1)
        )
        attention = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        attended = attention.transpose(1, 2).reshape(batch, time, width)
        tokens = tokens + self.dropout(self.attention_out(attended))
        return tokens + self.dropout(self.feed_forward(tokens))


class SmallGPT(nn.Module):
    def __init__(self, sequence_length: int, vocab_size: int) -> None:
        super().__init__()
        width = 256
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.position = nn.Parameter(torch.empty(1, sequence_length, width))
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.position, std=0.02)
        self.blocks = nn.Sequential(*(CausalBlock(width, heads=4) for _ in range(4)))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab_size, bias=False)
        self.head.weight = self.token_embedding.weight

    def forward(self, tokens: Tensor) -> Tensor:
        embeddings = self.token_embedding(tokens) + self.position[:, : tokens.shape[1]]
        return self.head(self.norm(self.blocks(embeddings)))


def _double_conv(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(8, out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(8, out_channels),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        widths = (32, 64, 128, 256)
        self.encoders = nn.ModuleList(
            _double_conv(in_channels, out_channels)
            for in_channels, out_channels in zip((3, *widths[:-1]), widths)
        )
        self.upsamplers = nn.ModuleList(
            nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
            for in_channels, out_channels in zip(reversed(widths[1:]), reversed(widths[:-1]))
        )
        self.decoders = nn.ModuleList(
            _double_conv(2 * width, width) for width in reversed(widths[:-1])
        )
        self.head = nn.Conv2d(widths[0], num_classes, 1)

    def forward(self, images: Tensor) -> Tensor:
        x = self.encoders[0](images)
        skips = []
        for encoder in self.encoders[1:]:
            skips.append(x)
            x = encoder(F.max_pool2d(x, 2))
        for upsampler, decoder, skip in zip(self.upsamplers, self.decoders, reversed(skips)):
            x = upsampler(x, output_size=skip.shape)
            x = decoder(torch.cat((skip, x), dim=1))
        return self.head(x)
