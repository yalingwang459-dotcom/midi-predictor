"""Small causal music-event Transformer, trained from scratch; MPS/CPU compatible."""
from dataclasses import dataclass, asdict
import torch
from torch import nn
from torch.nn import functional as F
from .tokenizer import TOKENS

@dataclass
class ModelConfig:
    vocab_size: int = len(TOKENS)
    dim: int = 384
    layers: int = 6
    heads: int = 6
    context: int = 1536
    dropout: float = .1

class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=False)
        self.out = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.heads, self.dropout = cfg.heads, cfg.dropout

    def forward(self, x, past=None, use_cache=False):
        batch, length, dim = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = [t.reshape(batch, length, self.heads, dim // self.heads).transpose(1, 2) for t in (q, k, v)]
        past_length = 0 if past is None else past[0].shape[-2]
        if past is not None:
            k, v = torch.cat((past[0], k), dim=-2), torch.cat((past[1], v), dim=-2)
        mask = None
        if past_length and length > 1:
            mask = torch.arange(k.shape[-2], device=x.device)[None, :] <= (past_length + torch.arange(length, device=x.device))[:, None]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=not past_length, dropout_p=self.dropout if self.training else 0.)
        return self.out(y.transpose(1, 2).reshape(batch, length, dim)), (k, v) if use_cache else None

class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(cfg.dim), nn.LayerNorm(cfg.dim)
        self.attention = Attention(cfg)
        self.ff = nn.Sequential(nn.Linear(cfg.dim, 4 * cfg.dim), nn.GELU(), nn.Linear(4 * cfg.dim, cfg.dim), nn.Dropout(cfg.dropout))

    def forward(self, x, past=None, use_cache=False):
        out, cache = self.attention(self.norm1(x), past, use_cache)
        x = x + out
        return x + self.ff(self.norm2(x)), cache

class MusicTransformer(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        if self.cfg.dim % self.cfg.heads:
            raise ValueError("模型维度必须整除注意力头数")
        self.embedding = nn.Embedding(self.cfg.vocab_size, self.cfg.dim)
        self.position = nn.Embedding(self.cfg.context, self.cfg.dim)
        self.blocks = nn.ModuleList([Block(self.cfg) for _ in range(self.cfg.layers)])
        self.norm = nn.LayerNorm(self.cfg.dim)
        self.output = nn.Linear(self.cfg.dim, self.cfg.vocab_size, bias=False)
        self.output.weight = self.embedding.weight
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, tokens, past=None, use_cache=False):
        length = tokens.shape[1]
        offset = 0 if not past else past[0][0].shape[-2]
        if length + offset > self.cfg.context:
            raise ValueError("上下文超长；拒绝悄悄裁掉音乐条件")
        positions = torch.arange(offset, offset + length, device=tokens.device)
        x = self.embedding(tokens) + self.position(positions)
        caches = []
        for i, layer in enumerate(self.blocks):
            x, cache = layer(x, None if past is None else past[i], use_cache)
            caches.append(cache)
        return self.output(self.norm(x)), caches if use_cache else None


def device_for(name="auto"):
    if name == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)
