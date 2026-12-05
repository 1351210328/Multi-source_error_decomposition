"""Permutation-equivariant support interactions and an optional affine global latent."""
import math

import torch
from torch import nn
import torch.nn.functional as F


class AttentionBlock(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.query_norm = nn.LayerNorm(width)
        self.key_norm = nn.LayerNorm(width)
        self.attend = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.feed = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2*width), nn.SiLU(),
                                  nn.Dropout(dropout), nn.Linear(2*width, width))

    def forward(self, query, keys, pad=None):
        values = self.key_norm(keys)
        attended = self.attend(self.query_norm(query), values, values,
                               key_padding_mask=pad, need_weights=False)[0]
        hidden = query + attended
        return hidden + self.feed(hidden)

    def read_chunks(self, query, keys, pad, chunk):
        """Project the complete support only once for all query chunks."""
        attention = self.attend
        width, heads = attention.embed_dim, attention.num_heads
        w, b = attention.in_proj_weight, attention.in_proj_bias
        packed = F.linear(self.key_norm(keys), w[width:], b[width:])
        def split_heads(x):
            return x.unflatten(-1, (heads, width//heads)).transpose(1, 2)

        key, value = (split_heads(v) for v in packed.chunk(2, dim=-1))
        mask = None if pad is None else ~pad[:, None, None, :]
        projected = split_heads(F.linear(self.query_norm(query), w[:width], b[:width]))
        read = [F.scaled_dot_product_attention(part, key, value, attn_mask=mask,
                                               dropout_p=attention.dropout if self.training else 0.)
                for part in projected.split(chunk, dim=2)]
        hidden = query + attention.out_proj(torch.cat(read, 2).transpose(1, 2).flatten(-2))
        return hidden + self.feed(hidden)


class Interaction(nn.Module):
    def __init__(self, width, heads, dropout, points, variant):
        super().__init__()
        self.variant = variant
        if variant == "E1":
            self.row = nn.Sequential(nn.Linear(width, 2*width), nn.SiLU(), nn.Linear(2*width, width))
        else:
            self.read = AttentionBlock(width, heads, dropout)
            if variant != "E3":
                self.inducing = nn.Parameter(torch.randn(points, width) / math.sqrt(width))
                self.write = AttentionBlock(width, heads, dropout)

    def forward(self, tokens, pad):
        if self.variant == "E1":
            return self.row(tokens)
        if self.variant == "E3":
            return self.read(tokens, tokens, pad)
        summary = self.read(self.inducing.expand(len(tokens), -1, -1), tokens, pad)
        return self.write(tokens, summary)


class SetAttention(nn.Module):
    """Batch-first. Padded support rows can contain arbitrary values, including NaN."""
    def __init__(self, width, config, latent=False):
        super().__init__()
        self.variant = config.get("ablation")
        self.chunk = config.get("query_chunk", 64)
        self.latent = config.get("latent", 16) if latent else 0
        self.token = nn.Linear(width+8, width)
        heads = config.get("heads", 4)
        dropout = config.get("dropout", 0.)
        self.blocks = nn.ModuleList(
            Interaction(width, heads, dropout, config.get("inducing", 32), self.variant)
            for _ in range(config.get("isab_layers", 2)))
        if self.variant != "E4":
            self.seed = nn.Parameter(torch.randn(1, width) / math.sqrt(width))
            self.pool = AttentionBlock(width, heads, dropout)
        if self.variant not in ("E2", "F2"):
            self.cross = AttentionBlock(width, heads, dropout)
        self.decode = nn.Sequential(nn.Linear(3*width + 1, width), nn.SiLU(), nn.Dropout(dropout))
        self.center = nn.Linear(width, 12)
        if latent:
            prior_dim = 2*width if self.variant == "F4" else width
            self.prior = nn.Sequential(nn.Linear(prior_dim, width), nn.SiLU(), nn.Linear(width, 2*self.latent))
            self.recognition = nn.Sequential(nn.Linear(width+12, width), nn.SiLU())
            self.posterior = nn.Sequential(nn.Linear(2*width, width), nn.SiLU(), nn.Linear(width, 2*self.latent))
            self.loading = nn.Linear(width, 12*self.latent)

    def forward(self, support, observed, query, pad=None, target=None):
        if not support.size(1):
            raise ValueError("Empty support")
        if pad is None:
            count = query.new_full((len(query), 1, 1), support.size(1))
        else:
            if pad.all(1).any():
                raise ValueError("Empty support")
            count = (~pad).sum(1).to(query.dtype)[:, None, None]
        raw = torch.cat((support, observed), -1)
        if pad is not None:
            raw = raw.masked_fill(pad[..., None], 0.)
        tokens = self.token(raw)
        for block in self.blocks:
            tokens = block(tokens, pad)
            if pad is not None:
                tokens = tokens.masked_fill(pad[..., None], 0.)
        if self.variant == "E4":
            context = tokens.sum(1, keepdim=True) / count
        else:
            context = self.pool(self.seed.expand(len(query), -1, -1), tokens, pad)
        if self.variant in ("E2", "F2"):
            local = torch.zeros_like(query)
        else:
            local = self.cross.read_chunks(query, tokens, pad, self.chunk)
        global_code = context.expand_as(query)
        size = (count.log() / math.log(512.)).expand(-1, query.size(1), -1)
        if self.variant == "F2":
            global_code, size = torch.zeros_like(global_code), torch.zeros_like(size)
        hidden = self.decode(torch.cat((query, local, global_code, size), -1))
        center = self.center(hidden)
        if not self.latent:
            return center, {}
        return self.latent_prediction(hidden, center, local, context, target)

    def latent_prediction(self, hidden, center, local, context, target):
        prior_input = context
        if self.variant == "F4":
            prior_input = torch.cat((context.expand_as(local), local), -1)
        mu, logvar = self.prior(prior_input).chunk(2, -1)
        logvar = logvar.clamp(-10., 6.)
        loading = self.loading(hidden).unflatten(-1, (12, self.latent))
        predicted = center + (loading @ mu.unsqueeze(-1)).squeeze(-1)
        if target is None:
            return predicted, {"factor": loading * (0.5*logvar).exp().unsqueeze(-2)}
        # Only the recognition path can see the query labels. The KL sums over
        # latent dimensions once per global distribution, never per query row.
        recognition = self.recognition(torch.cat((hidden[:, -target.size(1):], target), -1))
        if self.variant != "F4":
            recognition = recognition.mean(1, keepdim=True)
        params = self.posterior(torch.cat((recognition, context.expand_as(recognition)), -1))
        mean, variance_log = params.chunk(2, -1)
        variance_log = variance_log.clamp(-10., 6.)
        kl = 0.5*(logvar - variance_log + (variance_log.exp() + (mean-mu).square()) * (-logvar).exp() - 1)
        reconstruction = center + (loading @ mean.unsqueeze(-1)).squeeze(-1)
        trace = (loading.square() * variance_log.exp().unsqueeze(-2)).sum(-1).mean()
        return reconstruction, {"trace": trace, "kl": kl.sum(-1).mean(),
                                "loading_rms": loading.detach().square().mean().sqrt(),
                                "prior_ge": (predicted.detach()[:, -target.size(1):]-target).square().mean()}
