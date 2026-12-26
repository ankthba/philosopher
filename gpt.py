"""Step 4: the mini GPT itself.

The step 3 network could only see 4 tokens back, and gave each one a fixed
slot. A transformer can see hundreds of tokens back, and it decides for
itself which earlier tokens matter for the next guess. That's attention.

How attention works, roughly: every token makes three lists of numbers.
  - a query: "what am I looking for?"
  - a key:   "what do I contain?"
  - a value: "what will I pass on if someone looks at me?"
Each token compares its query with the keys of every earlier token. The
better the match, the more of that token's value it takes in. So in
"The soul, said Socrates, is immortal", the word "immortal" can look
straight back at "soul" and skip the words in between.

A GPT is a stack of identical blocks. Each block does two things:
  1. Attention: tokens gather information from earlier tokens.
  2. A small network (like step 3's) that thinks about what was gathered.
Stacking 8 blocks lets it build up from spelling and grammar in the early
blocks to topics and argument structure in the later ones.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int = 4096      # number of different tokens (from our tokenizer)
    context: int = 256     # how many tokens it can see at once (~1,000 characters)
    layers: int = 8        # how many blocks are stacked
    heads: int = 8         # attention runs 8 times in parallel, each looking for different things
    width: int = 512       # numbers per token inside the model
    dropout: float = 0.2   # randomly blanks 20% of numbers in training, so it can't just memorise


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads = c.heads
        self.qkv = nn.Linear(c.width, 3 * c.width)   # makes queries, keys and values in one go
        self.proj = nn.Linear(c.width, c.width)
        self.dropout = c.dropout

    def forward(self, x):
        B, T, W = x.shape
        q, k, v = self.qkv(x).split(W, dim=2)
        # Split into heads: (batch, heads, tokens, numbers per head)
        q, k, v = (t.view(B, T, self.heads, W // self.heads).transpose(1, 2) for t in (q, k, v))
        # Compare queries with keys, and blend values by how well they match.
        # is_causal=True means a token can only look back, never ahead,
        # since when writing, the future doesn't exist yet.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.dropout if self.training else 0)
        return self.proj(y.transpose(1, 2).reshape(B, T, W))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = nn.LayerNorm(c.width)
        self.attn = Attention(c)
        self.norm2 = nn.LayerNorm(c.width)
        self.mlp = nn.Sequential(nn.Linear(c.width, 4 * c.width), nn.GELU(),
                                 nn.Linear(4 * c.width, c.width), nn.Dropout(c.dropout))

    def forward(self, x):
        # "x +" means each block adds to what's there instead of replacing it,
        # which keeps training stable as blocks are stacked.
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class GPT(nn.Module):
    def __init__(self, c=Config()):
        super().__init__()
        self.config = c
        self.tokens = nn.Embedding(c.vocab, c.width)      # what each token means
        self.positions = nn.Embedding(c.context, c.width) # where each token is
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = nn.LayerNorm(c.width)
        self.head = nn.Linear(c.width, c.vocab, bias=False)
        self.head.weight = self.tokens.weight  # reading and writing tokens share one table
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None, mask=None):
        """idx: (batch, tokens). Returns scores for the next token at every position.

        With targets, also returns the loss. With mask, only positions where
        mask is 1 count towards the loss (used in step 5 to train on answers only).
        """
        T = idx.shape[1]
        x = self.drop(self.tokens(idx) + self.positions(torch.arange(T, device=idx.device)))
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.norm(x))
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.view(-1),
                               reduction="none")
        if mask is None:
            return logits, loss.mean()
        mask = mask.view(-1).float()
        return logits, (loss * mask).sum() / mask.sum()

    @torch.no_grad()
    def generate(self, ids, max_new=200, temperature=0.8, top_k=50, stop=None,
                 repetition_penalty=1.0):
        """Keep guessing the next token and appending it.

        temperature: below 1 plays it safer, above 1 is more surprising.
        top_k: only pick from the k most likely tokens, to avoid nonsense.
        repetition_penalty: above 1 makes it less likely to repeat itself.
        stop: a token number, or several, that end generation (like <|end|>).
        """
        self.eval()
        idx = torch.tensor([ids], device=next(self.parameters()).device)
        start = len(ids)
        stop = {stop} if isinstance(stop, int) else set(stop or ())
        for _ in range(max_new):
            logits = self(idx[:, -self.config.context:])[0, -1].float()
            if repetition_penalty != 1.0:
                seen = idx[0, start:].unique()
                logits[seen] = torch.where(logits[seen] > 0, logits[seen] / repetition_penalty,
                                           logits[seen] * repetition_penalty)
            logits = logits / temperature
            if top_k:
                cutoff = logits.topk(top_k).values[-1]
                logits[logits < cutoff] = -float("inf")
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            if nxt.item() in stop:
                break
            idx = torch.cat([idx, nxt[None]], dim=1)
        return idx[0, start:].tolist()
