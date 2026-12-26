"""Step 3: a tiny neural network that learns to guess the next token.

In step 1 we counted. Counting breaks down once the model looks at more than
one thing at a time: with 4,096 tokens there are 4,096^4 possible groups of
four, far too many to count. A neural network solves this by learning
patterns instead of memorising every combination.

This network reads the last 4 tokens and guesses the 5th:

  1. Embedding: each token becomes a list of 64 numbers (its "meaning").
     Tokens used in similar ways, like " virtue" and " justice", end up
     with similar lists. Nobody tells it this; it learns it.
  2. Hidden layer: mixes the 4 tokens' numbers together to spot patterns.
  3. Output: a score for each of the 4,096 tokens, turned into probabilities.

Training repeats one loop thousands of times: guess, measure how wrong the
guess was (the loss), and nudge every number in the network slightly in the
direction that would have made the guess less wrong.

Run it with:  .venv/bin/python step3_tiny_network.py
"""
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tokenizer import Tokenizer

CONTEXT = 4        # how many previous tokens the network sees
EMBED = 64         # numbers per token
HIDDEN = 512       # size of the hidden layer
BATCH = 512        # examples per training step
STEPS = 20000
device = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0)

tok = Tokenizer.load()
train = torch.from_numpy(np.fromfile("data/train.bin", dtype=np.uint16).astype(np.int64))
valid = torch.from_numpy(np.fromfile("data/valid.bin", dtype=np.uint16).astype(np.int64))
# For comparing with step 1, which scored letters rather than tokens.
chars_per_token = len(open("data/valid.txt", encoding="utf-8").read()) / len(valid)


def get_batch(data, generator=None):
    """Pick random spots in the text: CONTEXT tokens in, the next token out."""
    starts = torch.randint(len(data) - CONTEXT - 1, (BATCH,), generator=generator)
    x = torch.stack([data[s:s + CONTEXT] for s in starts])
    y = data[starts + CONTEXT]
    return x.to(device), y.to(device)


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(tok.size, EMBED)
        self.hidden = nn.Linear(CONTEXT * EMBED, HIDDEN)
        self.out = nn.Linear(HIDDEN, tok.size)

    def forward(self, x):                      # x: (batch, CONTEXT) token numbers
        e = self.embed(x).flatten(1)           # (batch, CONTEXT * EMBED)
        h = F.gelu(self.hidden(e))             # (batch, HIDDEN)
        return self.out(h)                     # (batch, vocab) one score per token


@torch.no_grad()
def valid_loss(model):
    model.eval()
    # The same 50 batches every time, so scores are comparable between checks.
    g = torch.Generator().manual_seed(123)
    losses = [F.cross_entropy(model(x), y).item() for x, y in (get_batch(valid, g) for _ in range(50))]
    model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def generate(model, prompt, n=80, temperature=0.8):
    # Pad short prompts with paragraph breaks so there are always CONTEXT tokens.
    ids = tok.encode("\n\n") * CONTEXT + tok.encode(prompt)
    for _ in range(n):
        x = torch.tensor([ids[-CONTEXT:]], device=device)
        probs = F.softmax(model(x)[0] / temperature, dim=-1)
        ids.append(torch.multinomial(probs, 1).item())
    return tok.decode(ids).lstrip("\n")


model = TinyNet().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
print(f"{sum(p.numel() for p in model.parameters()):,} numbers to learn, training on {device}")
print(f"pure guessing would score {math.log(tok.size):.2f} per token\n")

start = time.time()
for step in range(STEPS + 1):
    if step % 2000 == 0:
        loss = valid_loss(model)
        print(f"step {step:5,}  loss {loss:.2f} per token = {loss / chars_per_token:.2f} "
              f"per letter  ({time.time() - start:.0f}s)")
    if step == STEPS:
        break
    # Lower the step size gradually so the network settles in at the end.
    for g in optimizer.param_groups:
        g["lr"] = 3e-3 * 0.5 * (1 + math.cos(math.pi * step / STEPS))
    x, y = get_batch(train)
    loss = F.cross_entropy(model(x), y)        # 1. guess and measure the error
    optimizer.zero_grad()
    loss.backward()                            # 2. work out which way to nudge
    optimizer.step()                           # 3. nudge every number

# --- Peek inside: which tokens did it learn are similar? --------------------
# Only compare tokens seen at least 2,000 times; rarer ones are barely trained.
emb = F.normalize(model.embed.weight, dim=1)
common = torch.bincount(train, minlength=tok.size).to(device) >= 2000
emb = emb * common[:, None]
print("\nTokens the network thinks are most alike:")
for word in [" virtue", " soul", " God", " reason", " pleasure"]:
    i = tok.encode(word)[0]
    near = (emb @ emb[i]).topk(6).indices[1:].tolist()
    print(f"  {word!r:10} -> " + ", ".join(repr(tok.decode([j])) for j in near))

torch.manual_seed(1)
for prompt in ["The soul is", "Virtue is"]:
    print(f"\n{generate(model, prompt)}")
