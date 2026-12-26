"""Step 5: teach the mini GPT to answer questions.

After step 4 the model can only continue text: give it a question and it
might write three more questions. Here we keep training it, gently, on
examples shaped like a conversation:

    <|user|>Is it ever right to lie?<|philosopher|> It seems to me...<|end|>

Two details make this work:
  - Only the answer counts. The loss ignores the question tokens, so the
    model learns how to reply, not how to ask.
  - Small nudges. The step size is 10 times smaller than in step 4, so
    it learns the new habit without forgetting what it read.
  - Extra weight for the hand-written examples. They're the only ones
    phrased like modern questions, so each appears WRITTEN_REPEAT times.

Run it with:  .venv/bin/python finetune.py
Saves the best version (by score on held-back examples) to
checkpoints/philosopher.pt.

Options:  --base pretrain_v2 --out philosopher_v3 --written-repeat 2
start from checkpoints/pretrain_v2.pt and save checkpoints/philosopher_v3.pt.
"""
import argparse
import json
import math
import random
import time

import torch

from gpt import GPT
from tokenizer import Tokenizer

BATCH = 16
parser = argparse.ArgumentParser()
parser.add_argument("--base", default="pretrain")
parser.add_argument("--out", default="philosopher")
parser.add_argument("--written-repeat", type=int, default=4)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--epochs", type=int, default=12)
args = parser.parse_args()
EPOCHS = args.epochs
LR = args.lr
WRITTEN_REPEAT = args.written_repeat
OUT = f"checkpoints/{args.out}.pt"
device = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0)
random.seed(0)

tok = Tokenizer.load()
END, PHIL = tok.special["<|end|>"], tok.special["<|philosopher|>"]
checkpoint = torch.load(f"checkpoints/{args.base}.pt", weights_only=False)
config = checkpoint["config"]
model = GPT(config).to(device)
model.load_state_dict(checkpoint["model"])


def load(path, written_only=None):
    """Each example -> (tokens, mask), where mask is 1 on the answer tokens.

    written_only=True keeps only hand-written examples, False only book ones.
    """
    examples = []
    for line in open(path):
        row = json.loads(line)
        if written_only is not None and (row["source"] == "written") != written_only:
            continue
        ids = tok.encode(row["text"])[:config.context + 1]
        answer_start = ids.index(PHIL) + 1
        mask = [0] * answer_start + [1] * (len(ids) - answer_start)
        examples.append((ids, mask))
    return examples


def batches(examples, shuffle):
    order = list(range(len(examples)))
    if shuffle:
        random.shuffle(order)
    for i in range(0, len(order), BATCH):
        group = [examples[j] for j in order[i:i + BATCH]]
        width = max(len(ids) for ids, _ in group)
        # Pad shorter examples so they line up; padding never counts (mask 0).
        x = torch.tensor([ids[:-1] + [END] * (width - len(ids)) for ids, _ in group])
        y = torch.tensor([ids[1:] + [END] * (width - len(ids)) for ids, _ in group])
        m = torch.tensor([mask[1:] + [0] * (width - len(ids)) for ids, mask in group])
        yield x.to(device), y.to(device), m.to(device)


@torch.no_grad()
def group_loss(examples):
    model.eval()
    losses = []
    for x, y, m in batches(examples, shuffle=False):
        with torch.autocast(device, dtype=torch.bfloat16):
            losses.append(model(x, y, m)[1].item())
    model.train()
    return sum(losses) / len(losses)


def valid_loss():
    """Book and hand-written examples count equally, however many there are."""
    books, written = group_loss(valid_books), group_loss(valid_written)
    return (books + written) / 2, books, written


def answer(question):
    prompt = tok.encode(f"<|user|>{question}<|philosopher|>")
    return tok.decode(model.generate(prompt, max_new=150, temperature=0.7, top_k=40,
                                     stop=tok.special.values(), repetition_penalty=1.15)).strip()


train = load("data/qa_train.jsonl", written_only=False) + \
    load("data/qa_train.jsonl", written_only=True) * WRITTEN_REPEAT
valid_books = load("data/qa_valid.jsonl", written_only=False)
valid_written = load("data/qa_valid.jsonl", written_only=True)
valid = valid_books + valid_written
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1, betas=(0.9, 0.95))
total_steps = EPOCHS * math.ceil(len(train) / BATCH)
print(f"{len(train)} training examples, {len(valid)} held back, {total_steps} steps")

best, books, written = valid_loss()
print(f"before: held-back answer loss {best:.3f} (books {books:.3f}, hand-written {written:.3f})")
print("  Is it ever right to lie? ->", answer("Is it ever right to lie?")[:300])
torch.save({"model": model.state_dict(), "config": config}, OUT)

step, start = 0, time.time()
for epoch in range(1, EPOCHS + 1):
    model.train()
    for x, y, m in batches(train, shuffle=True):
        for g in optimizer.param_groups:
            g["lr"] = LR * 0.5 * (1 + math.cos(math.pi * step / total_steps))
        with torch.autocast(device, dtype=torch.bfloat16):
            _, loss = model(x, y, m)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
    loss, books, written = valid_loss()
    saved = ""
    if loss < best:
        best = loss
        torch.save({"model": model.state_dict(), "config": config, "epoch": epoch},
                   OUT)
        saved = "  saved"
    print(f"epoch {epoch:2}  held-back answer loss {loss:.3f} (books {books:.3f}, "
          f"hand-written {written:.3f})  ({time.time() - start:.0f}s){saved}")

model.load_state_dict(torch.load(OUT, weights_only=False)["model"])
torch.manual_seed(1)
print("\nafter:")
for q in ["Is it ever right to lie?", "What is the good life?", "Should I fear death?"]:
    print(f"\nQ: {q}\nA: {answer(q)}")
