"""Step 4: train the mini GPT on the whole philosophy library.

Same loop as step 3 (guess, measure the error, nudge), with a few additions
that big models rely on:
  - warm-up: start with tiny nudges, since the model is fragile at first
  - checkpoints: save the model whenever it beats its best score on the
    held-back text, so overtraining can never make the saved model worse
  - weight decay: gently pulls numbers towards zero, which discourages
    memorising

Run it with:  .venv/bin/python train_gpt.py
Progress goes to the screen and to logs/pretrain.log.

Options, used for the second, longer run on the bigger library:
  .venv/bin/python train_gpt.py --steps 12000 --name pretrain_v2
saves checkpoints/pretrain_v2.pt and logs to logs/pretrain_v2.log.

To keep training an already trained model instead of starting from zero:
  .venv/bin/python train_gpt.py --resume pretrain --steps 2500 --lr 3e-4 --warmup 100 --name pretrain_v2
"""
import argparse
import math
import pathlib
import time

import numpy as np
import torch

from gpt import GPT, Config
from tokenizer import Tokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=6000)
parser.add_argument("--name", default="pretrain")
parser.add_argument("--resume", help="checkpoint name to start from, such as pretrain")
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--warmup", type=int, default=300)
args = parser.parse_args()

BATCH = 64            # passages per step, each `context` tokens long
STEPS = args.steps    # 6,000 is about 13 passes over the first library
PEAK_LR = args.lr
WARMUP = args.warmup
EVAL_EVERY = 250
device = "mps" if torch.backends.mps.is_available() else "cpu"

pathlib.Path("checkpoints").mkdir(exist_ok=True)
pathlib.Path("logs").mkdir(exist_ok=True)
log_file = open(f"logs/{args.name}.log", "a")

def log(msg):
    print(msg, flush=True)
    log_file.write(msg + "\n")
    log_file.flush()

torch.manual_seed(0)
tok = Tokenizer.load()
config = Config()
train = np.fromfile("data/train.bin", dtype=np.uint16).astype(np.int64)
valid = np.fromfile("data/valid.bin", dtype=np.uint16).astype(np.int64)
chars_per_token = len(open("data/valid.txt", encoding="utf-8").read()) / len(valid)


def get_batch(data, rng):
    starts = rng.integers(0, len(data) - config.context - 1, BATCH)
    x = np.stack([data[s:s + config.context] for s in starts])
    y = np.stack([data[s + 1:s + 1 + config.context] for s in starts])  # each token's next token
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


@torch.no_grad()
def valid_loss(model):
    model.eval()
    rng = np.random.default_rng(123)  # the same batches every time
    total = 0.0
    for _ in range(40):
        with torch.autocast(device, dtype=torch.bfloat16):
            total += model(*get_batch(valid, rng))[1].item()
    model.train()
    return total / 40


def lr_at(step):
    if step < WARMUP:
        return PEAK_LR * step / WARMUP
    progress = (step - WARMUP) / (STEPS - WARMUP)
    return PEAK_LR * (0.06 + 0.94 * 0.5 * (1 + math.cos(math.pi * progress)))


model = GPT(config).to(device)
if args.resume:
    model.load_state_dict(torch.load(f"checkpoints/{args.resume}.pt", weights_only=False)["model"])
    print(f"continuing from checkpoints/{args.resume}.pt")
decay = [p for p in model.parameters() if p.dim() >= 2]
no_decay = [p for p in model.parameters() if p.dim() < 2]
optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                               {"params": no_decay, "weight_decay": 0.0}],
                              lr=PEAK_LR, betas=(0.9, 0.95))
log(f"{sum(p.numel() for p in model.parameters()):,} numbers to learn, "
    f"{len(train):,} training tokens, {STEPS * BATCH * config.context / len(train):.1f} passes")

rng = np.random.default_rng(0)
best, start = float("inf"), time.time()
for step in range(STEPS + 1):
    if step % EVAL_EVERY == 0:
        loss = valid_loss(model)
        saved = ""
        if loss < best:
            best = loss
            torch.save({"model": model.state_dict(), "config": config, "step": step,
                        "valid_loss": loss}, f"checkpoints/{args.name}.pt")
            saved = "  saved"
        elapsed = time.time() - start
        log(f"step {step:5,}  loss {loss:.3f} per token = {loss / chars_per_token:.3f} per letter"
            f"  ({elapsed / 60:.1f} min){saved}")
        if step % 1000 == 0 and step > 0:
            sample = model.generate(tok.encode("The soul is"), max_new=60)
            log("  sample: The soul is" + tok.decode(sample).replace("\n", " "))
            model.train()
    if step == STEPS:
        break
    for g in optimizer.param_groups:
        g["lr"] = lr_at(step)
    x, y = get_batch(train, rng)
    with torch.autocast(device, dtype=torch.bfloat16):
        _, loss = model(x, y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # stops any one nudge being too big
    optimizer.step()

log(f"done: best held-back loss {best:.3f} per token, saved in checkpoints/{args.name}.pt")
