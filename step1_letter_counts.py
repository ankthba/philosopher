"""Step 1: the simplest possible language model.

A language model does one thing: given some text, it guesses what comes
next. Here, "what comes next" is one letter, and the model only looks at
the single letter before it.

Training is just counting: how often is "h" followed by "e"? By "a"?
Generating is rolling a weighted die using those counts, over and over.

Run it with:  python3.12 step1_letter_counts.py
"""
import math
import random
from collections import Counter, defaultdict

train = open("data/library.txt", encoding="utf-8").read()
valid = open("data/valid.txt", encoding="utf-8").read()
alphabet = sorted(set(train) | set(valid))

# --- Training: count every pair of neighbouring letters. -------------------
counts = defaultdict(Counter)          # counts["h"]["e"] = times "h" -> "e"
for prev, nxt in zip(train, train[1:]):
    counts[prev][nxt] += 1

def probability(prev, nxt):
    """Chance that `nxt` follows `prev`. The +1 means nothing is impossible."""
    row = counts[prev]
    return (row[nxt] + 1) / (sum(row.values()) + len(alphabet))

# --- Peek inside: what does the model think follows "q" and "t"? ------------
for letter in "qt":
    top = counts[letter].most_common(5)
    total = sum(counts[letter].values())
    print(f"after {letter!r}: " + ", ".join(f"{n!r} {c / total:.0%}" for n, c in top))

# --- Score it: the "loss". ---------------------------------------------------
# For each letter of text the model has never seen, ask how surprised it was:
# -log(probability it gave the right answer). Lower is better. This one
# number is how we'll compare every model we build from here on.
sample = valid[:200_000]
loss = -sum(math.log(probability(p, n)) for p, n in zip(sample, sample[1:])) / (len(sample) - 1)
print(f"\nloss: {loss:.2f}   (pure guessing among {len(alphabet)} characters would be "
      f"{math.log(len(alphabet)):.2f})")

# --- Generate: start with a letter, then keep rolling the die. --------------
random.seed(0)
letter, out = "T", ["T"]
for _ in range(400):
    row = counts[letter]
    letter = random.choices(list(row), weights=row.values())[0]
    out.append(letter)
print("\nGenerated text:\n" + "".join(out))
