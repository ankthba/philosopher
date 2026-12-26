"""Step 2: our own tokenizer, built from scratch.

Models don't read letters or words; they read numbers called tokens.
Step 1 used one token per letter, which works but is wasteful: the model
has to spell out "philosophy" in ten separate guesses.

This file builds a Byte Pair Encoding (BPE) tokenizer, the same method GPT
uses. The idea fits in one sentence:

    Start with single bytes, then repeatedly find the pair of tokens that
    appears together most often in the books, and glue it into a new token.

After a few thousand glues, common words like " the" and " virtue" are
single tokens, while rare words get built out of pieces (" Zarath" "ustra").
Any text can still be written, since single bytes are always available.

Run it with:  python3.12 tokenizer.py
That trains the tokenizer on the books, saves it to tokenizer.json, and
turns the library into token numbers in data/train.bin and data/valid.bin.
If tokenizer.json already exists, it's reused rather than retrained, since
a new tokenizer would make every model trained so far unreadable. Pass
--retrain to train a new one anyway.
"""
import array
import json
import re
import time
from collections import Counter, defaultdict

VOCAB_SIZE = 4096  # total number of different tokens the model will know

# Special tokens aren't made of text. We'll use them in step 5 to mark where
# a question starts, where the answer starts, and where a passage ends.
SPECIAL = ["<|end|>", "<|user|>", "<|philosopher|>"]

# Before gluing, we cut text into words, so a token never spans two words
# (otherwise we'd waste tokens on things like "the." and "of the").
# Each word keeps the space in front of it: " virtue" rather than "virtue".
WORDS = re.compile(r" ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")


def merge(ids, pair, new_id):
    """Replace every neighbouring `pair` in `ids` with `new_id`."""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class Tokenizer:
    def __init__(self, merges):
        self.merges = merges  # {(token_a, token_b): new_token}, in the order learned
        # Each token's text, as bytes: 0-255 are single bytes, then each
        # merged token is the bytes of its two parts joined together.
        self.vocab = {i: bytes([i]) for i in range(256)}
        for (a, b), new_id in merges.items():
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
        first_special = 256 + len(merges)
        self.special = {s: first_special + i for i, s in enumerate(SPECIAL)}
        for s, i in self.special.items():
            self.vocab[i] = s.encode()
        self.size = len(self.vocab)
        self._cache = {}

    # --- Training ------------------------------------------------------------
    @classmethod
    def train(cls, text, vocab_size=VOCAB_SIZE, verbose=True):
        num_merges = vocab_size - 256 - len(SPECIAL)
        counts = Counter(WORDS.findall(text))
        words = [list(w.encode("utf-8")) for w in counts]  # each word as bytes
        freq = list(counts.values())

        # How often each neighbouring pair appears, and in which words.
        pairs, where = Counter(), defaultdict(set)
        for i, w in enumerate(words):
            for p in zip(w, w[1:]):
                pairs[p] += freq[i]
                where[p].add(i)

        merges, start = {}, time.time()
        for step in range(num_merges):
            best = max(pairs, key=pairs.get)       # the most common pair
            new_id = 256 + step
            merges[best] = new_id
            # Glue it in every word that contains it, keeping counts up to date.
            for i in where.pop(best):
                w = words[i]
                for p in zip(w, w[1:]):
                    pairs[p] -= freq[i]
                w = words[i] = merge(w, best, new_id)
                for p in zip(w, w[1:]):
                    pairs[p] += freq[i]
                    where[p].add(i)
            del pairs[best]
            if verbose and (step + 1) % 500 == 0:
                print(f"  {step + 1:,}/{num_merges:,} merges ({time.time() - start:.0f}s)")
        return cls(merges)

    # --- Using it ------------------------------------------------------------
    def _encode_word(self, word):
        if word not in self._cache:
            ids = list(word.encode("utf-8"))
            # Apply glues in the order they were learned, as in training.
            while len(ids) > 1:
                pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
                if pair not in self.merges:
                    break
                ids = merge(ids, pair, self.merges[pair])
            self._cache[word] = ids
        return self._cache[word]

    def encode(self, text):
        """Text -> list of token numbers. Special tokens are recognised."""
        ids = []
        parts = re.split("(" + "|".join(map(re.escape, SPECIAL)) + ")", text)
        for part in parts:
            if part in self.special:
                ids.append(self.special[part])
            else:
                for word in WORDS.findall(part):
                    ids.extend(self._encode_word(word))
        return ids

    def decode(self, ids):
        """List of token numbers -> text."""
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    # --- Saving and loading --------------------------------------------------
    def save(self, path="tokenizer.json"):
        with open(path, "w") as f:
            json.dump({"merges": [[a, b] for a, b in self.merges]}, f)

    @classmethod
    def load(cls, path="tokenizer.json"):
        with open(path) as f:
            pairs = json.load(f)["merges"]
        return cls({(a, b): 256 + i for i, (a, b) in enumerate(pairs)})


if __name__ == "__main__":
    import os
    import sys
    train_text = open("data/library.txt", encoding="utf-8").read()
    valid_text = open("data/valid.txt", encoding="utf-8").read()

    if os.path.exists("tokenizer.json") and "--retrain" not in sys.argv:
        print("Reusing tokenizer.json (pass --retrain to learn a new one)")
        tok = Tokenizer.load()
    else:
        print("Learning which pieces to glue together...")
        tok = Tokenizer.train(train_text)
        tok.save()

    show = lambda i: repr(tok.vocab[i].decode("utf-8", errors="replace"))
    print("\nFirst 15 glues learned:", " ".join(show(256 + i) for i in range(15)))
    longest = sorted(range(256, 256 + len(tok.merges)), key=lambda i: -len(tok.vocab[i]))
    print("Longest tokens:", " ".join(show(i) for i in longest[:12]))

    sentence = "The unexamined life is not worth living, said Zarathustra."
    ids = tok.encode(sentence)
    print(f"\n{sentence!r}\n -> {len(ids)} tokens: " + "|".join(tok.decode([i]) for i in ids))
    print(" -> as numbers:", ids)

    assert tok.decode(tok.encode(valid_text)) == valid_text, "round trip failed"
    print("\nRound trip check passed: decode(encode(text)) gives back the exact text.")

    sets = [("train", train_text), ("valid", valid_text)]
    if os.path.exists("data/valid_extra.txt"):
        sets.append(("valid_extra", open("data/valid_extra.txt", encoding="utf-8").read()))
    for name, text in sets:
        ids = tok.encode(text)
        array.array("H", ids).tofile(open(f"data/{name}.bin", "wb"))
        print(f"data/{name}.bin: {len(ids):,} tokens, "
              f"{len(text) / len(ids):.1f} characters per token")
