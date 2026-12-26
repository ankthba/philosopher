# Philosopher

A small language model for philosophy, written from scratch in PyTorch and
trained on a Mac. Ask it a philosophical question and it answers in the voice
of the old books it read.

Its answers are hit or miss: it sounds like the books more than it reasons
from them.

```
You: What is the meaning of happiness?
Philosopher: It is not the idea of a happiness which is the source of all good
and evil, but of happiness.
```

## How it works

- **Tokenizer** (`tokenizer.py`): byte-level BPE with 4,096 tokens, written
  from scratch, plus three special tokens that mark a question, an answer and
  the end of a reply.
- **Model** (`gpt.py`): a 27-million-parameter GPT with 8 layers, 8 heads, a
  width of 512 and a 256-token context.
- **Library**: 120 public-domain books from Project Gutenberg, about
  12 million tokens of Plato, Aristotle, Confucius, Hume, Kant, Nietzsche,
  Mill, Wollstonecraft, William James and others.
- **Answering** (`build_qa.py`, `definitions.py`, `finetune.py`): about 900
  question-and-answer pairs mined from the books themselves (dialogue
  exchanges, passages that pose and answer a question, and plain definitions
  like "Hope is the power of being cheerful..." found by counting the text),
  plus 75 written by hand. Only the answers are trained on.
- **Chat** (`chat.py`): each reply is the best of eight drafts, ranked by how
  much more likely the question makes it. A plain-code check answers messages
  about self-harm with crisis lines and never lets the model reply to them.

The earlier steps are kept too: `step1_letter_counts.py` (a letter-counting
model) and `step3_tiny_network.py` (a small neural network), each scored on
the same held-back text.

| Step | Held-back loss, per letter |
| --- | --- |
| Letter counts | 2.38 |
| Tiny network | 1.11 |
| GPT, 70 books | 0.883 |
| GPT, 120 books, trained longer | 0.860 |

## Try it

The trained model is attached to the
[latest release](https://github.com/ankthba/philosopher/releases/latest)
(110 MB). Download it into `checkpoints/` and ask it something:

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p checkpoints
curl -L -o checkpoints/philosopher.pt https://github.com/ankthba/philosopher/releases/latest/download/philosopher.pt
.venv/bin/python chat.py
```

## Train it yourself

Needs Python 3.12 and about two hours on an Apple Silicon Mac (it uses the
GPU through MPS, or the CPU elsewhere). The released model was trained in
stages as books were added, so this one-pass recipe gives a similar model,
not an identical one.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python download_books.py      # the 120 books, about 52 MB
.venv/bin/python prepare_data.py        # clean them into data/library.txt
.venv/bin/python tokenizer.py           # encode with tokenizer.json (--retrain to build a new one)
.venv/bin/python train_gpt.py --steps 12000 --name pretrain
.venv/bin/python build_qa.py            # the question-and-answer pairs
.venv/bin/python finetune.py --base pretrain --out philosopher
.venv/bin/python chat.py
```

`chat.py` also takes a single question, `chat.py "What is courage?"`, and
`test_questions.py` asks a fixed set of 12 questions it has never seen, to
compare versions fairly.
