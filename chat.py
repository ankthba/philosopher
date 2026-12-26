"""Step 6: talk to your philosopher.

Run it with:  .venv/bin/python chat.py
To try another saved version:  PHILOSOPHER=checkpoints/philosopher_v1.pt .venv/bin/python chat.py
Or ask one question:  .venv/bin/python chat.py "Is it ever right to lie?"

Commands while chatting:
  /temp 0.9   how adventurous its answers are (0.3 safe and repetitive,
              1.2 wild); the default is 0.7
  /best 8     write 8 answers and keep the one most about your question;
              8 is the default, and /best 1 turns it off for faster, looser answers
  /again      a new answer to your last question
  /quit       leave

Each question is answered on its own: the model doesn't remember earlier
questions, since 256 tokens of memory is only about one question and answer.
"""
import os
import re
import sys

import torch
import torch.nn.functional as F

from gpt import GPT
from tokenizer import Tokenizer

device = "mps" if torch.backends.mps.is_available() else "cpu"
tok = Tokenizer.load()
END = tok.special["<|end|>"]
checkpoint = torch.load(os.environ.get("PHILOSOPHER", "checkpoints/philosopher.pt"),
                        weights_only=False, map_location=device)
model = GPT(checkpoint["config"]).to(device)
model.load_state_dict(checkpoint["model"])
model.eval()

# A 27-million-number model can't be trusted to respond well to someone in
# real distress, so this check runs first, in plain code, and the model
# doesn't answer at all: a random line of Plato could do real harm here.
DISTRESS = re.compile(r"\b(suicid\w*|kill (my ?self|me)|end (it all|my life)|self[- ]harm"
                      r"|hurt(ing)? myself|want to die|better off without me)\b", re.I)
HELP = ("If you're thinking about hurting yourself, please talk to someone now: a person you "
        "trust, a doctor, or a crisis line. In the US you can call or text 988; elsewhere, "
        "findahelpline.com lists free lines by country. I'm a small model made of old books, "
        "and no substitute for a person.")

settings = {"temperature": 0.7, "top_k": 40, "repetition_penalty": 1.15}
best_of = 8  # in testing, this gave the most on-topic answers


def prompt_for(question):
    return tok.encode(f"<|user|>{question.strip()}<|philosopher|>")


@torch.no_grad()
def average_logprob(prompt, answer_ids):
    """How likely the model finds `answer_ids` after `prompt`, per token."""
    ids = (prompt + answer_ids + [END])[-(model.config.context + 1):]
    x = torch.tensor([ids[:-1]], device=device)
    logprobs = F.log_softmax(model(x)[0].float(), dim=-1)
    n = len(answer_ids) + 1
    targets = torch.tensor(ids[-n:], device=device)
    return logprobs[-n:].gather(1, targets[:, None]).mean().item()


def answer(question, best_of=1):
    prompt = prompt_for(question)
    candidates = [model.generate(prompt, max_new=200, stop=tok.special.values(), **settings)
                  for _ in range(best_of)]
    if best_of > 1:
        # Keep the answer that depends most on the question: how much more
        # likely it is with the question than with an empty one.
        blank = prompt_for("")
        candidates.sort(key=lambda a: average_logprob(prompt, a) - average_logprob(blank, a),
                        reverse=True)
    return tidy(tok.decode(candidates[0]))



def tidy(text):
    """Cosmetic clean-up of an answer; the model itself is unchanged."""
    # Some books mark Greek words like "([Greek: proairesis])", and the model copies it.
    text = re.sub(r"\s*\(?\[Greek:[^\]]*\]\)?", "", text)
    text = " ".join(text.split())
    # An answer cut off by the length limit ends mid-sentence: trim it back
    # to its last full sentence, if there is one.
    if text and text[-1] not in ".?!'\"”’":
        last = max(text.rfind(c) for c in ".?!")
        if last > 0:
            text = text[:last + 1]
    return text


def reply(question):
    if DISTRESS.search(question):
        print(f"\n{HELP}\n")
        return
    print(f"\nPhilosopher: {answer(question, best_of)}\n")


def main():
    global best_of
    if len(sys.argv) > 1:
        reply(" ".join(sys.argv[1:]))
        return
    print("Ask your philosopher anything. Type /temp, /best, /again or /quit.\n")
    last = None
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q == "/quit":
            break
        if q.startswith(("/temp", "/best")):
            try:
                value = float(q.split()[1])
                if q.startswith("/temp"):
                    settings["temperature"] = max(0.1, value)
                else:
                    best_of = max(1, int(value))
                print(f"(temperature {settings['temperature']}, best of {best_of})\n")
            except (IndexError, ValueError):
                print("(use it like: /temp 0.9 or /best 8)\n")
            continue
        if q == "/again":
            if last:
                reply(last)
            continue
        last = q
        reply(q)


if __name__ == "__main__":
    main()
