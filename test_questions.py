"""Step 6: ask the philosopher a fixed set of questions it has never seen.

Run it after any change to compare answers fairly: same questions, same
random seed.

  .venv/bin/python test_questions.py
  .venv/bin/python test_questions.py --best-of 8     (see chat.py for what this does)
  .venv/bin/python test_questions.py --temperature 0.5
"""
import argparse
import json

import torch

QUESTIONS = [
    "Is it wrong to break a promise?",
    "What is courage?",
    "Why should I be good if no one is watching?",
    "Is happiness the same as pleasure?",
    "Can we know anything for certain?",
    "What makes a true friend?",
    "Should we obey unjust laws?",
    "Is anger ever useful?",
    "What happens to the soul after death?",
    "Are you wise?",
    "What will the weather be tomorrow?",
    "How should I spend my life?",
]

parser = argparse.ArgumentParser()
parser.add_argument("--best-of", type=int, default=1)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--temperature", type=float, default=0.7)
args = parser.parse_args()

import chat  # loads the model; asking nothing on the command line

seen = {json.loads(l)["question"].strip().lower() for l in open("data/qa_train.jsonl")}
for q in QUESTIONS:
    assert q.lower() not in seen, f"{q!r} is a training question"

chat.settings["temperature"] = args.temperature
torch.manual_seed(args.seed)
for q in QUESTIONS:
    print(f"Q: {q}\nA: {chat.answer(q, best_of=args.best_of)}\n")
