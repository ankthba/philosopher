"""Step 5: collect question-and-answer examples to teach the model to reply.

Four sources:
  1. Plato's dialogues. Whenever someone asks a real question and the
     reply is a proper answer (not just "Yes, Socrates"), we keep the pair.
  2. Paragraphs in any of the books that open with a question and then
     answer it, like "What then is the remedy? ...", and the questions put
     to Confucius in the Analects ("Tsze-kung asked what constituted the
     superior man. The Master said, ...").
  3. Plain definitions anywhere in the books ("Happiness is ..."), asked
     back as "What is happiness?"; see definitions.py.
  4. Hand-written examples in data/qa_parts/*.jsonl: everyday philosophical
     questions answered in the voice of the old books, plus a few about the
     model itself, things it can't know, and people who are struggling.

Everything becomes one format, using the special tokens from step 2:
    <|user|>question<|philosopher|> answer<|end|>

Run it with:  python3.12 build_qa.py
"""
import json
import pathlib
import random
import re

from definitions import definition_pairs

DATA = pathlib.Path(__file__).parent / "data"
TURN = re.compile(r"^([A-Z][A-Z ]{2,}): (.*)")          # Plato: "MENO: Can you tell me..."
TURN_SHORT = re.compile(r"^([A-Z][A-Za-z]{1,4})\.\s+(.*)")  # Berkeley, Xenophon: "PHIL.  But..."
SHORT_STYLE = {"pg4724", "pg1177"}


def dialogue_turns(path):
    """Yield (speaker, text) for each speech in a Jowett-style dialogue."""
    text = path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    pattern = TURN_SHORT if path.stem in SHORT_STYLE else TURN
    speaker, lines = None, []
    for line in text.split("\n"):
        m = pattern.match(line)
        if m or not line.strip():
            if speaker and lines:
                yield speaker, " ".join(" ".join(lines).split())
            speaker, lines = (m.group(1), [m.group(2)]) if m else (None, [])
        elif speaker:
            lines.append(line)


def dialogue_pairs():
    pairs = []
    for path in sorted((DATA / "raw").glob("pg*.txt")) + sorted((DATA / "raw_extra").glob("pg*.txt")):
        turns = list(dialogue_turns(path))
        for (who_q, q), (who_a, a) in zip(turns, turns[1:]):
            if (who_q != who_a and q.endswith("?") and 6 <= len(q.split()) <= 60
                    and 30 <= len(a.split()) <= 220):
                pairs.append({"question": q, "answer": a, "source": path.stem})
    return pairs


SELF_ANSWERED = re.compile(
    r"^((?:What|Why|How|Is|Are|Can|Should|Ought|Does|Do|Must|Who|Which|Shall|Whence|Wherein)"
    r"\b[^?.!]{15,160}\?)\s+(.+)$")


def self_answered_pairs():
    pairs = []
    for p in (DATA / "library.txt").read_text(encoding="utf-8").split("\n\n"):
        m = SELF_ANSWERED.match(p)
        if m:
            q, a = m.groups()
            if 30 <= len(a.split()) <= 200 and not a.startswith(("What", "Why", "How")) \
                    and "?" not in a[:80]:
                pairs.append({"question": q, "answer": a, "source": "books"})
    return pairs


ANALECTS = re.compile(r"[A-Z][\w'\-]*(?: [A-Z][\w'\-]*)? asked (what|how|about) (.{3,60}?)\.?(?: \d+)?"
                      r"\. The Master said, '(.{20,700}?)'(?= |$)")


def analects_pairs():
    path = DATA / "raw_extra" / "pg3330.txt"
    if not path.exists():
        return []
    text = " ".join(path.read_text(encoding="utf-8").split())
    pairs = []
    for kind, what, answer in ANALECTS.findall(text):
        what = re.sub(r" \d+$", "", what.strip())
        if kind == "what":
            what = re.sub(r"^constituted ", "", what)
            if re.match(r"(was|were) ", what):      # "what were the marks of..."
                question = f"What {what}?"
            else:                                  # "what filial piety was"
                question = f"What is {re.sub(r' (was|were)$', '', what)}?"
        elif kind == "about":
            question = f"What is {what}?"
        else:
            question = f"Tell me how {what}."
        if len(answer.split()) >= 8 and "'" not in answer and len(what.split()) <= 8:
            pairs.append({"question": question[0].upper() + question[1:], "answer": answer,
                          "source": "analects"})
    return pairs


def to_text(pair):
    return f"<|user|>{pair['question']}<|philosopher|> {pair['answer']}<|end|>"


if __name__ == "__main__":
    plato = dialogue_pairs() + self_answered_pairs() + analects_pairs()
    plato += definition_pairs((DATA / "library.txt").read_text(encoding="utf-8"))
    # Keep test_questions.py fair: none of its questions may be trained on.
    tests = {q.lower() for q in re.findall(r'^    "(.+)",$',
             (DATA.parent / "test_questions.py").read_text(), re.M)}
    plato = [p for p in plato if p["question"].strip().lower() not in tests]
    written = [json.loads(line) for path in sorted((DATA / "qa_parts").glob("*.jsonl"))
               for line in path.open() if line.strip()]
    print(f"{len(plato)} pairs from the books, {len(written)} hand-written")

    random.seed(0)
    random.shuffle(plato)
    random.shuffle(written)
    # Hold back some of each to check the model on questions it hasn't seen.
    n_p, n_w = len(plato) // 10, len(written) // 10
    splits = {"qa_valid.jsonl": plato[:n_p] + written[:n_w],
              "qa_train.jsonl": plato[n_p:] + written[n_w:]}
    for name, rows in splits.items():
        with open(DATA / name, "w") as f:
            for r in rows:
                f.write(json.dumps({"text": to_text(r), **r}) + "\n")
        print(f"data/{name}: {len(rows)} examples")

    for r in plato[:3]:
        print("\nQ:", r["question"], "\nA:", r["answer"][:300])
