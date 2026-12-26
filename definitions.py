"""Find places where the books say plainly what something is.

"Happiness is an activity of soul in accordance with virtue..." is exactly
the kind of direct answer we want the model to give. So every sentence that
opens "<Word> is ..." (or "The <word> is ...") becomes a question, "What is
happiness?", with that sentence and the next one or two as the answer.

There is no hand-made list of topics or names: which words count as ideas,
and which capitalised words are names, is worked out by counting the
library itself. Every answer is the books' own words.

Used by build_qa.py.
"""
import collections
import random
import re

SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
# Only "X is", never "X are": plural ones are mostly sweeping claims about whole
# groups ("Women are...", "Men are..."), which old books get badly wrong.
OPENING = re.compile(r"^(The )?([A-Z][a-z]+(?:-[a-z]+)?) (is) ")
MID_CAPITAL = re.compile(r"(?<=[a-z,;] )[A-Z][a-z]+")
QUESTION_FORMS = ["What is {x}?", "what is {x}", "What is {x}, really?", "Can you tell me what {x} is?",
                  "Define {x}.", "What do you think {x} is?", "Tell me about {x}.", "explain {x}"]
PER_IDEA = 12  # so the commonest ideas don't crowd out the rest


def definition_pairs(library_text, seed=0):
    lower = collections.Counter(re.findall(r"\b[a-z][a-z\-]+\b", library_text))
    capital = collections.Counter(MID_CAPITAL.findall(library_text))
    after_of = collections.Counter(re.findall(r"\bof ([a-z][a-z\-]+)\b", library_text))
    after_the = collections.Counter(re.findall(r"\bthe ([a-z][a-z\-]+)\b", library_text))

    def is_name(word):
        """A name is a word the books mostly capitalise even mid-sentence."""
        return capital[word] > 3 * lower[word.lower()]

    rng = random.Random(seed)
    pairs, seen, per_idea = [], set(), collections.Counter()
    for paragraph in library_text.split("\n\n"):
        sentences = SENTENCE.split(" ".join(paragraph.split()))
        for i, s in enumerate(sentences):
            m = OPENING.match(s)
            if not m or not 8 <= len(s.split()) <= 70:
                continue
            the, word, verb = m.groups()
            w = word.lower()
            # An idea is a noun: the books often speak "of" it ("of justice", "of beauty"),
            # and sometimes of "the" it. Words like "whatever", "happy" or "this" fail one
            # test or the other.
            if (lower[w] < 50 or after_of[w] < 0.13 * lower[w] or after_the[w] < 0.01 * lower[w]
                    or is_name(word)):
                continue
            answer = s
            for nxt in sentences[i + 1:i + 3]:
                if len((answer + " " + nxt).split()) > 110 or "?" in nxt:
                    break
                answer += " " + nxt
            # Skip anything that is a scene with people in it, a fragment, or a footnote.
            if (len(answer.split()) < 20 or "?" in answer or not answer.endswith(".")
                    or any(is_name(w) for w in MID_CAPITAL.findall(answer))
                    or re.search(r"[\"“”\[\]_]", answer) or answer.count(";") > 4
                    or answer.count("--") > 1 or answer in seen):
                continue
            idea = f"the {word.lower()}" if the else word.lower()
            if per_idea[idea] >= PER_IDEA:
                continue
            per_idea[idea] += 1
            seen.add(answer)
            pairs.append({"question": rng.choice(QUESTION_FORMS).format(x=idea), "answer": answer,
                          "source": "definitions", "idea": idea})
    return pairs


if __name__ == "__main__":
    import pathlib
    text = (pathlib.Path(__file__).parent / "data" / "library.txt").read_text(encoding="utf-8")
    pairs = definition_pairs(text)
    ideas = collections.Counter(p["idea"] for p in pairs)
    print(f"{len(pairs)} definitions of {len(ideas)} ideas")
    print(", ".join(i for i, _ in ideas.most_common(80)))
    for p in random.Random(1).sample(pairs, 10):
        print("\nQ:", p["question"], "\nA:", p["answer"])
