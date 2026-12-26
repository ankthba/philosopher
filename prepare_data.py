"""Turn the downloaded Gutenberg books into one clean training file.

Each Gutenberg file has a licence header and footer around the actual book.
We keep only the book, tidy the whitespace, and join everything into
data/library.txt. We also hold back 5% of it in data/valid.txt, so we can
later check whether the model learned philosophy or just memorised it.

Books added later live in data/raw_extra. Their held-back paragraphs go
to data/valid_extra.txt instead, so data/valid.txt stays exactly the same
and old and new models can be compared fairly.
"""
import pathlib
import re

DATA = pathlib.Path(__file__).parent / "data"

def clean(text):
    text = text.replace("\r\n", "\n")
    start = re.search(r"\*\*\* ?START OF.*\n", text)
    end = re.search(r"\*\*\* ?END OF", text)
    if start and end:
        text = text[start.end():end.start()]
    # Keep paragraphs, but join the hard-wrapped lines inside each one.
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text)]
    # Drop empty paragraphs and leftover picture markers like "[image]".
    return "\n\n".join(p for p in paragraphs
                       if p and not re.fullmatch(r"\[(image|illustration)[^\]]*\]", p, re.I))

def split(folder):
    books = [clean(path.read_text(encoding="utf-8", errors="replace"))
             for path in sorted((DATA / folder).glob("pg*.txt"))]
    # Every 20th paragraph goes to the held-back set, so it samples every book.
    paragraphs = "\n\n".join(books).split("\n\n")
    train = [p for i, p in enumerate(paragraphs) if i % 20 != 0]
    valid = [p for i, p in enumerate(paragraphs) if i % 20 == 0]
    print(f"{folder}: {len(books)} books, {sum(map(len, paragraphs)):,} characters")
    return train, valid


train, valid = split("raw")
(DATA / "valid.txt").write_text("\n\n".join(valid), encoding="utf-8")
if (DATA / "raw_extra").exists():
    extra_train, extra_valid = split("raw_extra")
    train += extra_train
    (DATA / "valid_extra.txt").write_text("\n\n".join(extra_valid), encoding="utf-8")
(DATA / "library.txt").write_text("\n\n".join(train), encoding="utf-8")
