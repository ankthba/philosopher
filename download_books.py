"""Step 0: download the library, 120 public-domain books from Project Gutenberg.

The first 70 go in data/raw and the 50 added later in data/raw_extra
(prepare_data.py keeps their held-back text apart, so old and new models
can be compared fairly).

Run it with:  python download_books.py
"""
import pathlib
import time
import urllib.request

FIRST = [59, 205, 575, 785, 1177, 1232, 1497, 1572, 1579, 1580, 1584, 1591, 1598, 1600, 1616,
         1635, 1636, 1642, 1643, 1656, 1657, 1658, 1672, 1687, 1726, 1735, 1738, 1744, 1750,
         1974, 1998, 2680, 2808, 2944, 2945, 3207, 3296, 3600, 3794, 3800, 4280, 4363, 4705,
         4723, 4724, 5116, 5682, 5683, 5827, 6762, 7370, 8438, 9662, 10615, 10616, 10661, 10715,
         10732, 10741, 11224, 14328, 18269, 34901, 38145, 38427, 45109, 46333, 52263, 52319, 52881]
EXTRA = [130, 147, 216, 470, 621, 652, 690, 852, 871, 935, 1571, 1676, 1682, 2017, 2130, 2388,
         2434, 2529, 3330, 3420, 3742, 3743, 4320, 4583, 5500, 6312, 9105, 9371, 10378, 10714,
         10731, 10739, 14988, 15679, 19322, 20203, 25447, 26659, 26842, 27083, 29433, 37423,
         39827, 39955, 41386, 47001, 48433, 50922, 51356, 58559]

DATA = pathlib.Path(__file__).parent / "data"
for folder, ids in (("raw", FIRST), ("raw_extra", EXTRA)):
    (DATA / folder).mkdir(parents=True, exist_ok=True)
    for book in ids:
        path = DATA / folder / f"pg{book}.txt"
        if path.exists():
            continue
        url = f"https://www.gutenberg.org/cache/epub/{book}/pg{book}.txt"
        urllib.request.urlretrieve(url, path)
        print("downloaded", path.name)
        time.sleep(1)  # be gentle with Gutenberg's servers
