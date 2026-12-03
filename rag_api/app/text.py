"""Task 3: BM25 ke liye text normalization.

Milvus BM25 khud tokenize karta hai (analyzer), lekin Milvus Lite mein sirf `standard`
tokenizer hai: "english" analyzer aur stemmer filter nahi chalte (stemmer chupchaap ignore hota
hai, test kiya: "leaves" query "leave" wale chunk se match nahi hui).

Isliye BM25 field mein ye normalized text jaata hai (query bhi same function se):
    "Employees receive 24 days of annual leave"  ->  "employe receiv 24 day annual leav"
Display/LLM ke liye original `text` field alag rehta hai.

Milvus server (standalone/distributed) par iski jagah `analyzer_params={"type": "english"}`
use kar sakte ho; tab ye function sirf lowercase kare to bhi chalega.
"""
import re
from functools import lru_cache

import snowballstemmer

_TOKEN = re.compile(r"[a-z0-9]+")

# Chhoti English stopword list: BM25 ka IDF inhe waise bhi kam weight deta hai, lekin
# hata dene se index chhota aur query ka signal saaf hota hai.
STOPWORDS = frozenset("""
a an and are as at be but by can do does for from has have how i if in into is it its
me my of on or our so than that the their them then there these they this to was we
were what when where which who why will with you your
""".split())


@lru_cache(maxsize=1)
def _stemmer():
    return snowballstemmer.stemmer("english")


def bm25_text(text: str, stem: bool = True) -> str:
    tokens = [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]
    if stem:
        tokens = _stemmer().stemWords(tokens)
    return " ".join(tokens)
