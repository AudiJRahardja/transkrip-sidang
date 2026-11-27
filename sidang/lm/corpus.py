from __future__ import annotations

import bz2
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable, Iterator

from ..data.textnorm import normalize_training_text

SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")
_REF = re.compile(r"<ref[^>/]*?/>|<ref[^>]*?>.*?</ref>", re.S | re.I)
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_TAG = re.compile(r"<[^>]{1,200}>")
_TABLE = re.compile(r"^\s*[{|!].*$", re.M)
_FILE = re.compile(r"\[\[(?:Berkas|File|Gambar|Image|Kategori|Category)[^\[\]]*(?:\[\[[^\]]*\]\][^\[\]]*)*\]\]", re.I)
_LINK = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]")
_EXT = re.compile(r"\[https?://\S+\s*([^\]]*)\]")
_HEADING = re.compile(r"^=+.*?=+\s*$", re.M)
_LIST = re.compile(r"^[*#:;]+.*$", re.M)
_QUOTES = re.compile(r"'{2,}")


def _strip_templates(text: str) -> str:
    out, depth, i = [], 0, 0
    while i < len(text):
        if text.startswith("{{", i):
            depth += 1
            i += 2
        elif text.startswith("}}", i) and depth:
            depth -= 1
            i += 2
        else:
            if not depth:
                out.append(text[i])
            i += 1
    return "".join(out)


def clean_wikitext(text: str) -> str:
    text = _COMMENT.sub(" ", text)
    text = _REF.sub(" ", text)
    text = _strip_templates(text)
    text = _FILE.sub(" ", text)
    text = _LINK.sub(r"\1", text)
    text = _EXT.sub(r"\1", text)
    text = _TAG.sub(" ", text)
    text = _HEADING.sub(" ", text)
    text = _TABLE.sub(" ", text)
    text = _LIST.sub(" ", text)
    text = _QUOTES.sub("", text)
    return text


def split_sentences(text: str) -> list[str]:
    out = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if para:
            out.extend(SENT_END.split(para))
    return out


def normalized_sentences(raw: Iterable[str], min_words: int = 3, max_words: int = 80) -> Iterator[str]:
    for s in raw:
        n = normalize_training_text(s)
        if n and min_words <= len(n.split()) <= max_words:
            yield n


def wiki_pages(path: str | Path) -> Iterator[str]:
    with bz2.open(path, "rb") as fh:
        ns, text, root = None, None, None
        for event, el in ET.iterparse(fh, events=("start", "end")):
            if root is None:
                root = el
            if event == "start":
                continue
            tag = el.tag.rsplit("}", 1)[-1]
            if tag == "ns":
                ns = el.text
            elif tag == "text":
                text = el.text or ""
            elif tag == "page":
                if ns == "0" and text and not text.lower().startswith("#redirect") \
                        and not text.lower().startswith("#alih"):
                    yield text
                ns, text = None, None
                root.clear()


def wiki_sentences(path: str | Path) -> Iterator[str]:
    for page in wiki_pages(path):
        yield from normalized_sentences(split_sentences(clean_wikitext(page)))


def pdf_text(path: str | Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return "\n".join((p.extract_text() or "") for p in reader.pages)


def risalah_sentences(text: str) -> Iterator[str]:
    from ..eval.risalah import parse_risalah

    for turn in parse_risalah(text):
        yield from normalized_sentences(split_sentences(turn.text), min_words=2)


CASE = re.compile(r"((?:\d{1,4}(?:\s*(?:,|dan|&)\s*)*\s*)+)/\s*([A-Z][A-Z.]*)\s*-\s*([IVXL]+)\s*/\s*(\d{4})")


def header_cases(text: str) -> set[str]:
    head = text[:3000]
    cut = head.find("POKOK")
    head = head[:cut] if cut > 0 else head[:800]
    out = set()
    for nums, kind, roman, year in CASE.findall(head):
        for n in re.findall(r"\d+", nums):
            out.add(f"{int(n)}/{kind}-{roman}/{year}")
    return out


def ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


class LeakFilter:
    def __init__(self, held_out: Iterable[str], n: int = 6):
        self.n = n
        self.exact: set[str] = set()
        self.grams: set[tuple[str, ...]] = set()
        for t in held_out:
            w = t.split()
            self.exact.add(" ".join(w))
            self.grams |= ngrams(w, n)

    def ok(self, sentence: str) -> bool:
        if sentence in self.exact:
            return False
        w = sentence.split()
        return not any(tuple(w[i:i + self.n]) in self.grams for i in range(len(w) - self.n + 1))
