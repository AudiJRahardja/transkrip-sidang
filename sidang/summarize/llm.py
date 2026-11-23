"""Narrative summary from a language model behind any server with a /v1/chat/completions API
(Ollama, vLLM, LM Studio, llama.cpp server ...). Runs locally by default.

Safety rules:
* the transcript is sent with line numbers and the model must cite them;
* points that cite no line, or a line that does not exist, are thrown away;
* long hearings are summarized in parts (map) and then combined (reduce).
"""

from __future__ import annotations

import json
import re

import httpx

from ..models import Utterance
from .base import Point, speaker_name

SYSTEM = (
    "Anda adalah asisten panitera pengadilan di Indonesia. Tugas Anda meringkas transkrip sidang secara "
    "netral dan akurat. Jangan menambahkan fakta yang tidak ada di transkrip. Setiap poin WAJIB menyebut "
    "nomor baris sumbernya. Jawab hanya dalam JSON."
)

USER_TEMPLATE = """Transkrip sidang (format: [nomor baris] (pihak) ucapan):

{transcript}

Buat ringkasan dalam JSON dengan bentuk:
{{"ringkasan": [{{"poin": "kalimat ringkas", "sumber": [nomor baris, ...]}}, ...]}}
Maksimal {max_points} poin, urut sesuai jalannya sidang, gunakan bahasa Indonesia baku."""

REDUCE_TEMPLATE = """Berikut poin-poin ringkasan dari beberapa bagian sidang yang sama:

{points}

Gabungkan menjadi satu ringkasan utuh dalam JSON:
{{"ringkasan": [{{"poin": "...", "sumber": [nomor baris, ...]}}, ...]}}
Maksimal {max_points} poin. Pertahankan nomor baris sumber."""


class LLMError(RuntimeError):
    pass


class LLMSummarizer:
    def __init__(self, base_url: str, model: str, api_key: str = "", timeout: float = 120,
                 max_points: int = 8, chunk_chars: int = 12000, client: httpx.Client | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.max_points = max_points
        self.chunk_chars = chunk_chars
        self.client = client or httpx.Client(timeout=timeout)

    # ----------------------------------------------------------------- api
    def _chat(self, user: str) -> dict:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        body = {
            "model": self.model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        }
        try:
            r = self.client.post(f"{self.base_url}/chat/completions", json=body, headers=headers)
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if not match:
            raise LLMError("LLM did not return JSON")
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise LLMError("LLM returned invalid JSON") from exc

    # ----------------------------------------------------------------- logic
    @staticmethod
    def _lines(utterances: list[Utterance]) -> list[str]:
        return [f"[{u.id}] ({speaker_name(u)}) {u.text}" for u in utterances]

    def _chunks(self, lines: list[str]) -> list[str]:
        chunks, cur, size = [], [], 0
        for line in lines:
            if size + len(line) > self.chunk_chars and cur:
                chunks.append("\n".join(cur))
                cur, size = [], 0
            cur.append(line)
            size += len(line) + 1
        if cur:
            chunks.append("\n".join(cur))
        return chunks

    def _validate(self, data: dict, valid_ids: set[int], starts: dict[int, float]) -> list[Point]:
        points = []
        for item in data.get("ringkasan", []):
            text = str(item.get("poin", "")).strip()
            ids = []
            for x in item.get("sumber", []):
                try:
                    ids.append(int(x))
                except (TypeError, ValueError):
                    continue
            ids = [i for i in ids if i in valid_ids]
            if text and ids:  # uncited or wrongly cited points are dropped
                points.append(Point(text, sorted(set(ids)), starts[min(ids)]))
        return points

    def summarize(self, utterances: list[Utterance]) -> list[Point]:
        valid = {u.id for u in utterances}
        starts = {u.id: u.start for u in utterances}
        chunks = self._chunks(self._lines(utterances))
        partial: list[Point] = []
        for chunk in chunks:
            data = self._chat(USER_TEMPLATE.format(transcript=chunk, max_points=self.max_points))
            partial += self._validate(data, valid, starts)
        if len(chunks) == 1:
            return partial
        listing = "\n".join(f"- {p.text} (sumber: {p.sources})" for p in partial)
        data = self._chat(REDUCE_TEMPLATE.format(points=listing, max_points=self.max_points))
        return self._validate(data, valid, starts) or partial
