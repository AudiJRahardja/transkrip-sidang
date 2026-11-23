# Transkrip Sidang

**Real-time transcription and summarization for Indonesian court hearings.**

Many hearing records in Indonesia are still typed by hand while people speak. This project listens to the
hearing, writes a live transcript with speaker roles (Hakim, Penuntut Umum, Penasihat Hukum, Saksi …),
cleans up legal wording ("pasal tiga ratus empat puluh" → "Pasal 340"), and produces a summary where every
point links back to the transcript. The result is a **draft** for the Panitera Pengganti to check, not a
replacement for the official Berita Acara Sidang.

> Kelompok kami membuat tools speech recognition untuk mentranskripsi percakapan sidang hukum secara real
> time, lengkap dengan label pembicara dan ringkasan (summarization) dari seluruh percakapan.

## Documents

- [Project plan](docs/PLAN.md): problem, users, features, data, metrics, phases, risks, legal notes
- [Architecture & pipeline](docs/ARCHITECTURE.md): diagrams, each stage explained, API, latency budget

## Pipeline at a glance

```
Mic ─► Voice detection ─► Streaming speech-to-text ─► Speaker + role ─► Legal clean-up ─► Live transcript
                                                                                               │
                                     Export (.docx BAS draft) ◄── Summary ◄── Clerk edits ◄────┘
```

## Status

| Phase | What | Status |
|---|---|---|
| 0 | Plan, architecture, repo skeleton | ✅ |
| 1 | Audio input & voice detection | ⏳ |
| 2 | Streaming speech-to-text | ⏳ |
| 3 | Speakers & roles | ⏳ |
| 4 | Legal text clean-up | ⏳ |
| 5 | Summarization | ⏳ |
| 6 | API, storage, live web page | ⏳ |
| 7 | Export & evaluation | ⏳ |
