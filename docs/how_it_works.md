# How it works

```
mic / file -> speech detection -> speech model -> decoder + language model -> speaker + role -> legal cleanup -> web page
                                                                                                                  |
                                                                       docx export <- summary <- clerk edits <----+
```

Everything runs on one computer. Nothing gets sent anywhere.

## Audio and speech detection (`sidang/audio/`)

Audio is turned into 16 kHz mono and handled in half-second chunks. `EnergyVAD` says "speech" when the sound
is clearly louder than the room noise. A turn ends after 0.8 s of silence. That's where we finalize the text
and decide who spoke.

## Speech model (`sidang/models/conformer.py`)

A Conformer with CTC output that we wrote ourselves:

- input: 80 log-mel features every 10 ms
- 2 conv layers that shrink time 4x, then 12 Conformer blocks (width 144, 4 heads)
- output: one guess every 40 ms over 30 symbols (a-z, space, apostrophe, hyphen, blank)
- 6.4M parameters

Why these choices:

- **Characters instead of words.** Indonesian is spelled almost exactly how it sounds, so letters work well.
  The model can also spell names it has never heard.
- **CTC.** It gives word timings for free, it's easy to stream, and we can add a language model trained on
  text only. We have way more legal text than legal audio.
- **Small.** It has to run live on a normal PC. We also tried a 26M version on Kaggle and it was worse with
  our amount of data (see results).

Training uses SpecAugment, speed changes (0.9/1.0/1.1) and noise mixing, because we don't have that much data.

## Decoder and language model (`sidang/asr/decoder.py`, `sidang/lm/`)

The speech model often gets the sounds right but splits or misspells words ("dimengerti" comes out as "dima
ngerti"). So we added:

- a word 3-gram language model with Kneser-Ney smoothing, trained on Indonesian Wikipedia, about 1,200 MK
  hearing transcripts and our training transcripts
- a beam search that combines the letter guesses with the language model
- a small bonus for legal words and for names typed in before the hearing (hotwords)

We used an n-gram model because it trains in minutes and is fast enough for live use. A neural one would
probably be better but too slow for us.

One thing that went wrong: the first version made results worse because it kept gluing two words into one
unknown word. Now unknown words get a fixed penalty, and a half-spelled word that can't turn into any known
word is penalized right away.

## Live mode (`sidang/asr/streaming.py`)

Every second we re-transcribe the current turn. Words that two runs in a row agree on are locked in. The
rest is shown in grey until it's confirmed. This idea is called LocalAgreement (Macháček et al., 2023). It
stops the text from jumping around.

## Speakers and roles (`sidang/speakers/`)

Each turn gets a voice fingerprint, and it's compared to the voices heard so far: similar enough means same
speaker, otherwise a new one. Roles are guessed from typical court phrases, for example "sidang dibuka ...
terbuka untuk umum" for the presiding judge or "saya bersumpah" for a witness. The clerk always has the final
say.

## Legal cleanup (`sidang/text/`)

The model writes what it hears, so we convert it for the record:

| spoken | written |
|---|---|
| pasal tiga ratus empat puluh ayat satu | Pasal 340 ayat (1) |
| lima ratus juta rupiah | Rp500.000.000 |
| penasehat hukum | Penasihat Hukum |

The raw text is kept too, in case the cleanup gets something wrong.

## Summary (`sidang/summary/`)

Rules pick out the agenda, who was there, articles and laws mentioned, decisions and the next hearing date.
A TextRank overview picks the most important real sentences. It only copies sentences from the transcript,
so it can't make things up, and every point links to its source line.

## App (`sidang/api/`, `sidang/web/`)

FastAPI server, websocket for live audio, SQLite database, and a plain web page. Export to docx (looks like a
Berita Acara Sidang draft), txt, srt and json.
