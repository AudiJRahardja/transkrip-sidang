"""Train our Conformer-CTC acoustic model from random weights.

    python train/asr.py --config config/models/asr_small.toml            # resumes automatically
    python train/asr.py --config config/models/asr_tiny.toml --max-steps 50
    python train/asr.py --config ... --eval-only --checkpoint checkpoints/asr/best.pt --manifests data/manifests/test_commonvoice.jsonl

Features:
* fixed seed, duration-bucketed batches, speed perturbation + noise mixing (CPU workers),
  SpecAugment (GPU), mixed precision (fp16 with loss scaling), AdamW, warmup + cosine LR, grad clipping
* checkpoints: `last.pt` every `save_every_minutes` and at the end of each epoch (resume point),
  `best.pt` whenever the dev WER (greedy decoding) improves
* log: runs/<name>/log.jsonl (one JSON line per log step / evaluation)

Free GPU sessions (Kaggle/Colab) end without warning: just run the same command again, it resumes from
`last.pt` at the batch where it stopped.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from sidang.asr.ctc_decode import greedy_text  # noqa: E402
from sidang.eval.metrics import cer as cer_fn  # noqa: E402
from sidang.eval.metrics import edit_ops, normalize_for_wer  # noqa: E402
from sidang.features.augment import WaveAugment  # noqa: E402
from sidang.features.dataset import ASRDataset, DurationBatchSampler, collate, load_manifests  # noqa: E402
from sidang.features.tokenizer import CharTokenizer  # noqa: E402
from sidang.models.conformer import ConformerConfig, build_model, noam_cosine_lr  # noqa: E402


# ---------------------------------------------------------------------------------------------- config
def load_config(path: str | Path) -> dict:
    with open(path, "rb") as fh:
        cfg = tomllib.load(fh)
    cfg.setdefault("model", {})
    cfg.setdefault("data", {})
    cfg.setdefault("train", {})
    return cfg


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------------------------- core steps
def ctc_loss(log_probs: torch.Tensor, olen: torch.Tensor, targets: torch.Tensor, tlen: torch.Tensor,
             blank: int = 0) -> torch.Tensor:
    """Mean CTC loss per utterance (fp32). Impossible alignments give 0 (zero_infinity)."""
    loss = F.ctc_loss(log_probs.float().transpose(0, 1), targets, olen, tlen, blank=blank,
                      reduction="sum", zero_infinity=True)
    return loss / log_probs.shape[0]


@torch.no_grad()
def evaluate(model, loader, tok: CharTokenizer, device: str, max_batches: int | None = None,
             examples: int = 3) -> dict:
    model.eval()
    errors = words = char_err = chars = 0
    total_loss, n_utt = 0.0, 0
    shown = []
    for b, (wave, wl, targets, tl, idx) in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        wave, wl = wave.to(device), wl.to(device)
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.float16, enabled=device.startswith("cuda")):
            lp, olen = model(wave, wl)
        total_loss += float(ctc_loss(lp, olen, targets.to(device), tl.to(device))) * len(idx)
        n_utt += len(idx)
        lp_np = lp.float().cpu().numpy()
        offs = np.concatenate([[0], np.cumsum(tl.numpy())])
        for i in range(len(idx)):
            ref = tok.decode(targets[offs[i]:offs[i + 1]].tolist())
            hyp = greedy_text(lp_np[i, : int(olen[i])], tok.vocab, tok.blank_id)
            ops = edit_ops(normalize_for_wer(ref), normalize_for_wer(hyp))
            errors += ops["errors"]
            words += ops["ref_len"]
            r = " ".join(normalize_for_wer(ref))
            char_err += cer_fn(ref, hyp) * max(1, len(r))
            chars += max(1, len(r))
            if len(shown) < examples:
                shown.append({"ref": ref, "hyp": hyp})
    model.train()
    return {"wer": errors / max(1, words), "cer": char_err / max(1, chars), "loss": total_loss / max(1, n_utt),
            "utterances": n_utt, "examples": shown}


def save_checkpoint(path: Path, model, optimizer, scaler, state: dict, cfg: dict, tok: CharTokenizer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "model_config": model.cfg.to_dict(), "tokenizer": tok.to_dict(), "train_config": cfg,
                **state}, tmp)
    tmp.replace(path)


def make_loader(manifests: list[str], tok: CharTokenizer, data_cfg: dict, train: bool, seed: int,
                limit: int | None = None):
    entries, roots = load_manifests([resolve(m) for m in manifests], data_cfg.get("max_duration", 20.0),
                                    limit=limit, seed=seed)
    augment = None
    if train and data_cfg.get("augment", True):
        noise_dir = data_cfg.get("noise_dir")
        augment = WaveAugment(speeds=data_cfg.get("speeds", [0.9, 1.0, 1.1]),
                              noise_dir=resolve(noise_dir) if noise_dir else None,
                              noise_prob=data_cfg.get("noise_prob", 0.3), seed=seed)
    ds = ASRDataset(entries, roots, tok, augment)
    sampler = DurationBatchSampler(ds.durations(), data_cfg.get("max_batch_seconds", 240.0), shuffle=train,
                                   seed=seed)
    workers = data_cfg.get("num_workers", 4)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate, num_workers=workers,
                        persistent_workers=workers > 0, pin_memory=torch.cuda.is_available(),
                        worker_init_fn=_worker_init if train else None)
    return ds, sampler, loader


def _worker_init(worker_id: int) -> None:
    torch.set_num_threads(1)          # many workers x many threads each would oversubscribe the CPU
    info = torch.utils.data.get_worker_info()
    ds = info.dataset
    if ds.augment is not None:
        ds.augment.rng.seed(torch.initial_seed() % 2**31 + worker_id)


# ---------------------------------------------------------------------------------------------- training
def train(cfg: dict, args) -> dict:
    tcfg, dcfg = cfg["train"], cfg["data"]
    seed = tcfg.get("seed", 1234)
    seed_everything(seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    name = tcfg.get("name", "asr")
    run_dir = resolve(tcfg.get("run_dir", f"runs/{name}"))
    ckpt_dir = resolve(tcfg.get("checkpoint_dir", f"checkpoints/asr/{name}"))
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "log.jsonl"

    tok = CharTokenizer()
    model_cfg = ConformerConfig(**{**cfg["model"], "vocab_size": len(tok)})
    model = build_model(model_cfg).to(device)

    train_ds, sampler, train_loader = make_loader(dcfg["train"], tok, dcfg, True, seed)
    _, _, dev_loader = make_loader(dcfg["dev"], tok, {**dcfg, "num_workers": min(2, dcfg.get("num_workers", 4))},
                                   False, seed, limit=dcfg.get("dev_limit"))

    epochs = tcfg.get("epochs", 50)
    steps_per_epoch = math.ceil(len(sampler) / tcfg.get("accum_steps", 1))
    total_steps = args.max_steps or tcfg.get("total_steps") or epochs * steps_per_epoch
    peak_lr, warmup = tcfg.get("peak_lr", 1.5e-3), tcfg.get("warmup_steps", 5000)
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.98), eps=1e-9,
                                  weight_decay=tcfg.get("weight_decay", 1e-3))
    use_amp = tcfg.get("amp", True) and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    state = {"step": 0, "epoch": 0, "batch_in_epoch": 0, "best_wer": float("inf"), "train_seconds": 0.0}
    last_path = ckpt_dir / "last.pt"
    if not args.no_resume and last_path.exists():
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scaler") and use_amp:
            scaler.load_state_dict(ckpt["scaler"])
        state.update({k: ckpt[k] for k in state if k in ckpt})
        print(f"resumed from {last_path}: step {state['step']}, epoch {state['epoch']}, "
              f"batch {state['batch_in_epoch']}, best WER {state['best_wer']:.4f}", flush=True)
    elif tcfg.get("init_from"):
        # continue from our own earlier model (weights only; new optimizer and LR schedule)
        init_path = resolve(tcfg["init_from"])
        init = torch.load(init_path, map_location=device, weights_only=False)
        model.load_state_dict(init["model"])
        print(f"initialized weights from {init_path}", flush=True)

    hours = sum(train_ds.durations()) / 3600
    print(f"model: {model.num_params() / 1e6:.2f} M parameters | train: {len(train_ds)} utterances, {hours:.1f} h, "
          f"{len(sampler)} batches/epoch | total steps {total_steps} | device {device} | amp {use_amp}", flush=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": "start", "params": model.num_params(), "train_hours": hours,
                             "batches_per_epoch": len(sampler), "total_steps": total_steps, **state}) + "\n")

    accum = tcfg.get("accum_steps", 1)
    log_every = tcfg.get("log_every", 50)
    eval_every = tcfg.get("eval_every_steps")            # None = once per epoch
    save_every = tcfg.get("save_every_minutes", 15) * 60
    grad_clip = tcfg.get("grad_clip", 5.0)
    blank = tok.blank_id
    last_save = time.monotonic()
    model.train()

    def log(record: dict) -> None:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def run_eval() -> None:
        res = evaluate(model, dev_loader, tok, device, max_batches=args.eval_batches)
        improved = res["wer"] < state["best_wer"]
        if improved:
            state["best_wer"] = res["wer"]
        print(f"  [eval] step {state['step']} epoch {state['epoch']}: dev WER {res['wer']:.4f} CER {res['cer']:.4f} "
              f"loss {res['loss']:.3f}{'  (best)' if improved else ''}", flush=True)
        for ex in res["examples"]:
            print(f"     ref: {ex['ref']}\n     hyp: {ex['hyp']}", flush=True)
        log({"event": "eval", "step": state["step"], "epoch": state["epoch"], **res, "best": improved})
        save_checkpoint(last_path, model, optimizer, scaler, state, cfg, tok)
        if improved:
            save_checkpoint(ckpt_dir / "best.pt", model, optimizer, None, state, cfg, tok)

    done = False
    t_log, loss_sum, loss_n, audio_s = time.monotonic(), 0.0, 0, 0.0
    while not done and state["epoch"] < epochs:
        sampler.set_epoch(state["epoch"])
        skip = state["batch_in_epoch"]
        it = iter(train_loader) if skip == 0 else iter(_skip_batches(train_loader, sampler, skip))
        for wave, wl, targets, tl, idx in it:
            t0 = time.monotonic()
            wave, wl, targets, tl = (x.to(device, non_blocking=True) for x in (wave, wl, targets, tl))
            with torch.autocast(device_type=device.split(":")[0], dtype=torch.float16, enabled=use_amp):
                lp, olen = model(wave, wl)
            loss = ctc_loss(lp, olen, targets, tl, blank)
            scaler.scale(loss / accum).backward()
            state["batch_in_epoch"] += 1
            audio_s += float(wl.sum()) / 16000
            if state["batch_in_epoch"] % accum == 0:
                lr = noam_cosine_lr(state["step"], peak_lr, warmup, total_steps)
                for g in optimizer.param_groups:
                    g["lr"] = lr
                scaler.unscale_(optimizer)
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                state["step"] += 1
                if math.isfinite(float(loss)):
                    loss_sum += float(loss)
                    loss_n += 1
                state["train_seconds"] += time.monotonic() - t0
                if state["step"] % log_every == 0:
                    el = time.monotonic() - t_log
                    rec = {"event": "train", "step": state["step"], "epoch": state["epoch"],
                           "loss": loss_sum / max(1, loss_n), "lr": lr, "grad_norm": float(gnorm),
                           "audio_s_per_s": audio_s / max(1e-9, el)}
                    print(f"step {rec['step']:6d} ep {rec['epoch']:3d} loss {rec['loss']:8.3f} lr {lr:.2e} "
                          f"gnorm {rec['grad_norm']:6.2f} {rec['audio_s_per_s']:6.0f} s audio/s", flush=True)
                    log(rec)
                    t_log, loss_sum, loss_n, audio_s = time.monotonic(), 0.0, 0, 0.0
                if eval_every and state["step"] % eval_every == 0:
                    run_eval()
                    last_save = time.monotonic()
                elif time.monotonic() - last_save > save_every:
                    save_checkpoint(last_path, model, optimizer, scaler, state, cfg, tok)
                    last_save = time.monotonic()
                if state["step"] >= total_steps:
                    done = True
                    break
        if not done:
            state["epoch"] += 1
            state["batch_in_epoch"] = 0
            if not eval_every:
                run_eval()
                last_save = time.monotonic()
    if done:
        run_eval()
    log({"event": "end", **state})
    return state


def _skip_batches(loader, sampler, n: int):
    """Resume mid-epoch: iterate a loader over the remaining batches only."""
    remaining = sampler.batches[n:]
    sub = DataLoader(loader.dataset, batch_sampler=remaining, collate_fn=collate,
                     num_workers=loader.num_workers, pin_memory=loader.pin_memory,
                     worker_init_fn=loader.worker_init_fn)
    return sub


# ---------------------------------------------------------------------------------------------- eval only
def eval_only(cfg: dict, args) -> None:
    from sidang.asr.ctc_engine import load_checkpoint

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, tok, meta = load_checkpoint(args.checkpoint, device)
    for manifest in args.manifests:
        _, _, loader = make_loader([manifest], tok, {**cfg["data"], "num_workers": 2}, False, 0)
        res = evaluate(model, loader, tok, device, examples=5)
        print(json.dumps({"manifest": str(manifest), "checkpoint": str(args.checkpoint), "step": meta.get("step"),
                          **res}, ensure_ascii=False, indent=1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--device")
    ap.add_argument("--max-steps", type=int, help="stop after this many optimizer steps (smoke tests)")
    ap.add_argument("--eval-batches", type=int, help="evaluate on at most this many dev batches")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--checkpoint", help="with --eval-only")
    ap.add_argument("--manifests", nargs="+", help="with --eval-only")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.eval_only:
        eval_only(cfg, args)
    else:
        train(cfg, args)


if __name__ == "__main__":
    main()
