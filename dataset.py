"""
dataset.py - Data pipeline for the SHL Spoken Grammar Scoring assignment.

Handles the real properties of the shipped dataset, which differ from the
assignment letter in three ways we verified up front:

  * 25 of the 100 ".wav" files are actually MP4/AAC containers (ftyp isom)
    that libsndfile cannot open -> every read goes through PyAV instead.
  * Only 12 of 100 files are 16 kHz (8 kHz .. 48 kHz observed) and 9 are
    stereo -> every read is downmixed to mono and resampled to 16 kHz.
  * Labels are half-point values (1.0, 1.5, ... 5.0), not integers 1-5,
    and test.csv carries no label column at all.

Public API used by train.py / test.py:
    decode_audio, ensure_transcripts, stratified_split,
    GrammarDataset, Collator, seed_worker, make_dataloader, set_seed
"""

from __future__ import annotations

import argparse
import os
import random
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Subset

TARGET_SR = 16000
AUDIO_ENCODER = "facebook/wav2vec2-base"
TEXT_ENCODER = "bert-base-uncased"
ASR_MODEL = "openai/whisper-tiny.en"


# --------------------------------------------------------------------------
# 1. Universal audio loader (PyAV): any container -> 16 kHz mono float32
# --------------------------------------------------------------------------
def decode_audio(path: str, max_sec: float | None = None,
                 target_sr: int = TARGET_SR) -> np.ndarray:
    """Decode `path` to a 1-D float32 mono waveform at `target_sr`.

    Works for RIFF/PCM and MP4/AAC alike. Stops decoding as soon as
    int(max_sec * target_sr) samples exist, so a 60 s clip costs no more
    than --max_audio_sec seconds of decode work.
    """
    import av  # imported lazily so workers pay the cost once

    max_samples = int(max_sec * target_sr) if max_sec else None
    chunks: list[np.ndarray] = []
    total = 0

    with av.open(path) as container:
        stream = next(s for s in container.streams if s.type == "audio")
        stream.thread_type = "AUTO"
        # format="flt" -> packed float32; layout="mono" -> stereo downmix
        resampler = av.audio.resampler.AudioResampler(
            format="flt", layout="mono", rate=target_sr)

        hit_limit = False
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                arr = out.to_ndarray().reshape(-1)
                chunks.append(arr)
                total += arr.size
            if max_samples is not None and total >= max_samples:
                hit_limit = True
                break
        if not hit_limit:                       # flush only on a full decode
            for out in resampler.resample(None):
                arr = out.to_ndarray().reshape(-1)
                chunks.append(arr)
                total += arr.size

    if not chunks:
        return np.zeros(1, dtype=np.float32)

    wav = np.concatenate(chunks).astype(np.float32, copy=False)
    if max_samples is not None and wav.size > max_samples:
        wav = wav[:max_samples]                 # truncate to the first N seconds
    return wav


def split_of(audio_dir: str) -> str:
    """'...\\audios\\train' -> 'train'. Used to disambiguate transcript keys."""
    return os.path.basename(os.path.normpath(audio_dir))


def tkey(split: str, filename: str) -> str:
    """Transcript key.

    NOT the bare filename: 'audio_160' appears in BOTH train.csv and
    test.csv and refers to two DIFFERENT recordings (train = 45.06 s
    RIFF/PCM, test = 60.06 s MP4/AAC). Keying on filename alone silently
    hands one clip the other clip's transcript.
    """
    return f"{split}/{filename}"


def resolve_audio_path(audio_dir: str, filename: str) -> str:
    """CSV ids have no extension ('audio_362'); files on disk do."""
    name = filename if filename.lower().endswith(".wav") else f"{filename}.wav"
    return os.path.join(audio_dir, name)


# --------------------------------------------------------------------------
# 2. Transcript resolution + on-disk cache
# --------------------------------------------------------------------------
def has_transcript_column(df: pd.DataFrame) -> str | None:
    for c in df.columns:
        if c.lower() in ("transcript", "text"):
            return c
    return None


def _whisper_transcribe(wav: np.ndarray, processor, model,
                        sr: int = TARGET_SR, chunk_sec: float = 30.0) -> str:
    """Whisper consumes 30 s windows; walk the clip in 30 s chunks."""
    span = int(chunk_sec * sr)
    parts = []
    for start in range(0, len(wav), span):
        seg = wav[start:start + span]
        if seg.size < int(0.1 * sr):            # ignore <100 ms tail
            continue
        inputs = processor(seg, sampling_rate=sr, return_tensors="pt")
        with torch.no_grad():
            ids = model.generate(inputs.input_features, max_new_tokens=160)
        txt = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        if txt:
            parts.append(txt)
    return " ".join(parts).strip()


def ensure_transcripts(csv_paths, audio_dirs,
                       cache_path: str = "data/transcripts_cache.csv",
                       model_name: str = ASR_MODEL,
                       asr_max_sec: float = 60.0,
                       verbose: bool = True) -> dict[str, str]:
    """Return {filename: transcript} for every row in `csv_paths`.

    If a CSV already carries a transcript/text column those values win.
    Anything still missing is transcribed once with `model_name` on CPU and
    appended to `cache_path`, so later runs are instant.

    `asr_max_sec` is deliberately independent of --max_audio_sec: we
    transcribe the full clip (up to 60 s) regardless of how much audio the
    model is later trained on.
    """
    if isinstance(csv_paths, (str, os.PathLike)):
        csv_paths = [csv_paths]
    if isinstance(audio_dirs, (str, os.PathLike)):
        audio_dirs = [audio_dirs] * len(csv_paths)
    assert len(csv_paths) == len(audio_dirs)

    transcripts: dict[str, str] = {}
    wanted: dict[str, tuple[str, str, str]] = {}   # key -> (split, filename, path)

    for csv_path, audio_dir in zip(csv_paths, audio_dirs):
        df = pd.read_csv(csv_path)
        col = has_transcript_column(df)
        split = split_of(audio_dir)
        for _, row in df.iterrows():
            fn = str(row["filename"])
            k = tkey(split, fn)
            if col is not None and isinstance(row[col], str) and row[col].strip():
                transcripts[k] = row[col].strip()
            else:
                wanted[k] = (split, fn, resolve_audio_path(audio_dir, fn))

    # filenames that occur in more than one split cannot be resolved from a
    # legacy cache that lacks a `split` column -> re-transcribe those.
    name_counts: dict[str, int] = {}
    for sp, fn, _ in wanted.values():
        name_counts[fn] = name_counts.get(fn, 0) + 1
    ambiguous = {fn for fn, n in name_counts.items() if n > 1}
    if ambiguous and verbose:
        print(f"[transcripts] filenames present in >1 split (kept separate): "
              f"{sorted(ambiguous)}")

    # load cache
    if os.path.exists(cache_path):
        cache = pd.read_csv(cache_path, keep_default_na=False)
        legacy = "split" not in cache.columns
        hits = 0
        for _, r in cache.iterrows():
            fn, tx = str(r["filename"]), str(r["transcript"])
            if legacy:
                if fn in ambiguous:
                    continue            # unsafe to reuse; regenerate per split
                cands = [k for k, (_, f2, _) in wanted.items() if f2 == fn]
            else:
                cands = [tkey(str(r["split"]), fn)]
            for k in cands:
                if k in wanted:
                    transcripts[k] = tx
                    hits += 1
        if verbose:
            print(f"[transcripts] cache hit: {hits}/{len(wanted)} from {cache_path}"
                  f"{' (legacy cache without split column)' if legacy else ''}")

    missing = [k for k in wanted if k not in transcripts]
    if not missing:
        if verbose:
            print(f"[transcripts] all {len(transcripts)} transcripts resolved; no ASR needed")
        return transcripts

    if verbose:
        print(f"[transcripts] {len(missing)} missing -> running {model_name} on CPU "
              f"(up to {asr_max_sec:.0f}s per clip). One-time cost.")

    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    processor = WhisperProcessor.from_pretrained(model_name)
    model = WhisperForConditionalGeneration.from_pretrained(model_name).eval()

    for i, k in enumerate(missing, 1):
        _, _, path = wanted[k]
        wav = decode_audio(path, max_sec=asr_max_sec)
        transcripts[k] = _whisper_transcribe(wav, processor, model)
        if verbose and (i % 10 == 0 or i == len(missing)):
            print(f"[transcripts]   {i}/{len(missing)} done")

    # rewrite the cache with an explicit split column
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    rows = []
    for k, (sp, fn, _) in wanted.items():
        if k in transcripts:
            rows.append({"split": sp, "filename": fn, "transcript": transcripts[k]})
    pd.DataFrame(rows, columns=["split", "filename", "transcript"]).to_csv(
        cache_path, index=False)
    if verbose:
        print(f"[transcripts] cached {len(rows)} rows -> {cache_path}")

    return transcripts


# --------------------------------------------------------------------------
# 3. Deterministic stratified split
# --------------------------------------------------------------------------
def label_bin(label: float) -> int:
    """Half-point labels -> 5 integer bins. floor() keeps 1.0 and 1.5 together
    in bin 1 (round() would send 1.5 to bin 2 and strand 1.0 alone)."""
    return int(np.clip(np.floor(label), 1, 5))


def stratified_split(df: pd.DataFrame, seed: int = 42, val_frac: float = 0.2,
                     label_col: str = "label"):
    """Deterministic 80/20 split stratified over the 5 label bins.

    Every bin with >=2 members contributes at least one row to val and at
    least one to train, so bins as small as 1.0 (n=1) and 4.5 (n=2) survive.
    """
    bins = np.array([label_bin(v) for v in df[label_col].values])
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []

    for b in range(1, 6):
        idx = np.where(bins == b)[0]
        if idx.size == 0:
            continue
        idx = idx.copy()
        rng.shuffle(idx)
        if idx.size == 1:
            n_val = 0                            # keep a singleton in train
        else:
            n_val = max(1, int(round(val_frac * idx.size)))
            n_val = min(n_val, idx.size - 1)
        val_idx.extend(idx[:n_val].tolist())
        train_idx.extend(idx[n_val:].tolist())

    return sorted(train_idx), sorted(val_idx)


# --------------------------------------------------------------------------
# 4. Dataset with train-only augmentation
# --------------------------------------------------------------------------
class GrammarDataset(Dataset):
    """Reads one wav from disk per __getitem__ call (nothing is preloaded).

    Order inside __getitem__ is exactly the order the PDF requires:
        read -> truncate to max_audio_sec -> augment (train only) -> preprocess
    Preprocessing (feature extractor / tokenizer) happens in `Collator`,
    because normalisation and padding are batch-level operations.
    """

    def __init__(self, df: pd.DataFrame, audio_dir: str,
                 transcripts: dict[str, str], is_train: bool = False,
                 max_audio_sec: float = 20.0,
                 gain_db_range=(-6.0, 6.0), snr_db_range=(15.0, 30.0),
                 label_col: str = "label"):
        self.df = df.reset_index(drop=True)
        self.audio_dir = audio_dir
        self.split = split_of(audio_dir)
        self.transcripts = transcripts
        self.is_train = is_train
        self.max_audio_sec = max_audio_sec
        self.gain_db_range = gain_db_range
        self.snr_db_range = snr_db_range
        self.has_labels = label_col in self.df.columns
        self.label_col = label_col

    def __len__(self) -> int:
        return len(self.df)

    def _augment(self, wav: np.ndarray):
        """Random gain in [-6,+6] dB, then Gaussian noise at SNR in [15,30] dB.

        Draws come from `random` / `np.random`, both re-seeded per worker by
        seed_worker(), so workers never replay each other's draws.
        """
        gain_db = random.uniform(*self.gain_db_range)
        wav = wav * (10.0 ** (gain_db / 20.0))

        snr_db = random.uniform(*self.snr_db_range)
        rms = float(np.sqrt(np.mean(wav ** 2)))
        if rms > 1e-8:                           # guard digital silence
            noise_std = rms / (10.0 ** (snr_db / 20.0))
            wav = wav + np.random.randn(wav.size).astype(np.float32) * noise_std
        else:
            snr_db = float("nan")
        return wav.astype(np.float32, copy=False), gain_db, snr_db

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        fn = str(row["filename"])

        wav = decode_audio(resolve_audio_path(self.audio_dir, fn),
                           max_sec=self.max_audio_sec)

        gain_db = snr_db = float("nan")
        if self.is_train:
            wav, gain_db, snr_db = self._augment(wav)

        info = torch.utils.data.get_worker_info()
        return {
            "wav": wav,
            # split-qualified first; bare filename only as a fallback
            "text": self.transcripts.get(tkey(self.split, fn),
                                         self.transcripts.get(fn, "")),
            "sample_id": fn,
            "label": float(row[self.label_col]) if self.has_labels else None,
            "gain_db": gain_db,
            "snr_db": snr_db,
            "worker_id": -1 if info is None else info.id,
        }


# --------------------------------------------------------------------------
# 5. Preprocessing + padding
# --------------------------------------------------------------------------
class Collator:
    """Top-level (picklable) collate_fn - required for Windows `spawn`."""

    def __init__(self, feature_extractor, tokenizer, max_text_len: int = 256):
        self.fe = feature_extractor
        self.tok = tokenizer
        self.max_text_len = max_text_len

    def __call__(self, batch):
        feats = self.fe([b["wav"] for b in batch], sampling_rate=TARGET_SR,
                        return_tensors="pt", padding=True,
                        return_attention_mask=True)
        enc = self.tok([b["text"] for b in batch], padding=True,
                       truncation=True, max_length=self.max_text_len,
                       return_tensors="pt")

        labels = None
        if all(b["label"] is not None for b in batch):
            labels = torch.tensor([b["label"] for b in batch], dtype=torch.float32)

        return {
            "input_values": feats["input_values"],
            "audio_attention_mask": feats["attention_mask"],
            "input_ids": enc["input_ids"],
            "text_attention_mask": enc["attention_mask"],
            "labels": labels,
            "sample_ids": [b["sample_id"] for b in batch],
            # diagnostics (ignored by the model, used by the checks below)
            "aug_gain_db": [b["gain_db"] for b in batch],
            "aug_snr_db": [b["snr_db"] for b in batch],
            "worker_ids": [b["worker_id"] for b in batch],
        }


def build_processors(audio_encoder: str = AUDIO_ENCODER,
                     text_encoder: str = TEXT_ENCODER):
    from transformers import BertTokenizerFast, Wav2Vec2FeatureExtractor
    fe = Wav2Vec2FeatureExtractor.from_pretrained(
        audio_encoder, return_attention_mask=True)
    tok = BertTokenizerFast.from_pretrained(text_encoder)
    return fe, tok


# --------------------------------------------------------------------------
# 6. Reproducible multi-worker seeding
# --------------------------------------------------------------------------
def seed_worker(worker_id: int) -> None:
    """Top-level and picklable. torch.initial_seed() is base_seed+worker_id,
    so each worker gets a different, run-reproducible stream."""
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_dataloader(dataset, collator, batch_size: int = 4, shuffle: bool = False,
                    num_workers: int = 0, seed: int = 42) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)                          # drives shuffling AND worker base_seed
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, collate_fn=collator,
        worker_init_fn=seed_worker, generator=g,
        drop_last=False, persistent_workers=False,
    )


def build_splits(data_root: str = "data", seed: int = 42, val_frac: float = 0.2):
    """Return (train_df, val_df, test_df, train_audio_dir, test_audio_dir)."""
    csvs = os.path.join(data_root, "dataset", "csvs")
    auds = os.path.join(data_root, "dataset", "audios")
    train_csv, test_csv = os.path.join(csvs, "train.csv"), os.path.join(csvs, "test.csv")

    full = pd.read_csv(train_csv)
    tr, va = stratified_split(full, seed=seed, val_frac=val_frac)
    test_df = pd.read_csv(test_csv)              # original row order preserved
    return (full.iloc[tr].reset_index(drop=True),
            full.iloc[va].reset_index(drop=True),
            test_df,
            os.path.join(auds, "train"), os.path.join(auds, "test"))


# ==========================================================================
# Verification
# ==========================================================================
def _hdr(t):
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


def main():
    ap = argparse.ArgumentParser("dataset.py verification")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--max_audio_sec", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--val_frac", type=float, default=0.2)
    args = ap.parse_args()

    print(f"torch {torch.__version__} | threads={torch.get_num_threads()} | "
          f"cuda={torch.cuda.is_available()}")
    print(f"args: {vars(args)}")
    results = {}

    csvs = os.path.join(args.data_root, "dataset", "csvs")
    auds = os.path.join(args.data_root, "dataset", "audios")

    # ---------------- (a) transcripts ----------------
    _hdr("(a) TRANSCRIPT CACHE GENERATION")
    transcripts = ensure_transcripts(
        [os.path.join(csvs, "train.csv"), os.path.join(csvs, "test.csv")],
        [os.path.join(auds, "train"), os.path.join(auds, "test")],
        cache_path=os.path.join(args.data_root, "transcripts_cache.csv"))
    print(f"\n  total transcripts: {len(transcripts)} (expected 100 = 68 train + 32 test)")
    empty = [k for k, v in transcripts.items() if not v.strip()]
    print(f"  empty transcripts: {len(empty)} {empty[:5]}")

    # audio_160 is in BOTH csvs but is a different recording in each.
    dup = [k for k in transcripts if k.endswith("/audio_160")]
    print(f"\n  collision check - keys ending in '/audio_160': {dup}")
    if len(dup) == 2:
        t_a, t_b = transcripts[dup[0]], transcripts[dup[1]]
        print(f"    {dup[0]}: ({len(t_a.split())} words) {t_a[:90]}...")
        print(f"    {dup[1]}: ({len(t_b.split())} words) {t_b[:90]}...")
        print(f"    the two transcripts are DIFFERENT: {t_a != t_b}")
    collision_ok = len(dup) == 2 and transcripts[dup[0]] != transcripts[dup[1]]
    lens = [len(v.split()) for v in transcripts.values()]
    print(f"  words per transcript: min={min(lens)} median={int(np.median(lens))} max={max(lens)}")
    print("\n  3 decoded samples:")
    for fn in list(transcripts)[:3]:
        t = transcripts[fn]
        print(f"    [{fn}] ({len(t.split())} words) {t[:200]}{'...' if len(t) > 200 else ''}")
    results["a"] = len(transcripts) == 100 and len(empty) == 0 and collision_ok

    # ---------------- splits ----------------
    _hdr("SPLIT CHECK (deterministic, stratified over 5 label bins)")
    train_df, val_df, test_df, tr_dir, te_dir = build_splits(
        args.data_root, seed=args.seed, val_frac=args.val_frac)
    print(f"  train={len(train_df)}  val={len(val_df)}  test={len(test_df)} "
          f"(test has label col? {'label' in test_df.columns})")
    for nm, d in (("train", train_df), ("val", val_df)):
        vc = pd.Series([label_bin(v) for v in d["label"]]).value_counts().sort_index()
        print(f"  {nm:5s} bin counts: {vc.to_dict()}")
    overlap = set(train_df['filename']) & set(val_df['filename'])
    t2, v2, *_ = build_splits(args.data_root, seed=args.seed, val_frac=args.val_frac)
    same = list(t2['filename']) == list(train_df['filename'])
    print(f"  train/val overlap: {len(overlap)} | split reproducible with same seed: {same}")
    t3, v3, *_ = build_splits(args.data_root, seed=args.seed + 1, val_frac=args.val_frac)
    print(f"  different seed gives different split: {list(v3['filename']) != list(val_df['filename'])}")
    results["split"] = (len(overlap) == 0 and same
                        and len(train_df) + len(val_df) == 68
                        and 'label' not in test_df.columns)

    fe, tok = build_processors()
    print(f"\n  feature extractor: {type(fe).__name__} sr={fe.sampling_rate} "
          f"do_normalize={fe.do_normalize} return_attention_mask={fe.return_attention_mask}")
    print(f"  tokenizer        : {type(tok).__name__} vocab={tok.vocab_size}")
    collator = Collator(fe, tok, max_text_len=256)

    # ---------------- (b) val determinism vs train augmentation ----------------
    _hdr("(b) VAL DETERMINISM vs TRAIN AUGMENTATION")
    val_ds = GrammarDataset(val_df, tr_dir, transcripts, is_train=False,
                            max_audio_sec=args.max_audio_sec)
    tr_ds = GrammarDataset(train_df, tr_dir, transcripts, is_train=True,
                           max_audio_sec=args.max_audio_sec)

    set_seed(args.seed)
    v1 = val_ds[0]
    set_seed(args.seed + 999)                    # deliberately different RNG state
    v2 = val_ds[0]
    val_same = np.array_equal(v1["wav"], v2["wav"])
    print(f"  val[0] call#1 rms={np.sqrt((v1['wav']**2).mean()):.8f} len={v1['wav'].size}")
    print(f"  val[0] call#2 rms={np.sqrt((v2['wav']**2).mean()):.8f} len={v2['wav'].size}")
    print(f"  bit-identical across calls (RNG state changed in between): {val_same}")
    print(f"  val gain_db/snr_db are NaN (augmentation off): "
          f"{np.isnan(v1['gain_db'])} / {np.isnan(v1['snr_db'])}")

    clean = decode_audio(resolve_audio_path(tr_dir, str(train_df.iloc[0]['filename'])),
                         max_sec=args.max_audio_sec)
    set_seed(args.seed)
    a1 = tr_ds[0]
    a2 = tr_ds[0]
    print(f"\n  train[0] draw#1: gain={a1['gain_db']:+.3f} dB  snr={a1['snr_db']:.3f} dB")
    print(f"  train[0] draw#2: gain={a2['gain_db']:+.3f} dB  snr={a2['snr_db']:.3f} dB")
    train_differs = not np.array_equal(a1["wav"], a2["wav"])
    print(f"  consecutive train draws differ: {train_differs}")

    # verify the gain was actually applied at the requested magnitude
    gain_lin = 10.0 ** (a1["gain_db"] / 20.0)
    rms_clean = np.sqrt((clean ** 2).mean())
    rms_aug = np.sqrt((a1["wav"] ** 2).mean())
    expected = rms_clean * gain_lin
    print(f"\n  gain check : clean rms={rms_clean:.6f}  x10^(gain/20)={gain_lin:.4f} "
          f"-> expected {expected:.6f}, observed {rms_aug:.6f} "
          f"(ratio {rms_aug/expected:.4f}; >1 because noise adds power)")
    # recover the realised SNR from the residual
    resid = a1["wav"] - clean * gain_lin
    snr_meas = 20 * np.log10(expected / (np.sqrt((resid ** 2).mean()) + 1e-12))
    print(f"  snr check  : requested {a1['snr_db']:.3f} dB, "
          f"measured from residual {snr_meas:.3f} dB "
          f"(delta {abs(snr_meas - a1['snr_db']):.3f} dB)")
    in_range = (-6.0 <= a1["gain_db"] <= 6.0) and (15.0 <= a1["snr_db"] <= 30.0)
    print(f"  gain in [-6,6] and snr in [15,30]: {in_range}")
    results["b"] = (val_same and train_differs and in_range
                    and abs(snr_meas - a1["snr_db"]) < 0.5
                    and np.isnan(v1["gain_db"]))

    # ---------------- (c) workers draw differently ----------------
    _hdr("(c) WORKER 0 vs WORKER 1 ON THE SAME SAMPLE INDEX")
    rep = Subset(tr_ds, [0, 0, 0, 0])            # same underlying sample, 4x
    dl = make_dataloader(rep, collator, batch_size=1, shuffle=False,
                         num_workers=args.num_workers, seed=args.seed)
    seen = []
    for batch in dl:
        seen.append((batch["worker_ids"][0], batch["sample_ids"][0],
                     batch["aug_gain_db"][0], batch["aug_snr_db"][0],
                     batch["input_values"][0]))
    for w, sid, g, s, _ in seen:
        print(f"  worker {w} | sample {sid} | gain={g:+.4f} dB | snr={s:.4f} dB")
    w_ids = {w for w, *_ in seen}
    gains = [round(g, 10) for _, _, g, _, _ in seen]
    snrs = [round(s, 10) for _, _, _, s, _ in seen]
    same_sample = len({sid for _, sid, *_ in seen}) == 1
    print(f"\n  all four rows are the same underlying sample: {same_sample}")
    print(f"  distinct worker ids observed : {sorted(w_ids)}")
    print(f"  distinct gain draws          : {len(set(gains))}/4")
    print(f"  distinct snr draws           : {len(set(snrs))}/4")
    w0 = [g for (w, _, g, _, _) in seen if w == 0]
    w1 = [g for (w, _, g, _, _) in seen if w == 1]
    print(f"  worker0 gains={['%+.4f' % x for x in w0]}  "
          f"worker1 gains={['%+.4f' % x for x in w1]}")
    print(f"  worker0 and worker1 share NO gain value: {not (set(w0) & set(w1))}")
    results["c"] = (same_sample and w_ids == {0, 1}
                    and len(set(gains)) == 4 and len(set(snrs)) == 4
                    and not (set(w0) & set(w1)))

    # ---------------- (d) run-to-run reproducibility ----------------
    _hdr(f"(d) TWO RUNS WITH --seed {args.seed} ARE BIT-IDENTICAL")

    def one_run():
        set_seed(args.seed)
        ds = GrammarDataset(train_df, tr_dir, transcripts, is_train=True,
                            max_audio_sec=args.max_audio_sec)
        dl = make_dataloader(ds, collator, batch_size=args.batch_size, shuffle=True,
                             num_workers=args.num_workers, seed=args.seed)
        return next(iter(dl))

    r1, r2 = one_run(), one_run()
    iv = torch.equal(r1["input_values"], r2["input_values"])
    lb = torch.equal(r1["labels"], r2["labels"])
    ids_eq = r1["sample_ids"] == r2["sample_ids"]
    am = torch.equal(r1["audio_attention_mask"], r2["audio_attention_mask"])
    tx = torch.equal(r1["input_ids"], r2["input_ids"])
    print(f"  batch shapes: input_values={tuple(r1['input_values'].shape)} "
          f"audio_mask={tuple(r1['audio_attention_mask'].shape)} "
          f"input_ids={tuple(r1['input_ids'].shape)} labels={tuple(r1['labels'].shape)}")
    print(f"  sample_ids run1: {r1['sample_ids']}")
    print(f"  sample_ids run2: {r2['sample_ids']}")
    print(f"  run1 gains: {['%+.4f' % g for g in r1['aug_gain_db']]}")
    print(f"  run2 gains: {['%+.4f' % g for g in r2['aug_gain_db']]}")
    print(f"  labels run1: {r1['labels'].tolist()}")
    print(f"\n  shuffle order identical   : {ids_eq}")
    print(f"  input_values bit-identical: {iv}  "
          f"(max abs diff {(r1['input_values']-r2['input_values']).abs().max().item():.3e})")
    print(f"  labels bit-identical      : {lb}")
    print(f"  audio mask identical      : {am}")
    print(f"  input_ids identical       : {tx}")

    set_seed(args.seed + 1)
    ds3 = GrammarDataset(train_df, tr_dir, transcripts, is_train=True,
                         max_audio_sec=args.max_audio_sec)
    r3 = next(iter(make_dataloader(ds3, collator, batch_size=args.batch_size,
                                   shuffle=True, num_workers=args.num_workers,
                                   seed=args.seed + 1)))
    diff_seed = not torch.equal(r1["input_values"], r3["input_values"]) \
        if r1["input_values"].shape == r3["input_values"].shape else True
    print(f"  a DIFFERENT seed gives different data: {diff_seed} "
          f"(ids {r3['sample_ids']})")
    results["d"] = iv and lb and ids_eq and am and tx and diff_seed

    # ---------------- test-mode batch ----------------
    _hdr("TEST MODE (no labels, original row order preserved)")
    te_ds = GrammarDataset(test_df, te_dir, transcripts, is_train=False,
                           max_audio_sec=args.max_audio_sec)
    te_dl = make_dataloader(te_ds, collator, batch_size=args.batch_size,
                            shuffle=False, num_workers=0, seed=args.seed)
    tb = next(iter(te_dl))
    order_ok = tb["sample_ids"] == list(test_df["filename"])[:args.batch_size]
    print(f"  batch sample_ids : {tb['sample_ids']}")
    print(f"  csv row order    : {list(test_df['filename'])[:args.batch_size]}")
    print(f"  order preserved  : {order_ok}")
    print(f"  labels is None   : {tb['labels'] is None}")
    print(f"  input_values     : {tuple(tb['input_values'].shape)}  "
          f"audio_mask sums={tb['audio_attention_mask'].sum(1).tolist()}")
    results["test_mode"] = order_ok and tb["labels"] is None

    # ---------------- padding sanity ----------------
    _hdr("PADDING / MASK SANITY")
    lens = [int(x) for x in tb["audio_attention_mask"].sum(1)]
    raw = [decode_audio(resolve_audio_path(te_dir, s), max_sec=args.max_audio_sec).size
           for s in tb["sample_ids"]]
    print(f"  mask lengths        : {lens}")
    print(f"  true decoded lengths: {raw}")
    print(f"  mask matches true length: {lens == raw}")
    print(f"  padded width = max len : "
          f"{tb['input_values'].shape[1] == max(raw)} ({tb['input_values'].shape[1]} vs {max(raw)})")
    pad_region_zero = all(
        torch.allclose(tb["input_values"][i, lens[i]:],
                       torch.zeros(tb["input_values"].shape[1] - lens[i]))
        for i in range(len(lens)) if lens[i] < tb["input_values"].shape[1])
    print(f"  padded region is zero  : {pad_region_zero}")
    tl = tb["text_attention_mask"].sum(1).tolist()
    print(f"  text mask lengths      : {tl} (max_length cap 256 respected: "
          f"{tb['input_ids'].shape[1] <= 256})")
    results["padding"] = (lens == raw and tb["input_values"].shape[1] == max(raw)
                          and pad_region_zero and tb["input_ids"].shape[1] <= 256)

    # ---------------- summary ----------------
    _hdr("SUMMARY")
    for k, v in results.items():
        print(f"  {k:10s} : {'PASS' if v else 'FAIL'}")
    ok = all(results.values())
    print(f"\n  OVERALL: {'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
