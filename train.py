"""
train.py - Spoken Grammar Scoring (SHL assignment)

SELF-CONTAINED: this file inlines every class and function it needs
(audio decoding, transcript cache, splits, Dataset, Collator, worker seeding,
safetensors conversion, the model, and the 4-group optimizer builder). It has
no local imports and runs on CPU on its own.

Dataset realities this code is built around (all verified, not assumed):
  * 25 of the 100 ".wav" files are MP4/AAC containers that libsndfile cannot
    open -> all audio I/O goes through PyAV.
  * Only 12 of 100 files are 16 kHz and 9 are stereo -> everything is
    downmixed to mono and resampled to 16 kHz on read.
  * Labels are half-point values 1.0..5.0, not integers; test.csv has no
    label column.
  * "audio_160" appears in BOTH train.csv and test.csv as two DIFFERENT
    recordings -> transcripts are keyed "split/filename", never filename.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset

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

NEG_INF = -1e9

# Parameter-group routing for build_optimizer().
# `cross_ln` is the LayerNorm of the cross-attention block, so it travels with
# the sequence layers (the PDF puts "cross-attention" in the sequence group);
# it is 1-D, so it lands in the no-decay half.
SEQ_PREFIXES = ("audio_proj", "audio_transformer", "audio_attn_pool",
                "text_proj", "text_gru", "text_pool_proj",
                "cross_attn", "cross_ln")
HEAD_PREFIXES = ("fusion_gate", "scoring_head")
LAYER_WEIGHT_NAMES = ("audio_layer_weights", "text_layer_weights")


# --------------------------------------------------------------------------
# checkpoint loading
# --------------------------------------------------------------------------
def ensure_local_safetensors(repo_id: str, cache_root: str = "models") -> str:
    """Materialise `repo_id` as a local safetensors snapshot and return its path.

    Why this exists: transformers >= 4.56 refuses to `torch.load` a .bin
    checkpoint unless torch >= 2.6 (CVE-2025-32434), and
    `facebook/wav2vec2-base` publishes ONLY pytorch_model.bin - no
    safetensors. Rather than silently substitute a different checkpoint, we
    convert that exact checkpoint once, with weights_only=True, and load the
    converted copy from then on. Same weights, same repo, no torch upgrade.
    """
    import shutil

    from huggingface_hub import hf_hub_download
    from safetensors.torch import save_file

    local = os.path.join(cache_root, repo_id.replace("/", "__"))
    target = os.path.join(local, "model.safetensors")
    if os.path.exists(target):
        return local

    os.makedirs(local, exist_ok=True)
    for fn in ("config.json", "preprocessor_config.json", "tokenizer_config.json",
               "vocab.json", "vocab.txt", "tokenizer.json", "special_tokens_map.json"):
        try:
            shutil.copyfile(hf_hub_download(repo_id, fn), os.path.join(local, fn))
        except Exception:
            pass                                 # optional files

    bin_path = hf_hub_download(repo_id, "pytorch_model.bin")
    sd = torch.load(bin_path, map_location="cpu", weights_only=True)
    sd = {k: v.contiguous().clone() for k, v in sd.items()
          if isinstance(v, torch.Tensor)}
    save_file(sd, target, metadata={"format": "pt"})
    print(f"  [checkpoint] converted {repo_id} -> {target} ({len(sd)} tensors)")
    return local


def load_frozen_encoder(cls, repo_id: str, **kwargs):
    """from_pretrained(repo_id), falling back to a local safetensors copy."""
    try:
        return cls.from_pretrained(repo_id, **kwargs)
    except ValueError as e:
        if "2.6" not in str(e) and "torch.load" not in str(e):
            raise
        print(f"  [checkpoint] {repo_id}: .bin blocked under torch "
              f"{torch.__version__}; converting to safetensors once")
        return cls.from_pretrained(ensure_local_safetensors(repo_id), **kwargs)


# --------------------------------------------------------------------------
# masked pooling helpers
# --------------------------------------------------------------------------
def masked_mean(seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """seq (B,T,D), mask (B,T) 1=valid -> (B,D)."""
    m = mask.unsqueeze(-1).to(seq.dtype)
    return (seq * m).sum(1) / m.sum(1).clamp(min=1.0)


def masked_max(seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Padded positions are pushed to -1e9 so they can never win the max."""
    m = mask.unsqueeze(-1).bool()
    return seq.masked_fill(~m, NEG_INF).max(dim=1).values


class MaskedAttentionPool(nn.Module):
    """Learnable scorer over a (B,T,D) sequence; padded frames get -1e9.

    bias=False on purpose: softmax is invariant to a constant added to every
    logit, and the bias would add exactly that, so its gradient is
    structurally zero. Carrying a parameter that can never learn would be
    dead weight and would break the "every trainable param gets a gradient"
    check for the wrong reason.
    """

    def __init__(self, d: int):
        super().__init__()
        self.scorer = nn.Linear(d, 1, bias=False)

    def forward(self, seq, mask, return_weights: bool = False):
        scores = self.scorer(seq).squeeze(-1)                 # (B,T)
        scores = scores.masked_fill(~mask.bool(), NEG_INF)
        w = torch.softmax(scores, dim=1)                      # (B,T)
        pooled = torch.bmm(w.unsqueeze(1), seq).squeeze(1)    # (B,D)
        return (pooled, w) if return_weights else pooled


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
class GrammarScorer(nn.Module):
    def __init__(self, d: int = 256, nhead: int = 4, dropout: float = 0.1,
                 audio_encoder: str = AUDIO_ENCODER,
                 text_encoder: str = TEXT_ENCODER,
                 pretrained: bool = True):
        super().__init__()
        from transformers import (BertConfig, BertModel, Wav2Vec2Config,
                                  Wav2Vec2Model)
        self.d = d

        # ---------------- frozen encoders ----------------
        if pretrained:
            self.wav2vec2 = load_frozen_encoder(
                Wav2Vec2Model, audio_encoder, output_hidden_states=True)
            self.bert = load_frozen_encoder(
                BertModel, text_encoder, output_hidden_states=True)
        else:                                   # tiny random stand-in for tests
            self.wav2vec2 = Wav2Vec2Model(Wav2Vec2Config(output_hidden_states=True))
            self.bert = BertModel(BertConfig(output_hidden_states=True))
        self.wav2vec2.config.output_hidden_states = True
        self.bert.config.output_hidden_states = True

        for p in self.wav2vec2.parameters():
            p.requires_grad = False
        for p in self.bert.parameters():
            p.requires_grad = False
        self.wav2vec2.eval()
        self.bert.eval()

        a_hidden = self.wav2vec2.config.hidden_size          # 768
        t_hidden = self.bert.config.hidden_size              # 768
        a_layers = self.wav2vec2.config.num_hidden_layers + 1  # 13
        t_layers = self.bert.config.num_hidden_layers + 1      # 13

        # ---------------- 1. audio stream ----------------
        self.audio_layer_weights = nn.Parameter(torch.zeros(a_layers))
        self.audio_proj = nn.Linear(a_hidden, d)
        self.audio_transformer = nn.TransformerEncoderLayer(
            d_model=d, nhead=nhead, batch_first=True)
        self.audio_attn_pool = MaskedAttentionPool(d)

        # ---------------- 2. text stream ----------------
        self.text_layer_weights = nn.Parameter(torch.zeros(t_layers))
        self.text_proj = nn.Linear(t_hidden, d)
        self.text_gru = nn.GRU(d, d // 2, num_layers=1,
                               batch_first=True, bidirectional=True)
        self.text_pool_proj = nn.Linear(2 * d, d)

        # ---------------- 3. cross-modal attention ----------------
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d, num_heads=nhead, batch_first=True)
        self.cross_ln = nn.LayerNorm(d)

        # ---------------- 4. fusion + head ----------------
        self.fusion_gate = nn.Linear(3 * d, 3 * d)
        self.scoring_head = nn.Sequential(
            nn.Linear(d, d // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d // 2, 1))

    # keep the frozen encoders in eval mode even under model.train()
    def train(self, mode: bool = True):
        super().train(mode)
        self.wav2vec2.eval()
        self.bert.eval()
        return self

    @staticmethod
    def _weighted_layer_sum(hidden_states, weights):
        """sum_l softmax(w)_l * H_l  -> (B,T,H)"""
        stacked = torch.stack(hidden_states, dim=0)           # (L,B,T,H)
        w = torch.softmax(weights, dim=0).view(-1, 1, 1, 1)
        return (stacked * w).sum(0)

    def forward(self, input_values, audio_attention_mask,
                input_ids, text_attention_mask, return_internals: bool = False):
        # ---------------- 1. audio ----------------
        with torch.no_grad():                    # encoder is frozen
            a_out = self.wav2vec2(input_values,
                                  attention_mask=audio_attention_mask,
                                  output_hidden_states=True)
        a_hs = self.layer_sum_audio(a_out.hidden_states)      # (B,Ta,768)
        audio_seq = self.audio_proj(a_hs)                     # (B,Ta,d)

        frame_mask = self.wav2vec2._get_feature_vector_attention_mask(
            audio_seq.shape[1], audio_attention_mask)         # (B,Ta) 1=valid
        frame_pad = ~frame_mask.bool()                        # True = padded

        audio_seq = self.audio_transformer(audio_seq, src_key_padding_mask=frame_pad)
        a_vec, attn_w = self.audio_attn_pool(audio_seq, frame_mask, return_weights=True)

        # ---------------- 2. text ----------------
        with torch.no_grad():
            t_out = self.bert(input_ids=input_ids,
                              attention_mask=text_attention_mask,
                              output_hidden_states=True)
        t_hs = self.layer_sum_text(t_out.hidden_states)       # (B,Tt,768)
        text_proj = self.text_proj(t_hs)                      # (B,Tt,d)

        max_text_len = text_proj.shape[1]
        lengths = text_attention_mask.sum(dim=1).cpu()
        packed = pack_padded_sequence(text_proj, lengths, batch_first=True,
                                      enforce_sorted=False)
        gru_out, _ = self.text_gru(packed)
        text_seq, _ = pad_packed_sequence(gru_out, batch_first=True,
                                          total_length=max_text_len)  # (B,Tt,d)

        t_mean = masked_mean(text_seq, text_attention_mask)
        t_max = masked_max(text_seq, text_attention_mask)
        t_vec = self.text_pool_proj(torch.cat([t_mean, t_max], dim=-1))  # (B,d)

        # ---------------- 3. cross-modal ----------------
        attn_out, cross_w = self.cross_attn(
            query=text_seq, key=audio_seq, value=audio_seq,
            key_padding_mask=frame_pad, need_weights=True)
        cross_seq = self.cross_ln(text_seq + attn_out)
        c_vec = masked_mean(cross_seq, text_attention_mask)    # (B,d)

        # ---------------- 4. fusion + head ----------------
        sources = torch.stack([a_vec, t_vec, c_vec], dim=1)    # (B,3,d)
        gate_logits = self.fusion_gate(
            torch.cat([a_vec, t_vec, c_vec], dim=-1)).view(-1, 3, self.d)
        gates = torch.softmax(gate_logits, dim=1)              # sums to 1 over 3
        fused = (gates * sources).sum(dim=1)                   # (B,d)

        logit = self.scoring_head(fused)                       # (B,1)
        score = 1.0 + 4.0 * torch.sigmoid(logit.squeeze(-1))   # (B,) in (1,5)

        if not return_internals:
            return score
        return {
            "score": score, "a": a_vec, "t": t_vec, "c": c_vec,
            "audio_seq": audio_seq, "text_seq": text_seq, "cross_seq": cross_seq,
            "frame_mask": frame_mask, "gates": gates,
            "attn_pool_weights": attn_w, "cross_attn_weights": cross_w,
            "logit": logit.squeeze(-1),
        }

    def layer_sum_audio(self, hs):
        return self._weighted_layer_sum(hs, self.audio_layer_weights)

    def layer_sum_text(self, hs):
        return self._weighted_layer_sum(hs, self.text_layer_weights)


# --------------------------------------------------------------------------
# 5. four-group AdamW
# --------------------------------------------------------------------------
def layernorm_param_names(model: nn.Module) -> set[str]:
    """Names of every parameter owned by an nn.LayerNorm module.

    Detected by MODULE TYPE, not by substring. A name-based test ("norm" in
    name) misses `cross_ln.weight` and would silently apply weight decay to a
    LayerNorm gain, which the PDF forbids.
    """
    out: set[str] = set()
    for mod_name, mod in model.named_modules():
        if isinstance(mod, nn.LayerNorm):
            for pn, _ in mod.named_parameters(recurse=False):
                out.add(f"{mod_name}.{pn}" if mod_name else pn)
    return out


def _no_decay(name: str, ln_names: set[str]) -> bool:
    return (name in ln_names) or ("bias" in name.split(".")[-1])


def build_optimizer(model: nn.Module, lr_seq: float = 3e-5, lr_head: float = 1e-3,
                    weight_decay: float = 0.01, verbose: bool = True):
    """AdamW with the four groups the PDF requires.

    weight decay is applied to neither biases, LayerNorm parameters, nor the
    layer-weight scalars; the layer-weight scalars, gate and MLP head train at
    the faster `lr_head`.
    """
    buckets = {
        "1_seq_decay":    {"params": [], "names": [], "lr": lr_seq,  "weight_decay": weight_decay},
        "2_seq_nodecay":  {"params": [], "names": [], "lr": lr_seq,  "weight_decay": 0.0},
        "3_head_decay":   {"params": [], "names": [], "lr": lr_head, "weight_decay": weight_decay},
        "4_head_nodecay": {"params": [], "names": [], "lr": lr_head, "weight_decay": 0.0},
    }

    ln_names = layernorm_param_names(model)
    unrouted = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        top = name.split(".")[0]
        if top in LAYER_WEIGHT_NAMES:            # scalars -> head lr, no decay
            key = "4_head_nodecay"
        elif top in SEQ_PREFIXES:
            key = "2_seq_nodecay" if _no_decay(name, ln_names) else "1_seq_decay"
        elif top in HEAD_PREFIXES:
            key = "4_head_nodecay" if _no_decay(name, ln_names) else "3_head_decay"
        else:
            unrouted.append(name)
            continue
        buckets[key]["params"].append(p)
        buckets[key]["names"].append(name)

    assert not unrouted, f"parameters not routed to any group: {unrouted}"

    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if verbose:
        print(f"  frozen parameters   : {frozen:,}")
        print(f"  trainable parameters: {trainable:,}")
        print(f"  total               : {frozen + trainable:,} "
              f"({100.0 * trainable / (frozen + trainable):.3f}% trainable)")
        print(f"\n  AdamW parameter groups ({len(buckets)}):")

    grouped = 0
    param_groups = []
    for key, b in buckets.items():
        n_el = sum(p.numel() for p in b["params"])
        grouped += n_el
        if verbose:
            print(f"    [{key}] tensors={len(b['params']):2d}  elements={n_el:>9,}  "
                  f"lr={b['lr']:.1e}  weight_decay={b['weight_decay']}")
            for nm in b["names"]:
                print(f"        - {nm}")
        param_groups.append({"params": b["params"], "lr": b["lr"],
                             "weight_decay": b["weight_decay"], "name": key})

    assert grouped == trainable, \
        f"group partition incomplete: {grouped} grouped vs {trainable} trainable"

    decayed = set(buckets["1_seq_decay"]["names"]) | set(buckets["3_head_decay"]["names"])
    leaked = sorted(n for n in decayed
                    if n in ln_names or "bias" in n.split(".")[-1]
                    or n.split(".")[0] in LAYER_WEIGHT_NAMES)
    assert not leaked, f"weight decay wrongly applied to: {leaked}"
    if verbose:
        print(f"  no-decay check : 0 biases / LayerNorms / layer-weight scalars "
              f"in a decay group  OK")
        train_ln = sorted(n for n in ln_names
                          if dict(model.named_parameters())[n].requires_grad)
        print(f"  trainable LayerNorm params (found by module TYPE, not name): {train_ln}")
    if verbose:
        print(f"\n  partition check: {grouped:,} grouped == {trainable:,} trainable  OK")

    opt = torch.optim.AdamW(param_groups, lr=lr_seq, weight_decay=weight_decay)
    return opt, {"frozen": frozen, "trainable": trainable, "buckets": buckets}


# --------------------------------------------------------------------------
# split loading rooted at --data_dir
# --------------------------------------------------------------------------
def load_splits(data_dir: str, seed: int = 42, val_frac: float = 0.2):
    """Return (train_df, val_df, test_df, train_audio_dir, test_audio_dir)."""
    csvs = os.path.join(data_dir, "csvs")
    auds = os.path.join(data_dir, "audios")
    full = pd.read_csv(os.path.join(csvs, "train.csv"))
    tr, va = stratified_split(full, seed=seed, val_frac=val_frac)
    test_df = pd.read_csv(os.path.join(csvs, "test.csv"))   # original order kept
    return (full.iloc[tr].reset_index(drop=True),
            full.iloc[va].reset_index(drop=True),
            test_df,
            os.path.join(auds, "train"), os.path.join(auds, "test"))


# --------------------------------------------------------------------------
# deterministic length-bucketed batching (TRAIN ONLY)
# --------------------------------------------------------------------------
def audio_lengths(df: pd.DataFrame, audio_dir: str, max_audio_sec: float):
    """Post-truncation sample counts, read from container headers (no decode)."""
    import av
    out = []
    for fn in df["filename"]:
        p = resolve_audio_path(audio_dir, str(fn))
        try:
            with av.open(p) as c:
                st = next(s for s in c.streams if s.type == "audio")
                dur = float(st.duration * st.time_base) if st.duration else max_audio_sec
        except Exception:
            dur = max_audio_sec
        out.append(int(min(dur, max_audio_sec) * TARGET_SR))
    return out


class LengthBucketBatchSampler(torch.utils.data.Sampler):
    """Batches of similar-length clips, deterministic given (seed, epoch).

    Why: wav2vec2-base normalises with GroupNorm over the TIME axis in its
    frozen conv frontend, so zero-padding perturbs a clip's own features.
    Mixing a 24 s clip with a 60 s clip in one batch maximises that padding;
    bucketing by length minimises it, and it also cuts CPU cost because the
    padded width of each batch drops to roughly its longest member.

    Shuffling happens at the BATCH level (plus a pre-sort jitter), so epochs
    still differ while every batch stays length-homogeneous.
    """

    def __init__(self, lengths, batch_size: int, seed: int = 42,
                 shuffle: bool = True, drop_last: bool = False):
        self.lengths = np.asarray(lengths)
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _batches(self):
        rng = np.random.default_rng(self.seed + 1000 * self.epoch)
        n = len(self.lengths)
        perm = rng.permutation(n) if self.shuffle else np.arange(n)
        order = perm[np.argsort(self.lengths[perm], kind="stable")]
        batches = [order[i:i + self.batch_size].tolist()
                   for i in range(0, n, self.batch_size)]
        if self.drop_last and batches and len(batches[-1]) < self.batch_size:
            batches.pop()
        if self.shuffle:
            rng.shuffle(batches)
        return batches

    def __iter__(self):
        return iter(self._batches())

    def __len__(self):
        return len(self._batches())


def make_bucketed_loader(dataset, collator, lengths, batch_size, seed,
                         num_workers=0, shuffle=True):
    sampler = LengthBucketBatchSampler(lengths, batch_size, seed=seed, shuffle=shuffle)
    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collator,
                        num_workers=num_workers, worker_init_fn=seed_worker,
                        generator=g, persistent_workers=False)
    return loader, sampler


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def pearson_safe(y_true, y_pred):
    """Pearson r that never returns NaN.

    With n<2, or when either side is constant (which really happens on a
    14-sample val split early in training, when the head still predicts an
    almost identical score for everything), the correlation is undefined;
    we return 0.0 and flag it rather than poison the logs with NaN.
    """
    a = np.asarray(y_true, dtype=np.float64).ravel()
    b = np.asarray(y_pred, dtype=np.float64).ravel()
    if a.size < 2 or b.size < 2 or a.size != b.size:
        return float("nan"), "undefined (n < 2)"
    sa, sb = a.std(), b.std()
    if sa < 1e-12 or sb < 1e-12:
        which = "targets" if sa < 1e-12 else "predictions"
        return 0.0, f"degenerate ({which} have zero variance) -> reported as 0.0"
    r = float(np.corrcoef(a, b)[0, 1])
    if not np.isfinite(r):
        return 0.0, "non-finite -> reported as 0.0"
    return r, ""


def rmse(y_true, y_pred):
    a = np.asarray(y_true, dtype=np.float64).ravel()
    b = np.asarray(y_pred, dtype=np.float64).ravel()
    return float(np.sqrt(np.mean((a - b) ** 2)))


def loss_terms(pred, target, w_l1: float, w_mse: float):
    """total = w_l1 * L1 + w_mse * MSE, with the two terms reported separately."""
    l1 = torch.nn.functional.l1_loss(pred, target)
    mse = torch.nn.functional.mse_loss(pred, target)
    return w_l1 * l1 + w_mse * mse, l1, mse


# --------------------------------------------------------------------------
# linear warmup -> cosine decay, stepped once per optimizer step
# --------------------------------------------------------------------------
def build_scheduler(optimizer, total_steps: int, warmup_ratio: float = 0.1):
    warmup = max(1, int(round(total_steps * warmup_ratio)))

    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        prog = min(1.0, max(0.0, prog))
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda), warmup


# --------------------------------------------------------------------------
# checkpoint helpers
# --------------------------------------------------------------------------
def trainable_state_dict(model: nn.Module):
    """Only the ~3M trainable tensors.

    The full state_dict is ~204M params (~815 MB) and 98.5% of it is the two
    FROZEN encoders, which are byte-identical to the public checkpoints and
    are reloaded by name at inference. Saving them would be dead weight.
    """
    train_names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu().clone()
            for k, v in model.state_dict().items() if k in train_names}


def load_trainable_state_dict(model: nn.Module, sd: dict):
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected, f"unexpected keys in checkpoint: {unexpected[:10]}"
    train_names = {n for n, p in model.named_parameters() if p.requires_grad}
    not_restored = sorted(train_names - set(sd.keys()))
    assert not not_restored, f"trainable params missing from checkpoint: {not_restored[:10]}"
    return len(sd), len(missing)


# ==========================================================================
# training
# ==========================================================================
def _hdr(t):
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


def evaluate(model, loader, w_l1, w_mse, device="cpu"):
    """Full-set validation: every prediction is gathered, then metrics once."""
    model.eval()
    preds, trues, ids = [], [], []
    with torch.no_grad():
        for b in loader:
            p = model(b["input_values"].to(device), b["audio_attention_mask"].to(device),
                      b["input_ids"].to(device), b["text_attention_mask"].to(device))
            preds.append(p.cpu())
            trues.append(b["labels"].cpu())
            ids.extend(b["sample_ids"])
    preds = torch.cat(preds)
    trues = torch.cat(trues)
    total, l1, mse = loss_terms(preds, trues, w_l1, w_mse)
    r, note = pearson_safe(trues.numpy(), preds.numpy())
    return {"total": total.item(), "l1": l1.item(), "mse": mse.item(),
            "pearson": r, "pearson_note": note,
            "rmse": rmse(trues.numpy(), preds.numpy()),
            "preds": preds.numpy(), "trues": trues.numpy(), "ids": ids}


def parse_args():
    p = argparse.ArgumentParser("train.py - spoken grammar scoring")
    p.add_argument("--data_dir", default="data/dataset")
    p.add_argument("--cache_path", default="data/transcripts_cache.csv")
    p.add_argument("--model_cache_dir", default="models")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--max_audio_sec", type=float, default=15.0)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--lr_seq", type=float, default=3e-5)
    p.add_argument("--lr_head", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--w_l1", type=float, default=0.5)
    p.add_argument("--w_mse", type=float, default=0.5)
    p.add_argument("--val_frac", type=float, default=0.2)
    p.add_argument("--checkpoint_path", default="checkpoint.pt")
    p.add_argument("--no_bucket", action="store_true",
                   help="disable length-bucketed batching (debug)")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)                      # random + numpy + torch
    device = "cpu"

    _hdr("CONFIG")
    print(f"  torch {torch.__version__} | threads={torch.get_num_threads()} | "
          f"cuda={torch.cuda.is_available()} | device={device}")
    for k, v in vars(args).items():
        print(f"    --{k:<18} {v}")
    print(f"  loss = {args.w_l1} * L1 + {args.w_mse} * MSE")
    print("    (equal weights: L1 is robust to the handful of 1.0/5.0 outliers,")
    print("     MSE keeps the gradient proportional to large errors. Both terms")
    print("     are on the same 1-5 scale, so 0.5/0.5 needs no rebalancing.)")

    # ---------------- data ----------------
    _hdr("DATA")
    csvs = os.path.join(args.data_dir, "csvs")
    auds = os.path.join(args.data_dir, "audios")
    transcripts = ensure_transcripts(
        [os.path.join(csvs, "train.csv"), os.path.join(csvs, "test.csv")],
        [os.path.join(auds, "train"), os.path.join(auds, "test")],
        cache_path=args.cache_path)

    train_df, val_df, test_df, tr_dir, te_dir = load_splits(
        args.data_dir, seed=args.seed, val_frac=args.val_frac)
    print(f"  train={len(train_df)}  val={len(val_df)}  test={len(test_df)} (unlabelled)")
    print(f"  train label bins: "
          f"{pd.Series([label_bin(v) for v in train_df['label']]).value_counts().sort_index().to_dict()}")
    print(f"  val   label bins: "
          f"{pd.Series([label_bin(v) for v in val_df['label']]).value_counts().sort_index().to_dict()}")

    fe, tok = build_processors()
    collator = Collator(fe, tok, max_text_len=256)

    train_ds = GrammarDataset(train_df, tr_dir, transcripts, is_train=True,
                              max_audio_sec=args.max_audio_sec)
    val_ds = GrammarDataset(val_df, tr_dir, transcripts, is_train=False,
                            max_audio_sec=args.max_audio_sec)

    if args.no_bucket:
        train_loader = make_dataloader(train_ds, collator, batch_size=args.batch_size,
                                       shuffle=True, num_workers=args.num_workers,
                                       seed=args.seed)
        sampler = None
        print("  train batching: plain shuffle (bucketing disabled)")
    else:
        raw = audio_lengths(train_df, tr_dir, 1e9)          # true, untruncated
        lens = [min(x, int(args.max_audio_sec * TARGET_SR)) for x in raw]
        train_loader, sampler = make_bucketed_loader(
            train_ds, collator, lens, args.batch_size, args.seed,
            num_workers=args.num_workers, shuffle=True)

        def pad_cost(batches):
            return sum(max(b) * len(b) - sum(b)
                       for b in ([lens[i] for i in bb] for bb in batches))

        pad_bucket = pad_cost(sampler._batches())
        naive = pad_cost([list(range(j, min(j + args.batch_size, len(lens))))
                          for j in range(0, len(lens), args.batch_size)])
        print(f"  train batching: LENGTH-BUCKETED, deterministic per (seed, epoch)")
        print(f"    truncated lengths: min={min(lens):,} median={int(np.median(lens)):,} "
              f"max={max(lens):,} samples")
        if naive > 0:
            print(f"    padding samples per epoch: bucketed={pad_bucket:,} vs "
                  f"csv-order={naive:,} "
                  f"({100.0 * (1 - pad_bucket / naive):.1f}% less padding)")
        else:
            shortest = min(raw) / TARGET_SR
            print(f"    padding samples per epoch: 0 (bucketed) and 0 (csv-order).")
            print(f"    At --max_audio_sec {args.max_audio_sec:g} every clip truncates to the")
            print(f"    same {lens[0]:,} samples, so no batch needs padding at all and")
            print(f"    bucketing is a NO-OP here. It only starts to matter once")
            print(f"    --max_audio_sec exceeds the shortest clip ({shortest:.2f}s).")

    # validation keeps exact original order, no shuffling, augmentation off
    val_loader = make_dataloader(val_ds, collator, batch_size=args.batch_size,
                                 shuffle=False, num_workers=0, seed=args.seed)
    print(f"  val batching  : shuffle=False, original order, is_train={val_ds.is_train}")

    # ---------------- model / optim ----------------
    _hdr("MODEL AND OPTIMIZER")
    model = GrammarScorer(d=args.d_model).to(device)
    opt, info = build_optimizer(model, lr_seq=args.lr_seq, lr_head=args.lr_head,
                                weight_decay=args.weight_decay, verbose=True)

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    sched, warmup = build_scheduler(opt, total_steps, args.warmup_ratio)
    print(f"\n  steps/epoch={steps_per_epoch}  total_steps={total_steps}  "
          f"warmup_steps={warmup} (ratio {args.warmup_ratio})")
    print(f"  schedule: linear warmup -> cosine decay, stepped once per optimizer step")
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    # ---------------- train ----------------
    _hdr("TRAINING")
    history = []
    for epoch in range(1, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        t0 = time.time()
        sums = {"total": 0.0, "l1": 0.0, "mse": 0.0, "gn": 0.0}
        nb = 0
        for bi, b in enumerate(train_loader, 1):
            opt.zero_grad(set_to_none=True)
            pred = model(b["input_values"].to(device), b["audio_attention_mask"].to(device),
                         b["input_ids"].to(device), b["text_attention_mask"].to(device))
            total, l1, mse = loss_terms(pred, b["labels"].to(device), args.w_l1, args.w_mse)
            total.backward()
            gn = torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
            opt.step()
            sched.step()                      # once per optimizer step
            sums["total"] += total.item(); sums["l1"] += l1.item()
            sums["mse"] += mse.item(); sums["gn"] += float(gn)
            nb += 1
            print(f"    epoch {epoch} step {bi:>3}/{steps_per_epoch}  "
                  f"loss={total.item():.4f} l1={l1.item():.4f} mse={mse.item():.4f} "
                  f"gnorm={float(gn):.4f} lr_seq={opt.param_groups[0]['lr']:.3e} "
                  f"lr_head={opt.param_groups[2]['lr']:.3e} "
                  f"pad={b['input_values'].shape[1]}", flush=True)

        tr = {k: v / max(1, nb) for k, v in sums.items()}
        va = evaluate(model, val_loader, args.w_l1, args.w_mse, device)
        dt = time.time() - t0
        print(f"\n  [epoch {epoch}/{args.epochs}] ({dt:.1f}s)")
        print(f"    train   total={tr['total']:.4f}  L1={tr['l1']:.4f}  "
              f"MSE={tr['mse']:.4f}  mean_grad_norm={tr['gn']:.4f}")
        print(f"    val     total={va['total']:.4f}  L1={va['l1']:.4f}  MSE={va['mse']:.4f}")
        print(f"    val     Pearson={va['pearson']:.4f}  RMSE={va['rmse']:.4f}"
              f"{'  [' + va['pearson_note'] + ']' if va['pearson_note'] else ''}")
        print(f"    val     pred range=[{va['preds'].min():.3f}, {va['preds'].max():.3f}] "
              f"std={va['preds'].std():.4f} | true range="
              f"[{va['trues'].min():.3f}, {va['trues'].max():.3f}] std={va['trues'].std():.4f}")
        history.append({"epoch": epoch, "train": tr,
                        "val": {k: va[k] for k in ("total", "l1", "mse", "pearson", "rmse")},
                        "seconds": dt})

    # ---------------- checkpoint ----------------
    _hdr("CHECKPOINT")
    sd = trainable_state_dict(model)
    ckpt = {
        "model_state_dict": sd,
        "state_dict_is_trainable_subset": True,
        "config": vars(args),
        "val_metrics": history[-1]["val"] if history else {},
        "history": history,
        "frozen_encoders": {"audio": AUDIO_ENCODER, "text": TEXT_ENCODER},
        "d_model": args.d_model,
        "torch_version": torch.__version__,
    }
    torch.save(ckpt, args.checkpoint_path)
    size_mb = os.path.getsize(args.checkpoint_path) / 1e6
    print(f"  saved {args.checkpoint_path}  ({size_mb:.1f} MB, {len(sd)} tensors)")
    print(f"  keys: {sorted(ckpt.keys())}")
    print(f"  note: model_state_dict holds the {info['trainable']:,} TRAINABLE params only;")
    print(f"        the {info['frozen']:,} frozen encoder params are reloaded by name")
    print(f"        from {AUDIO_ENCODER} / {TEXT_ENCODER} at inference.")
    print(f"  final val metrics: {ckpt['val_metrics']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
