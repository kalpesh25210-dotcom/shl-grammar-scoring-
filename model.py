"""
model.py - Dual-encoder grammar scorer for the SHL assignment.

  frozen wav2vec2-base --+-> layer-weighted sum -> proj -> TransformerEncoder -> attn-pool -> a
                         |                                        |
                         |                                   frame_seq ----+
  frozen bert-base ------+-> layer-weighted sum -> proj -> BiGRU -> mean|max -> proj -> t
                                                            |                          |
                                                        token_seq --(Q)--> cross-attn --+--> c
                                                                       (K,V = frame_seq)

  [a, t, c] -> per-source/per-dim gate (softmax over 3 sources) -> fused -> MLP -> 1 + 4*sigmoid
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

AUDIO_ENCODER = "facebook/wav2vec2-base"
TEXT_ENCODER = "bert-base-uncased"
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


# ==========================================================================
# verification
# ==========================================================================
def _hdr(t):
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


def _build_real_batch(args):
    """Two REAL samples of different audio length -> genuine padding."""
    import pandas as pd
    from dataset import (Collator, GrammarDataset, build_processors,
                         ensure_transcripts)

    csvs = os.path.join(args.data_root, "dataset", "csvs")
    auds = os.path.join(args.data_root, "dataset", "audios")
    tr_dir = os.path.join(auds, "train")

    transcripts = ensure_transcripts(
        [os.path.join(csvs, "train.csv"), os.path.join(csvs, "test.csv")],
        [tr_dir, os.path.join(auds, "test")],
        cache_path=os.path.join(args.data_root, "transcripts_cache.csv"),
        verbose=False)

    full = pd.read_csv(os.path.join(csvs, "train.csv"))
    # audio_117 is the shortest clip in train (23.78 s); pair it with a 60 s clip
    picks = ["audio_117", "audio_305"]
    df = full[full["filename"].isin(picks)].copy()
    df["__o"] = df["filename"].map({p: i for i, p in enumerate(picks)})
    df = df.sort_values("__o").drop(columns="__o").reset_index(drop=True)

    ds = GrammarDataset(df, tr_dir, transcripts, is_train=False,
                        max_audio_sec=args.max_audio_sec)
    fe, tok = build_processors()
    batch = Collator(fe, tok, 256)([ds[0], ds[1]])
    return batch


def main():
    ap = argparse.ArgumentParser("model.py verification")
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--max_audio_sec", type=float, default=30.0)
    ap.add_argument("--lr_seq", type=float, default=3e-5)
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    print(f"torch {torch.__version__} | threads={torch.get_num_threads()} | "
          f"cuda={torch.cuda.is_available()}")
    print(f"args: {vars(args)}")
    results = {}

    _hdr("REAL VARIABLE-LENGTH BATCH FROM dataset.py")
    batch = _build_real_batch(args)
    iv, am = batch["input_values"], batch["audio_attention_mask"]
    ii, tm = batch["input_ids"], batch["text_attention_mask"]
    print(f"  sample_ids          : {batch['sample_ids']}")
    print(f"  input_values        : {tuple(iv.shape)}")
    print(f"  audio valid lengths : {am.sum(1).tolist()} "
          f"(=> {am.sum(1)[0].item()/16000:.2f}s and {am.sum(1)[1].item()/16000:.2f}s)")
    print(f"  audio padding on row: {[i for i in range(len(am)) if am[i].sum() < am.shape[1]]}")
    print(f"  input_ids           : {tuple(ii.shape)}  text valid lengths {tm.sum(1).tolist()}")
    print(f"  labels              : {batch['labels'].tolist()}")
    assert (am.sum(1) != am.shape[1]).any(), "need genuine audio padding"
    assert (tm.sum(1) != tm.shape[1]).any(), "need genuine text padding"

    _hdr("MODEL CONSTRUCTION")
    model = GrammarScorer(d=args.d).eval()
    print(f"  d={model.d}  audio_layer_weights={tuple(model.audio_layer_weights.shape)}  "
          f"text_layer_weights={tuple(model.text_layer_weights.shape)}")
    print(f"  wav2vec2 hidden={model.wav2vec2.config.hidden_size} "
          f"layers={model.wav2vec2.config.num_hidden_layers}  |  "
          f"bert hidden={model.bert.config.hidden_size} "
          f"layers={model.bert.config.num_hidden_layers}")

    # ---------------- (a) counts + optimizer partition ----------------
    _hdr("(a) PARAMETER COUNTS AND 4-GROUP PARTITION")
    opt, info = build_optimizer(model, lr_seq=args.lr_seq, lr_head=args.lr_head,
                                weight_decay=args.weight_decay, verbose=True)
    w2v_frozen = sum(p.numel() for p in model.wav2vec2.parameters())
    bert_frozen = sum(p.numel() for p in model.bert.parameters())
    w2v_any_train = any(p.requires_grad for p in model.wav2vec2.parameters())
    bert_any_train = any(p.requires_grad for p in model.bert.parameters())
    print(f"\n  wav2vec2 params {w2v_frozen:,} - any requires_grad? {w2v_any_train}")
    print(f"  bert     params {bert_frozen:,} - any requires_grad? {bert_any_train}")
    print(f"  frozen total {info['frozen']:,} == w2v+bert {w2v_frozen + bert_frozen:,}: "
          f"{info['frozen'] == w2v_frozen + bert_frozen}")
    print(f"  optimizer param_groups: {len(opt.param_groups)}")
    print(f"  group lrs : {[g['lr'] for g in opt.param_groups]}")
    print(f"  group wds : {[g['weight_decay'] for g in opt.param_groups]}")
    results["a"] = (len(opt.param_groups) == 4 and not w2v_any_train
                    and not bert_any_train
                    and info["frozen"] == w2v_frozen + bert_frozen)

    # ---------------- (b) output range ----------------
    _hdr("(b) OUTPUT RANGE AND FINITENESS")
    with torch.no_grad():
        out = model(iv, am, ii, tm, return_internals=True)
    score = out["score"]
    print(f"  scores        : {score.tolist()}")
    print(f"  shape {tuple(score.shape)}  dtype {score.dtype}  finite {torch.isfinite(score).all().item()}")
    print(f"  strictly inside (1,5): {(score > 1.0).all().item() and (score < 5.0).all().item()}")
    # push the head hard in both directions to prove the bound is structural
    with torch.no_grad():
        for sign, tag in ((+60.0, "+60"), (-60.0, "-60")):
            saved = model.scoring_head[-1].bias.clone()
            model.scoring_head[-1].bias.fill_(sign)
            s = model(iv, am, ii, tm)
            print(f"  head bias forced to {tag:>3}: scores={[f'{v:.6f}' for v in s.tolist()]} "
                  f"-> in [1,5]: {bool((s >= 1.0).all() and (s <= 5.0).all())}")
            model.scoring_head[-1].bias.copy_(saved)
    g = out["gates"]
    print(f"\n  gate tensor {tuple(g.shape)} (B,3,d); sum over 3 sources per dim: "
          f"min={g.sum(1).min().item():.6f} max={g.sum(1).max().item():.6f} "
          f"(all 1.0: {torch.allclose(g.sum(1), torch.ones_like(g.sum(1)), atol=1e-6)})")
    print(f"  mean gate weight per source [a,t,c]: "
          f"{[round(v, 4) for v in g.mean(dim=(0, 2)).tolist()]}")
    results["b"] = bool(torch.isfinite(score).all() and (score > 1).all() and (score < 5).all()
                        and torch.allclose(g.sum(1), torch.ones_like(g.sum(1)), atol=1e-6))

    # ---------------- (c) gradients ----------------
    _hdr("(c) GRADIENT FLOW: FROZEN=None, TRAINABLE=finite and non-zero")
    model.zero_grad(set_to_none=True)
    score = model(iv, am, ii, tm)
    loss = ((score - batch["labels"]) ** 2).mean()
    loss.backward()
    print(f"  dummy MSE loss = {loss.item():.6f}")

    frozen_bad = [n for n, p in model.named_parameters()
                  if not p.requires_grad and p.grad is not None]
    print(f"  frozen params with a grad (want 0): {len(frozen_bad)} {frozen_bad[:5]}")

    rows, zero, nonfinite = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            zero.append((n, "grad is None"))
            continue
        gn = p.grad.norm().item()
        if not np.isfinite(gn):
            nonfinite.append((n, gn))
        if gn == 0.0:
            zero.append((n, 0.0))
        rows.append((n, tuple(p.shape), gn))
    print(f"\n  {'parameter':<44}{'shape':<18}grad L2")
    for n, sh, gn in rows:
        print(f"  {n:<44}{str(sh):<18}{gn:.6e}")
    print(f"\n  trainable tensors: {len(rows)}")
    print(f"  zero / missing gradients : {len(zero)} {zero[:5]}")
    print(f"  non-finite gradients     : {len(nonfinite)} {nonfinite[:5]}")
    for key in ("audio_layer_weights", "text_layer_weights"):
        gp = dict(model.named_parameters())[key].grad
        print(f"  {key}: grad L2={gp.norm().item():.6e}  "
              f"non-zero entries {int((gp != 0).sum())}/{gp.numel()}")
    results["c"] = (len(frozen_bad) == 0 and len(zero) == 0 and len(nonfinite) == 0)

    # ---------------- (d) masking invariance ----------------
    _hdr("(d) MASKING INVARIANCE")
    model.zero_grad(set_to_none=True)
    torch.manual_seed(0)
    with torch.no_grad():
        ref = model(iv, am, ii, tm, return_internals=True)

        # -- internal masking is exact --
        gru_pad = ref["text_seq"][tm == 0]
        pool_pad = ref["attn_pool_weights"][ref["frame_mask"] == 0]
        cross_pad = ref["cross_attn_weights"][:, :, ref["frame_mask"][0] == 0] \
            if (ref["frame_mask"][0] == 0).any() else torch.zeros(1)
        print("  internal mask checks (these isolate OUR masking logic):")
        print(f"    GRU output at padded text positions is exactly 0 : "
              f"{bool((gru_pad == 0).all())} (max abs {gru_pad.abs().max().item():.3e})")
        print(f"    attn-pool weight on padded frames is exactly 0   : "
              f"{bool((pool_pad == 0).all())} (max {pool_pad.max().item():.3e})")
        print(f"    attn-pool weights sum to 1 over valid frames     : "
              f"{torch.allclose(ref['attn_pool_weights'].sum(1), torch.ones(2), atol=1e-5)}")

        # -- text: scramble padded token ids --
        ii2 = ii.clone()
        pad_pos = (tm == 0)
        ii2[pad_pos] = torch.randint(999, 29000, (int(pad_pos.sum()),))
        s_text = model(iv, am, ii2, tm)
        d_text = (s_text - ref["score"]).abs().max().item()
        print(f"\n  TEXT: scrambled {int(pad_pos.sum())} padded token ids")
        print(f"    max |delta score| = {d_text:.3e}  -> exactly invariant: {d_text == 0.0}")

        # -- audio: scramble padded samples --
        iv2 = iv.clone()
        apad = (am == 0)
        iv2[apad] = torch.randn(int(apad.sum())) * 5.0
        s_aud = model(iv2, am, ii, tm)
        d_aud = (s_aud - ref["score"]).abs().max().item()
        pad_rows = [i for i in range(am.shape[0]) if int(am[i].sum()) < am.shape[1]]
        pr = pad_rows[0]                       # the row that ACTUALLY has padding
        print(f"\n  AUDIO: scrambled {int(apad.sum()):,} padded samples "
              f"(padded row(s) = {pad_rows}; all other rows are full length)")
        print(f"    scores ref      = {[f'{v:.6f}' for v in ref['score'].tolist()]}")
        print(f"    scores scrambled= {[f'{v:.6f}' for v in s_aud.tolist()]}")
        print(f"    max |delta score| = {d_aud:.3e}  -> exactly invariant: {d_aud == 0.0}")

        # is the leak ours, or the frozen frontend's?
        f1 = model.wav2vec2(iv, attention_mask=am).last_hidden_state
        f2 = model.wav2vec2(iv2, attention_mask=am).last_hidden_state
        fm = model.wav2vec2._get_feature_vector_attention_mask(f1.shape[1], am).bool()
        leak = (f1 - f2).abs()[fm].max().item()
        print(f"\n    frozen wav2vec2 features on VALID frames differ by {leak:.3e}")
        print(f"      -> the difference enters before our code: "
              f"{leak > 0}")
        print(f"      cause: {AUDIO_ENCODER} uses feat_extract_norm="
              f"'{model.wav2vec2.config.feat_extract_norm}'; its first conv block applies "
              f"GroupNorm(num_groups=C, num_channels=C) over the TIME axis, so padded "
              f"timesteps enter the per-channel mean/var of valid ones.")

        # Practical magnitude. In real batches the padding is always ZERO
        # (the feature extractor pads with 0.0), so the question that matters
        # is: does the SAME clip score differently alone vs zero-padded in a
        # batch? Measured on the row that is actually padded.
        n_valid = int(am[pr].sum())
        s_alone = model(iv[pr:pr + 1, :n_valid], am[pr:pr + 1, :n_valid],
                        ii[pr:pr + 1], tm[pr:pr + 1])
        in_batch = ref["score"][pr].item()
        print(f"\n    zero-padding effect, measured on padded row {pr} "
              f"({batch['sample_ids'][pr]}, {n_valid/16000:.2f}s of {am.shape[1]/16000:.2f}s):")
        print(f"      scored ALONE (no padding)      : {s_alone.item():.6f}")
        print(f"      scored INSIDE the padded batch : {in_batch:.6f}")
        print(f"      difference                     : "
              f"{abs(s_alone.item() - in_batch):.3e} on a 1-5 scale")
        # control: an unpadded row must be unaffected by batching
        up = [i for i in range(am.shape[0]) if i not in pad_rows]
        if up:
            u = up[0]
            s_u = model(iv[u:u + 1], am[u:u + 1], ii[u:u + 1], tm[u:u + 1])
            print(f"    control: unpadded row {u} alone={s_u.item():.6f} "
                  f"in-batch={ref['score'][u].item():.6f} "
                  f"delta={abs(s_u.item() - ref['score'][u].item()):.3e}")

    results["d_text_exact"] = (d_text == 0.0)
    results["d_internal_masks"] = bool((gru_pad == 0).all() and (pool_pad == 0).all())
    results["d_audio_exact"] = (d_aud == 0.0)

    # ---------------- optimizer step smoke test ----------------
    _hdr("OPTIMIZER STEP SMOKE TEST")
    model.zero_grad(set_to_none=True)
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    loss = ((model(iv, am, ii, tm) - batch["labels"]) ** 2).mean()
    loss.backward()
    gnorm = torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], 5.0)
    opt.step()
    moved = sum(1 for n, p in model.named_parameters()
                if p.requires_grad and not torch.equal(p.detach(), before[n]))
    frozen_moved = sum(1 for n, p in model.named_parameters()
                       if not p.requires_grad and n in before)
    print(f"  loss={loss.item():.6f}  grad_norm={gnorm:.6f}")
    print(f"  trainable tensors updated by opt.step(): {moved}/{len(before)}")
    print(f"  frozen tensors touched: {frozen_moved}")
    results["step"] = (moved == len(before))

    # ---------------- summary ----------------
    _hdr("SUMMARY")
    labels = {
        "a": "(a) param counts + 4-group partition",
        "b": "(b) scores strictly in (1,5), gates sum to 1",
        "c": "(c) frozen grads None / trainable grads finite & non-zero",
        "d_internal_masks": "(d) our masking exact (GRU + attn-pool)",
        "d_text_exact": "(d) text padded-token invariance EXACT",
        "d_audio_exact": "(d) audio padded-sample invariance EXACT",
        "step": "optimizer step updates every trainable tensor",
    }
    for k, lab in labels.items():
        print(f"  {'PASS' if results[k] else 'FAIL'}  {lab}")
    hard = [k for k in results if k != "d_audio_exact"]
    ok = all(results[k] for k in hard)
    print(f"\n  OVERALL (excluding the wav2vec2-base frontend caveat): "
          f"{'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED'}")
    if not results["d_audio_exact"]:
        print("  NOTE: audio padded-sample invariance is NOT exact and cannot be,")
        print("        given facebook/wav2vec2-base. See the explanation above.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
