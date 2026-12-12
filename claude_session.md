# AI Assistance Log

The assignment permits the use of AI tools and asks for either a publicly shareable link to the
interaction session or exported session data in this repository.

The primary artifacts are:

| artifact | link |
|---|---|
| **Verbatim Claude transcript** (full exported session) | [verbatim_claude_transcript.md](./verbatim_claude_transcript.md) |
| Gemini planning session | `<ADD GEMINI PLANNING LINK HERE>` |

> **ACTION REQUIRED BEFORE SUBMISSION**
> 1. Export the raw Claude session into `verbatim_claude_transcript.md` at the repository root
>    (the file currently in place is a placeholder, not the real export).
> 2. Replace `<ADD GEMINI PLANNING LINK HERE>` above with the shareable Gemini planning link,
>    or delete that row if no Gemini session was used.
>
> The sections below are a structured summary of the Claude session, written at the end of it.
> They are accurate as to what was done and what was found, but they are a summary — **not** the
> verbatim transcript. The export linked above is the primary artifact the assignment asks for.

**Tool used:** Claude (Claude Code), CPU-only Windows environment, Python 3.10.20.

---

## How the tool was used

The work was driven as a sequence of scoped instructions — inspect the data, then build the data
pipeline, then the model, then the training and inference scripts, then audit. Every stage ended
with a verification script whose output was read before moving on. The assignment states that
"code that looks right and runs can still be wrong," so the working rule throughout was that a
check only counts if it can fail, and that a check which merely *runs* proves nothing.

That rule caught several defects that a passing run would have hidden. They are listed below
because the process of finding them is more informative than the final code.

---

## Stage 1 — Data inspection

Wrote a throwaway inspection script over `data/` and the assignment PDF. It contradicted the
letter in several places:

- The letter says ~100 samples with integer scores 1–5. Reality: 68 labelled train rows, 32
  **unlabelled** test rows, and labels are **half-point** (1.0–5.0 in 0.5 steps, 9 distinct
  values), not integers.
- The letter says mono 16 kHz WAV, up to 60 s. Reality: only 12 of 100 files are 16 kHz
  (8 kHz–48 kHz observed), 9 are stereo, and some clips exceed 60 s.
- **25 of the 100 `.wav` files are MP4/ISO-BMFF containers holding AAC**, renamed to `.wav`.
  `soundfile` fails on all of them.
- No transcripts exist anywhere, although the model requires a text stream.
- No validation split exists.

**Verification that mattered:** the MP4 files were identified by reading magic bytes
(`ftyp isom`), not by trusting the extension.

## Stage 2 — Environment repair

`transformers` 5.20.2 was disabling PyTorch entirely (`is_torch_available() → False`), so no model
could load. Downgraded to `transformers==4.57.6` and installed PyAV. Verified by building both
encoders and running a real CPU forward pass, and by decoding all 100 files to 16 kHz mono float32
(100/100, zero failures).

**Verification that mattered:** rather than trust PyAV's resampler, compared it against
`soundfile` on a known-good WAV — RMS ratio 0.9999, 0.0 ms duration drift.

## Stage 3 — `dataset.py`

Custom `Dataset` reading each wav on demand through PyAV, truncation, train-only augmentation
(±6 dB gain then Gaussian noise at 15–30 dB SNR), Whisper transcript cache, stratified split,
and Windows-safe worker seeding.

**Bug found by verification — cross-split data leak.** The first run produced 99 transcripts for
100 rows. Cause: **`audio_160` appears in both `train.csv` and `test.csv` as two different
recordings** (45.06 s RIFF/PCM vs 60.06 s MP4/AAC). Keying transcripts by bare filename collapsed
them, silently handing one clip the other's transcript. The pipeline ran fine and would have
trained on a mislabelled pairing. Fixed by keying `split/filename`, adding a `split` column to the
cache, and refusing a legacy cache for any filename present in more than one split.

Other checks: augmentation parameters were recovered *from the waveform* rather than merely
asserted present — requested SNR 15.375 dB, measured from the residual 15.377 dB. Worker
independence was shown by forcing the *same* sample index onto both workers.

## Stage 4 — `model.py`

Dual-encoder model with layer-weighted sums, Transformer encoder, packed BiGRU, cross-modal
attention, three-way gated fusion, sigmoid output bounding, and the 4-group AdamW builder.

**Bug found by verification — weight decay on a LayerNorm.** The no-decay test looked for the
substring `"norm"` in the parameter name. The cross-attention LayerNorm is named `cross_ln`, so
`cross_ln.weight` was routed into the **decay** group, which the assignment forbids. The partition
assert still passed; only reading the printed group membership caught it. Fixed by detecting
LayerNorm **by module type**, plus a new assert that no bias, LayerNorm or layer-weight scalar can
appear in a decay group.

**Bug found in the verification itself.** The padding-invariance check compared the *unpadded* row
and reported a reassuring `4.8e-07` that measured nothing. Corrected to select the padded row
dynamically, which revealed the real number.

**Limitation surfaced rather than hidden.** Audio padded-sample invariance is **not** exact.
Traced to the frozen encoder: `facebook/wav2vec2-base` uses `feat_extract_norm='group'`, whose
conv frontend normalises over the time axis, so padded timesteps enter the statistics of valid
ones. Confirmed by probing the frozen encoder directly — its features on *valid* frames already
differ before any of our layers run. Reported with the measured magnitude (6.9e-03 on the 1–5
scale) instead of loosening a tolerance until the check went green.

**Design consequence:** the attention-pool scorer uses `bias=False`, because softmax is invariant
to a constant added to every logit, so that bias has a structurally zero gradient.

**Loading blocker:** `facebook/wav2vec2-base` ships only `pytorch_model.bin`, which transformers
refuses under torch < 2.6. Rather than silently substitute a different checkpoint, that exact
checkpoint is converted to safetensors once with `weights_only=True`.

## Stage 5 — `train.py` and `test.py`

Both are standalone single files. To guarantee they contain exactly the already-verified code
rather than a hand-retyped copy, they were assembled by **programmatically extracting** the
verified bodies of `dataset.py` and `model.py`, with an AST assert rejecting any local import.
Standalone-ness was then proven by copying both into an empty directory and running them there.

**Misleading output found and fixed.** The length-bucketing report printed "100.0% less padding"
from a 0 ÷ 0 ratio. At `--max_audio_sec 15` every clip truncates to the same length, so there is
no padding at all and bucketing is a no-op. Replaced with an explicit explanation plus a measured
table: bucketing removes 0% of padding at 30 s, 26.5% at 45 s and 85.6% at 60 s.

## Stage 6 — Final audit

A 52-check audit script compared `train.py`, `test.py`, `preds.csv` and `.gitignore` against every
requirement in the PDF, verifying `train.py`'s required output against the **captured run log**
rather than against the source. All 52 checks pass.

The one initial failure was a tolerance error in the audit itself: validation Pearson recomputed
from `preds.csv` differed from the checkpoint by `3.45e-08`. That is below float32 epsilon and is
purely the CSV's 7-significant-figure round-trip. The delta was measured and explained before the
tolerance was adjusted, rather than the tolerance being loosened until the check passed.

---

## Summary of defects caught by verification

| # | Defect | Would it have failed loudly? |
|---|---|---|
| 1 | `audio_160` cross-split transcript leak | No — ran clean, wrong data |
| 2 | Weight decay applied to `cross_ln.weight` | No — assert still passed |
| 3 | Invariance check measured the wrong row | No — reported a passing number |
| 4 | "100.0% less padding" from a 0 ÷ 0 ratio | No — looked like a win |
| 5 | Audit Pearson tolerance too tight | Yes — but the cause was measured, not assumed |

Items 1–4 all produced output that looked correct. That is the specific risk the assignment calls
out, and it is why each stage ends with a check designed to be capable of failing.

## What was not delegated

The architecture was specified by the assignment; the AI implemented it. Every reported number in
the README comes from an actual run captured in this repository, not from an estimate. Where a
requirement could not be met exactly — audio padding invariance under `wav2vec2-base` — it is
documented as a limitation with its measured magnitude rather than worked around silently.
