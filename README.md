# Spoken Grammar Scoring

A PyTorch pipeline that scores the grammar of spoken English on a 1–5 scale from an audio clip
and its transcript, using two frozen pretrained encoders, trainable sequence layers, cross-modal
attention, three-way gated fusion and an MLP head. **Everything runs on CPU.**

`train.py` and `test.py` are each a **single self-contained file**. They inline every class and
function they need — audio decoding, transcript cache, splits, `Dataset`, `Collator`, worker
seeding, checkpoint conversion, the model and the optimizer builder — and import no local module.
Either can be dropped into an empty directory and run.

---

## Quickstart (CPU)

```bash
# 1. install (Python 3.10, CPU-only is fine)
pip install -r requirements.txt

# 2. train — prints parameter counts and all 4 optimizer groups, then runs
python train.py --epochs 2 --batch_size 4 --max_audio_sec 15 --num_workers 2

# 3a. evaluate on the labelled validation split (prints all metrics)
python test.py --split val --output_csv preds_val.csv

# 3b. predict on the unlabelled test split (writes preds.csv)
python test.py --split test --eval_val
```

The first run downloads `facebook/wav2vec2-base`, `bert-base-uncased` and `openai/whisper-tiny.en`,
and transcribes all 100 clips (a few minutes, once). Transcripts are cached to
`data/transcripts_cache.csv`, which is committed — later runs load it instantly and need no ASR.

Expected layout:

```
data/dataset/csvs/{train.csv,test.csv}
data/dataset/audios/{train,test}/*.wav
```

---

## Architecture

```
frozen wav2vec2-base ─┬─ softmax-weighted sum of all 13 hidden layers ─ Linear(768→d)
                      │       └─ TransformerEncoderLayer(d, 4 heads, key padding mask)
                      │              ├─ masked attention pooling ──────────────────── a
                      │              └─ frame sequence ─────────────┐
frozen bert-base ─────┴─ softmax-weighted sum of all 13 hidden layers ─ Linear(768→d)
                              └─ packed BiGRU(d → d/2 × 2 dirs)
                                     ├─ masked mean ⊕ masked max → Linear(2d→d) ───── t
                                     └─ token sequence ─(Q)─ cross-attention ──────── c
                                                               (K,V = frame sequence)
            [a, t, c] → per-source, per-dimension gate (softmax over 3) → fused → MLP → score
```

| Stage | Detail |
|---|---|
| Audio | `facebook/wav2vec2-base`, fully frozen. All 13 hidden layers combined by a learnable softmax-weighted sum (one scalar per layer). Projected to `d=256`, one `TransformerEncoderLayer` (4 heads) with `src_key_padding_mask`, then masked attention pooling → **a**. |
| Text | `bert-base-uncased`, fully frozen, same 13-layer learnable softmax sum. Projected to `d`, then a **bidirectional GRU on packed sequences** (`pack_padded_sequence` / `pad_packed_sequence`) so padded tokens influence neither direction. Masked mean ⊕ masked max → `Linear(2d→d)` → **t**. |
| Cross-modal | `MultiheadAttention(d, 4)`: queries from the text sequence, keys/values from the audio frames, `key_padding_mask` over audio. Residual + LayerNorm, masked mean pooling over valid text tokens → **c**. |
| Fusion | Gate logits per source **and per dimension** from `concat[a,t,c]`, `softmax` across the 3 sources so weights sum to 1 for every dimension, then the weighted sum. |
| Head | `Linear(d, d/2) → GELU → Dropout(0.1) → Linear(d/2, 1)`. |

**Parameters:** 203,853,952 frozen (`wav2vec2` 94,371,712 + `bert` 109,482,240) and **3,024,155
trainable** (1.46%).

### Keeping predictions inside [1, 5]

```python
score = 1.0 + 4.0 * torch.sigmoid(logit.squeeze(-1))
```

A smooth sigmoid map, **not** `torch.clamp`. `clamp` has exactly zero gradient outside its
range, so any sample that lands beyond the boundary stops producing a learning signal and can
never be pulled back — the failure is silent, because the loss still looks finite. The sigmoid
keeps a non-zero gradient everywhere while still being mathematically unable to leave `(1, 5)`.
Verified by forcing the head bias to ±60, which saturates the output to exactly `1.000000` and
`5.000000` and never escapes.

---

## Hyperparameter justifications

**Loss — `--w_l1 0.5 --w_mse 0.5`** (`loss = w_l1·L1 + w_mse·MSE`, both CLI arguments)

MSE gives smooth quadratic curvature near the target, which conditions the head well; L1 keeps
the gradient bounded for outliers. That matters here because the 54-sample training set is sharply
imbalanced — 48 of 68 labels sit in 2.0–3.0 and only 7 are ≥ 4.0 — so a single mis-scored 1.0 or
5.0 clip would otherwise dominate a pure-MSE gradient. Both terms are on the same 1–5 scale, so
an equal blend needs no rescaling. The three terms are reported separately every epoch.

**Learning rates — `--lr_seq 3e-5`, `--lr_head 1e-3`**

The sequence layers (projections, Transformer layer, BiGRU, cross-attention) read pretrained
encoder representations directly; a large step there distorts features the frozen encoders spent
their pretraining producing, so they get a conservative `3e-5`. The layer-weight scalars, fusion
gate and MLP head are randomly initialised and start from no useful prior, so they train ~33×
faster at `1e-3`. The layer-weight scalars in particular begin at `zeros` (a uniform softmax over
13 layers) and must move substantially to select useful layers.

With the weight-decay split this yields the four required groups, all printed at startup:

| group | tensors | elements | lr | weight_decay |
|---|---|---|---|---|
| `1_seq_decay` | 14 | 2,392,320 | 3e-05 | 0.01 |
| `2_seq_nodecay` | 19 | 8,192 | 3e-05 | 0.0 |
| `3_head_decay` | 3 | 622,720 | 1e-03 | 0.01 |
| `4_head_nodecay` | 5 | 923 | 1e-03 | 0.0 |

Weight decay 0.01 is applied to neither biases, LayerNorm parameters, nor the layer-weight
scalars. LayerNorms are identified **by module type**, not by name — an earlier name-based test
missed `cross_ln.weight` (named `ln`, not `norm`) and silently decayed it. `build_optimizer`
asserts the four groups sum exactly to the trainable parameter count and that no bias, LayerNorm
or layer-weight scalar appears in a decay group.

**Schedule.** Linear warmup (10% of total steps) then cosine decay, stepped once per optimizer
step. Gradients are clipped to `--max_grad_norm 1.0` and the total L2 norm is logged every step.

---

## Data integrity findings

Three problems in the shipped dataset, each found by inspection and each handled explicitly.
None are described in the assignment letter.

**(a) 25 of 100 `.wav` files are not WAV.** They are MP4/ISO-BMFF containers (`ftyp isom`) holding
**AAC** audio, renamed to `.wav`; `libsndfile` fails on every one with `Format not recognised`.
Sample rates also vary — 8 kHz, 16 kHz, 22.05 kHz, 44.1 kHz and 48 kHz — and 9 files are stereo.
**Only 12 of 100 files are already 16 kHz.** All audio I/O therefore goes through **PyAV**, which
decodes both containers and resamples to 16 kHz mono `float32` in one path. Verified: 100/100
files decode, and PyAV's resampler matches `soundfile` on a known-good WAV to an RMS ratio of
0.9999 with 0.0 ms duration drift. Ignoring this would have silently discarded 31% of the
training labels.

**(b) No transcripts exist.** The assignment requires a transcript per sample, but neither CSV has
a transcript column. Transcripts are generated once with `openai/whisper-tiny.en` on CPU and cached
to `data/transcripts_cache.csv` (committed). ASR decodes the full clip up to 60 s regardless of
`--max_audio_sec`, so reducing the audio window for CPU speed never truncates the text stream.

**(c) `audio_160` is two different recordings.** The same id appears in **both** `train.csv` and
`test.csv`, but the files differ: train is 45.06 s RIFF/PCM, test is 60.06 s MP4/AAC. Keying
transcripts by bare filename collapsed them, silently giving one clip the other's transcript —
a cross-split leak that ran without error. Transcripts are keyed **`split/filename`**, the cache
carries an explicit `split` column, and a legacy cache lacking that column is refused for any
filename present in more than one split.

### Other engineering decisions

- **Stratified 80/20 split (54 train / 14 val).** `test.csv` has no labels, so validation is
  carved from `train.csv`. Labels are **half-point** (1.0–5.0 in 0.5 steps, 9 distinct values),
  not the integers the letter describes. Binning uses `floor()`, not `round()`: `round()` sends
  1.5 to bin 2 and strands the single 1.0 sample alone. Every bin with ≥2 members contributes to
  both sides.
- **Reproducibility.** `seed_worker` plus a seeded `torch.Generator` make `--num_workers 2`
  reproducible. Verified: workers 0 and 1 draw different gain/SNR values on the *same* sample
  index, while two runs at `--seed 42` produce bit-identical `input_values` (max abs diff 0.0).
- **Augmentation** (train only): random gain in ±6 dB, then Gaussian noise at an SNR drawn from
  15–30 dB computed from post-gain RMS, guarded against zero-RMS silence. Verified by recovering
  the SNR from the residual: requested 15.375 dB, measured 15.377 dB. Off for val and test.
- **Length-bucketed training batches**, deterministic per `(seed, epoch)`. At `--max_audio_sec 60`
  this removes **85.6%** of padding; at the default 15 s every clip truncates to the same length,
  so there is no padding and bucketing is a deliberate no-op. Validation and test always use
  `shuffle=False` in exact CSV order.
- **Checkpoint is 12 MB, not 815 MB.** `model_state_dict` stores only the 3,024,155 trainable
  tensors; the frozen encoders are byte-identical to the public checkpoints and are reloaded by
  name at inference. `test.py` asserts every trainable parameter was restored and that no
  unexpected key appears.

### A known limitation we did not paper over

`facebook/wav2vec2-base` sets `feat_extract_norm='group'`: its frozen conv frontend applies
`GroupNorm(num_groups=C, num_channels=C)` over the **time** axis, so padded timesteps enter the
per-channel mean/variance of valid ones. Consequently the audio stream is **not** exactly
invariant to padding, and no downstream key padding mask can make it so. Measured: a clip scored
alone versus zero-padded in a batch differs by **6.9e-03** on the 1–5 scale. Our own masking *is*
exact — GRU outputs at padded text positions are exactly 0, attention-pool weights on padded
frames are exactly 0, and scrambling padded token ids changes the output by exactly 0.0. Length
bucketing is the mitigation; at larger `--max_audio_sec` it is what keeps this term small.

---

## Results (2 epochs, CPU, ~157 s/epoch)

| epoch | train total | train L1 | train MSE | mean grad norm | val total | val Pearson | val RMSE |
|---|---|---|---|---|---|---|---|
| 1 | 0.6500 | 0.6146 | 0.6854 | 5.0244 | 0.7032 | 0.1574 | 0.8604 |
| 2 | 0.5036 | 0.5155 | 0.4916 | 7.0651 | 0.6459 | 0.2240 | 0.8159 |

`test.py --split val` reproduces these exactly, confirming the checkpoint round-trip and that the
validation split is reconstructed identically from the stored seed.

**Read these numbers honestly.** With 54 training samples and 28 optimizer steps the head still
predicts close to the mean: validation predictions span 2.61–3.42 (std 0.23) against true labels
spanning 1.5–5.0 (std 0.83). RMSE ≈ 0.82 is roughly what predicting the constant mean achieves, so
a Pearson of 0.22 reflects a pipeline that trains correctly, **not** a model that has learned to
score grammar. 54 labelled samples is the binding constraint. The assignment's bar is a working
training pipeline with a visibly running first epoch, which this meets.

`pearson_safe` returns `0.0` with an explanatory note rather than `NaN` when either side has zero
variance — a real risk on a 14-sample validation split early in training.

---

## Outputs

`preds.csv` — `sample_id,true_score,predicted_score`, 32 rows in exact `test.csv` order.
`true_score` is blank because `test.csv` is unlabelled. `preds_val.csv` is the same format for the
labelled validation split, where `true_score` is populated.

---

## Environment notes

Two environment issues are worth knowing if you reproduce this:

1. **`transformers` 5.x disables PyTorch** when torch < 2.6, so `Wav2Vec2Model` and `BertModel`
   cannot load at all. `requirements.txt` pins `transformers==4.57.6`.
2. **`facebook/wav2vec2-base` publishes only `pytorch_model.bin`** — no safetensors — and
   transformers ≥ 4.56 refuses `torch.load` under torch < 2.6 (CVE-2025-32434). Rather than
   substitute a different checkpoint, `ensure_local_safetensors()` converts that exact checkpoint
   once with `weights_only=True` into `models/` (gitignored) and loads the converted copy
   thereafter. Same weights, same repo, no torch upgrade. On torch ≥ 2.6 this path never triggers.

Note that `pip` metadata in the development environment reported `torch 2.1.0` while the installed
runtime was `2.2.2` (a stale `dist-info`). `requirements.txt` pins the runtime version actually
tested.

---

## Repository contents

| file | purpose |
|---|---|
| `train.py` | Self-contained training script (deliverable). |
| `test.py` | Self-contained inference script (deliverable). |
| `preds.csv` / `preds_val.csv` | Predictions on test / validation. |
| `checkpoint.pt` | Trained weights (trainable subset, 12 MB). |
| `data/transcripts_cache.csv` | Whisper transcripts, keyed `split,filename,transcript`. |
| `dataset.py` / `model.py` | Development modules with their own verification suites (`python dataset.py`, `python model.py`). Not required to run the deliverables. |
| `requirements.txt` | Exact tested versions. |
| `claude_session.md` | AI assistance log (structured summary). |
| `verbatim_claude_transcript.md` | Full verbatim Claude session export. |

`data/dataset/`, `models/` and `venv/` are gitignored to keep the repository small.

---

## AI assistance

This assignment was completed with AI assistance. The assignment asks for a publicly shareable
link to the interaction session, or exported session data in this repository.

| artifact | link |
|---|---|
| **Verbatim Claude transcript** (full exported session) | [verbatim_claude_transcript.md](./verbatim_claude_transcript.md) |
| Structured summary of that session | [claude_session.md](./claude_session.md) |
| Gemini planning session | `<ADD GEMINI PLANNING LINK HERE>` |

`claude_session.md` is a written summary organised around the defects that verification caught;
`verbatim_claude_transcript.md` is the raw transcript it summarises.
