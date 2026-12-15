# Detection results — checkpoints UNAVAILABLE (not re-verifiable from disk)

Split out of `../README.md` 2026-12-15 — detection results whose learned weights are **not on disk**. (Temporal-refinement
moved BACK to the README: its per-fold detector/camera ckpts exist in `checkpoints/cvfolds{,_day}/`.) Below: the
belief-codec / channel-coding studies (codec VAE + JSCC weights not saved).

---

## Belief codec + channel studies (stage 7)

```bash
python window.py codec win_8825-9175        # compression: explicit fp32/int8/2B vs VAE latents
python window.py codec win_8825-9175 jscc   # digital bit-flip channel (BSC) ablation
python window.py codec win_8825-9175 qam    # fixed 16-QAM modulation, coding varies (clean ablation)
python window.py codec win_8825-9175 awgn   # analog DeepJSCC vs QAM at matched power/uses
```

Headlines: a transmissible belief costs **16 bits** (2-byte explicit x,y matches fp32); learned
codes earn their place as **channel codes, not compressors** — noise-trained latents stay flat
where explicit+Hamming cliffs (BSC p=0.15: 0.77 vs 0.63; QAM −10 dB: 0.69 vs 0.15), and the
attribution is noise-in-the-training-loop, not learning per se.

### Reviewer responses (stage 7)

New diagnostics (`window.py codec all diag` = route-split + random-input + reconstruction error;
`window.py codec all gtmem` = GT-in-memory upper bound). Everything below is on **eval routes**
— the codec is trained on 8 windows and tested on 4 it never saw (previously every channel codec was
trained *and* tested on the same window, i.e. **no eval split at all** — the reviewer's
"split by route not frame", now fixed).

**1 · Does the decoder ignore its input? (random-input control).** Eval position reconstruction
error, metres (p50 / p90):

| source | +10 dB | −10 dB |
|---|---|---|
| analog-JSCC (real code) | **2.58 / 6.60** | 9.09 / 19.18 |
| random-input code | 12.86 / 23.95 | 11.41 / 21.29 |
| mean-predictor (ignores input) | 9.92 / 19.28 | 9.92 / 19.28 |

At usable SNR the real code (2.58 m) beats a random code (12.86 m) and the mean-predictor (9.92 m) →
the decoder **does** use its input. At −10 dB the real code (9.09 m) collapses to ≈ the mean-predictor
(9.92 m): the channel has destroyed the code and the decoder falls back to the prior mean. So the
**flat ~0.69 recall at −10 dB is mean-fallback, not reconstruction**, made invisible by a saturated
recall metric. (Reviewer's suspicion: correct for the −10 dB regime.)

*How to read it.* Error = round-trip distance `(x,y)─encode▶z─AWGN▶decode▶(x',y')`, `‖(x,y)−(x',y')‖` in m
(p50/p90 over eval). The **mean-predictor** ignores the code and always outputs μ=`Xtr.mean(0)`, so its 9.92 m
is SNR-independent — the floor for carrying no information. The two low-SNR rows straddle it: **random-input is
worse than μ** (12.86 > 9.92) — the decoder maps OOD noise to an arbitrary point, so it isn't dead (true collapse
would give ≈μ); **the real code at −10 dB equals μ** (9.09 ≈ 9.92) — trained with −12…15 dB noise, it hedges to
the prior once the channel swamps the 4-symbol code. Net: the pipe works with signal (2.58 m @ +10 dB); the flat
−10 dB recall is honest mean-fallback, not a robust low-SNR code.

**2 · Blind precision/AP (not just recall), with a region-match fix.** Blind-zone AP/P are now reported
alongside recall, and predictions are clipped to the same `RMAX_EVAL=30 m` region the GT uses: an emission
that has receded past the eval range has no GT to match and was being charged as a false positive
(region-mismatch bug — blind/world preds were scored over "outside cam cone at *any* range" while GT was
capped at 30 m; now fixed). Eval, pooled over 4 routes:

| eval routes | blind-AP |
|---|---|
| uncompressed (fp32) | 0.49 |
| analog-JSCC @ −10 dB | 0.02 |
| **GT-in-memory (upper bound)** | **0.97** |

AP is threshold-free, so it's the headline here; the full precision/recall behaviour of all three rows is
in the figure **`pr_blindzone.png`** (the dot on each curve is raw P at the emit gate, decayed score ≥
`EMIT`=0.25, i.e. the curve's right-hand end; AP is the area under the curve). The region fix mattered
only for **GT-in-memory** (dense GT written every frame → many entries recede past 30 m): blind-P
0.14→0.19, AP 0.96→0.98, ghosts 6.1→4.3 (~30 % of its "FP" were out-of-range artifact); the
detector/codec rows were unaffected (emissions already in-range).

But even fixed, **blind precision stays 0.04 (detectors) / 0.19 (GT)** — the bank floods the blind zone
with *in-range* stale beliefs (objects that moved/left, kept alive ~`TAU_S`=30 s with no blind-zone
negative evidence, plus odometry-jitter duplicates). Blind recall ≫ blind precision everywhere; on
`win_8825-9175` blind-AP also degrades monotonically with noise (0.25 → 0.12 → 0.07 → 0.04 → 0.02 at SNR
10 → −5 dB) where recall barely moves. **Report AP/P, not recall** — and blind *precision* is a genuine
mechanism weakness (retention/decay), separate from recall/AP. On unseen routes the codec at −10 dB also
generalises far worse than the single-window numbers implied (recall 0.82 → 0.41, AP 0.49 → 0.02).

**3 · "Explicit – 2 bytes" & VAE vs AE.** The 2-byte explicit entry is **per entry**, carrying only x,y
(2 of the 8 fields, one `uint8` each = 16 bits); the other six fields are dropped and reconstructed as
defaults. (The compression table's `explicit-int8` is a different baseline = 8 bytes = all fields.) The
**compression** latents (latent-8/4/2) are a **true VAE** — `mu`/`logvar`, reparameterisation, KL
(β=0.02). The **noise-trained channel codes** (classes `JSCC`/`AJSCC`, the 0.69-type results) are
**deterministic autoencoders with the channel in the training loop — not VAEs.**

**4 · Decoded vs A's uncompressed memory.** A's uncompressed memory (pass-through) is the `uncompressed
(fp32)` row above (eval BLIND 0.82 / AP 0.49). Decoded entries diverge from it by ~2.6 m at +10 dB
and ~9 m at −10 dB, dropping eval BLIND to 0.41 / AP 0.02 — compression is **not free** on unseen
routes under channel noise.

**5 · Labels vs compression vs channel — the full grid** (`window.py codec all prcurve` →
`pr_blindzone.png`, `pr_snrsweep.png`). Two write-sources × {uncompressed, codec with **no channel noise**,
codec at an SNR sweep}, eval routes, blind-AP (COCO 101-point; all-point matches to ±0.01):

| source | uncompressed | codec clean | codec @ +10 dB | codec @ 0 dB | codec @ −10 dB |
|---|---|---|---|---|---|
| real detection | 0.49 | 0.49 | 0.18 | 0.05 | 0.02 |
| GT (perfect labels) | 0.97 | 0.71 | 0.27 | 0.06 | 0.02 |

Three separable effects: **down a column** = labels; **uncompressed → clean** = pure compression;
**clean → −10 dB** = channel.

- **Labels (uncompressed):** writing GT lifts blind-AP **0.49 → 0.97** (recall 0.82 → 0.98, ghosts 22 → 4).
  The mechanism recalls the blind zone near-perfectly given clean inputs, so the gap is detector/label
  quality → **continued labelling is worth it.**
- **Pure compression is cheap:** **free for the real detector** (0.49 → 0.49 — the codec's quantization sits
  below the detector's own noise floor) and **modest for GT** (0.97 → 0.71). As a *compressor* the 4-symbol
  code is fine; with near-lossless transport (e.g. the explicit 2-byte x,y, ~0.12 m) you'd sit on the
  uncompressed ceilings.
- **The channel is the dominant degradation:** even **+10 dB** AWGN roughly halves it (real 0.49 → 0.18,
  GT 0.71 → 0.27), and by −10 dB both flatten to **0.02**. So the learned code's real limitation is
  **channel robustness, not compression** — it earns its keep as a channel code only relative to
  explicit+FEC; in absolute terms any real channel noise crushes it.

Ordering of what limits blind-zone recall: **labels** (the uncompressed ceiling) → **channel** (dominant
once transmitted) → **compression** (minor; free for the deployed real detector).

*(Correction history: an earlier note said "compression is cheap at usable SNR" (wrong — it ignored the
match radius), then "compression dominates, caps at 0.27 at +10 dB" (also wrong — that read the
channel-degraded +10 dB reconstruction and mis-attributed channel loss to compression). The clean-channel
column disentangles them: pure compression is cheap; the channel is what collapses it.)*

The one thing GT-in-memory does *not* fix is blind **precision** — 0.19 even with perfect uncompressed
writes — a retention/decay property of the mechanism (blind-zone negative evidence / shorter `TAU_S` /
dedup), not labels or the codec.

---

