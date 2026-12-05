# Results

Every number here comes from a file under [`results/`](results/). All scores are against the unquantised
[`Amazon-FMR/Ergo-mxfp8`](https://huggingface.co/Amazon-FMR/Ergo-mxfp8) release (revision `b6194d88`) on the 27
held-out chat conversations of
[`azul-labs/ergo-eval-traces`](https://huggingface.co/datasets/azul-labs/ergo-eval-traces): 75,880 tokens, 75,853
scored next-token predictions. The reference model scored against itself through the same pipeline gives KL exactly
0 (`results/whole-model/control-nothing-quantised.json`), so there is no noise floor to subtract.

- **Mean KL**: KL divergence of the quant's next-token distribution from the reference's, averaged over positions.
- **Top-1 agreement**: how often the quant's most likely next token is the reference's.
- **Tier names**: `u3d2` means 3 bits on each routed expert's up matrix and 2 on its down matrix.

## The whole model at 2.5 bpw

Plan ([`plan.json`](plan.json)): routed experts at `u2d3` in layers 1 to 31 and `u3d2` in layers 32 to 63;
attention, the dense layer 0 and the shared experts at 6 bits; embeddings and output head untouched.

| | Reference | 2.5 bpw |
|---|---|---|
| Perplexity | 2.702 | 2.819 (+4.3%) |
| Top-1 accuracy | 77.99% | 76.89% |
| Top-1 agreement with the reference | 100% | 89.84% |
| Mean KL | 0 | 0.218 |
| Median KL | 0 | 0.0086 |
| 99th percentile KL | 0 | 3.88 |

The damage is concentrated. 5.8% of positions have KL above 1.0 and carry 72% of the total; 19.6% have KL above 0.1
and carry 95%. The first 256 tokens of a conversation are hit hardest (mean KL 0.49, against 0.14 to 0.24 later).
The final hidden state differs from the reference's by 23% (median over positions).

Source: `results/whole-model/all-64-layers.json` and `all-64-layers_per_token.npy`.

## Where the damage comes from

The same score with only 16 consecutive layers quantised and the other 48 left as the reference:

| Layers quantised | Mean KL | Top-1 agreement | Perplexity |
|---|---|---|---|
| 0 to 15 | 0.085 | 94.4% | 2.743 |
| 16 to 31 | 0.143 | 92.3% | 2.748 |
| 32 to 47 | 0.111 | 93.1% | 2.741 |
| 48 to 63 | 0.041 | 96.0% | 2.699 |
| all 64 | 0.218 | 89.8% | 2.819 |

The middle half of the model costs the most and the last quarter the least. The four parts sum to 0.38, well above
the 0.218 of the whole model: the damage overlaps and does not add up. A single layer shows the same thing: layer 32
alone costs 0.030, and the 16 layers around it cost 0.111 together.

Source: `results/whole-model/only-layers-*.json`.

## What moves the score, and what does not

Each test changes one thing on layer 32 (or the layers right after it) and scores the whole model with only those
layers quantised.

| Change | Mean KL | Top-1 agreement |
|---|---|---|
| Layer 32 at `u3d2`, as converted | 0.0302 | 96.5% |
| One more bit on down (`u3d3`) | 0.0222 | 97.2% |
| `u3d3` with heavier damping (`sigma_reg` 1.0 instead of 0.025) | 0.0212 | 97.3% |
| One more bit on up as well (`u4d3`, `sigma_reg` 1.0) | 0.0174 | 97.6% |
| `u3d2` calibrated on half the tokens (160,736) | 0.0289 | 96.6% |
| `u3d2` calibrated on a quarter of the tokens (91,336) | 0.0297 | 96.4% |

| Layers 32 to 35 at `u3d2` | Hidden-state error after layer 35 | Mean KL |
|---|---|---|
| Each layer calibrated on the reference model's stream (as converted) | 7.44% | 0.0575 |
| Layers 33 to 35 calibrated on the output of the quantised layers before them | 7.45% | 0.0586 |

- **Bits** are the only lever that moved the score: each extra bit on one matrix removed a fifth to a quarter of
  that layer's KL.
- **Heavier damping** was worth about 5%.
- **Calibration data size** made no difference between 91k and 330k tokens.
- **Calibrating on the quantised stream**, which is what the stock exllamav3 converter does, made no difference
  over these four layers. That is what allows layer ranges to be converted on several machines at once.

Source: `results/layer32/`. These are single runs with one sign-flip seed; we did not measure seed spread on Ergo.

## Choosing the bit split

Before the conversion we quantised a sample of routed experts at five depths and measured the relative error of each
expert's output on held-out rows (16 experts at layer 1, 8 elsewhere; each expert calibrated on the tokens routed to
it).

| Layer | `u2d3` | `u3d2` | `u3d3` | `u4d3` | `u4d4` |
|---|---|---|---|---|---|
| 1 | 2.9% | 5.4% | 2.7% | 2.7% | 1.4% |
| 20 | 9.5% | 11.5% | 6.6% | 5.8% | 3.3% |
| 33 | 15.1% | 13.6% | 9.2% | 6.9% | 4.6% |
| 41 | 14.4% | 11.7% | 8.3% | 5.9% | 4.2% |
| 57 | 19.8% | 17.4% | 11.8% | 8.8% | 6.0% |

- At 2.5 bpw the extra bit belongs on down in the early layers and on up from about layer 32. That is the plan we
  converted with.
- Layer 1 is not representative: the same tier costs three to seven times more in the middle and late layers.
- The file for layer 1 carries a column of whole-model KL extrapolated from this error. Those estimates were far too
  optimistic (they suggested about 0.07 for the model we then measured at 0.218) and should be ignored.

Source: `results/bit-split/`.

## Calibration rows flatter a quant

Layer 32 as converted, error of the hidden state after the layer (mean over tokens):

| Part quantised | On calibration tokens | On held-out tokens |
|---|---|---|
| Attention | 0.21% | 0.24% |
| Shared expert | 0.14% | 0.16% |
| Routed experts, up only | 0.65% | 1.45% |
| Routed experts, down only | 1.58% | 2.64% |
| Everything | 1.75% | 3.03% |

The calibration column uses the first 43,359 calibration tokens. The gap is almost all in the routed experts. On
layer 41 at 3 bits we tried to close it by regularising each expert's statistics: blending in the layer's all-token
statistics, or damping harder, lowered the up matrix's held-out error from 6.8% to about 6.0% and did nothing for
the down matrix (4.8% to between 4.6% and 4.8%). More calibration tokens did not close it either (see above).

Source: `results/gap/`.

## The conversion

- 64 layers, 32,512 matrices, on four NVIDIA GB10 machines, 16 layers each: 49 GPU-hours in total, a median of 46
  minutes per MoE layer.
- Routed experts saw a median of 8,132 calibration rows (range 0 to 203,000). The 549 experts with fewer than 1,000
  rows lean on the layer's all-token statistics.
- 310 matrices fell back from exllamav3's scaled statistics to plain ones after its factorisation failed; 226 of
  them are in layers 62 and 63. None needed a cruder fallback.
- The layer files total about 330 GiB.

Source: `results/conversion/layer_NN.json`, one report per layer with every expert's rows, fit error and time.

## For scale

[`HawkBearPig/Ergo-EXL3-3.25bpw`](https://huggingface.co/HawkBearPig/Ergo-EXL3-3.25bpw), a published EXL3 quant of
the same model, reports mean KL 0.057 and 94.6% top-1 agreement in its `quantization_report.json`. Those figures are
on its own calibration text, so they are not comparable with ours beyond the rough scale: a larger quant, scored on
text it was fitted to. We have not scored it on our held-out traces.
