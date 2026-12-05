# An EXL3 quant of Amazon Ergo at 2.5 bits per weight, made and measured from scratch

Scripts and measurements from quantising Amazon's [Ergo](https://huggingface.co/Amazon-FMR/Ergo) to
[EXL3](https://github.com/turboderp-org/exllamav3) on four NVIDIA GB10 machines (DGX Spark class, 128 GB each), and
an honest account of how close the result stays to the original.

Status: **an experiment, written up.** The conversion ran end to end and every layer is scored. No weights are
published, and we have no engine that can serve the result yet, so nothing here has generated text as a quant.

## The short version

Ergo at 2.5 bits per weight on its routed experts is clearly degraded. On held-out chat conversations:

| | Reference | 2.5 bpw |
|---|---|---|
| Perplexity | 2.702 | 2.819 (+4.3%) |
| Top-1 agreement with the reference | 100% | 89.8% |
| Mean KL divergence | 0 | 0.218 |

We then tested what would improve it, one change at a time:

| Lever | Effect on one layer's damage |
|---|---|
| One more bit on one matrix | a fifth to a quarter less |
| Heavier damping in the quantiser | about 5% less |
| Calibrating each layer on the quantised stream | none |
| Four times more calibration text | none |

So at this size the score is set by the bits. Everything is in [`RESULTS.md`](RESULTS.md), with the raw files under
[`results/`](results/).

## Why make your own

A quantised checkpoint is billions of rounded numbers that nobody can audit by eye. Starting from the model maker's
own release, with a pinned quantiser, your own calibration text and your own scripts, you know what went into the
weights and how far they moved.

## How it works

Ergo has 64 layers; 63 of them route each token to 8 of 256 experts, and those experts are 98% of the weights. No
released version of exllamav3 knows the architecture, so these scripts carry their own forward pass and call
exllamav3's quantiser as a library. The output is stock EXL3 tensors (`trellis`, `suh`, `svh`, `mul1`), one
safetensors file per layer.

1. **A reference forward pass** straight from the MXFP8 shards (`ergo_stream.py` on CPU, `ergo_convert.py` on GPU),
   checked against each other.
2. **Every layer is calibrated on the reference model's activations.** The unquantised stream is carried forward,
   so layers do not depend on each other and ranges of layers convert on different machines at once. We measured
   what this costs against calibrating on the quantised stream: nothing visible.
3. **Each routed expert gets its own statistics**, from the tokens routed to it. An expert with fewer than 1,000
   rows blends in the layer's all-token statistics.
4. **A bit plan** ([`plan.json`](plan.json)) sets the bits of each layer's up and down matrices. Ours came from
   measuring a few experts at five depths on held-out rows: the extra bit goes to down in the early layers and to up
   from the middle.
5. **Scoring** pushes held-out token streams through the layers, quantised or not as chosen, and compares
   next-token predictions with the reference's.

## The scripts

| Script | What it does |
|---|---|
| `ergo_stream.py` | Streamed CPU reference forward pass from the MXFP8 shards; the correctness reference. |
| `ergo_capture.py` | Layer-by-layer statistics and reference outputs on CPU, one shard at a time. |
| `ergo_convert.py` | The GPU driver: reference forward of a range of layers, and with `--plan`, quantisation of each one. Rerun to resume. |
| `ergo_score.py` | `check` a layer file, `fwd` a range with chosen layers quantised, `kl` two final states against each other. |
| `ergo_quant_pilot.py`, `pilot_summary.py` | Quantise a sample of one layer's experts at several bit splits and report held-out output error. |
| `ergo_diag.py`, `kl_where.py` | Which part of a layer the error comes from; which conversations and positions carry the KL. |
| `ergo_probe.py`, `ergo_report.py` | Noise-injection sensitivity per layer, and a summary of the capture statistics. |
| `traces_to_ergo.py` | Re-render existing reasoning traces in Ergo's chat format and token ids. |
| `mxfp8_vs_bf16.py`, `ergo_decode_bench.py` | Compare MXFP8 experts with the BF16 release; time one quantised expert. |
| `node-stage.sh`, `score-stage.sh`, `pilot-one.sh`, `pilot-inputs.sh` | One machine's share: forward, pilot, convert; or score. |
| `ergo-fanout.sh`, `mxfp8-manifest.json` | Copy each machine the shards of its 16 layers and check them against the release's sha256 sums. |
| `ergo-relay.sh`, `ergo-score-relay.sh` | Run the stages on four machines in order and carry the hidden state between them. |
| `experiments/` | The one-off tests behind `RESULTS.md`, as they ran. |

## Running it

These are the scripts that ran, with our machine addresses replaced by the ssh aliases `node0`, `node1` and `node2`
(the machine running the relay scripts is the fourth). They assume the model in `~/models/Ergo-mxfp8-b6194d88`,
this folder at `~/quant/ergo` on every machine, and token streams in `~/quant/ergo/seqs/` as JSON files with a
`seqs` list of token-id lists. Expect to adapt paths and the split of layers to your hardware.

```bash
docker build -t exl3-quant:8c593e4e .            # exllamav3 at a pinned commit on NVIDIA's PyTorch image
hf download Amazon-FMR/Ergo-mxfp8 --revision b6194d88041d5270a533cafe46c3855cdc378edb --local-dir ~/models/Ergo-mxfp8-b6194d88
bash ergo-fanout.sh                              # each machine gets the shards of its 16 layers
bash ergo-relay.sh                               # forward, pilot and convert, 16 layers per machine
bash ergo-score-relay.sh final                   # whole-model score on the held-out traces
```

One layer takes about 46 minutes on a GB10 and fits in its memory; the full model took 49 GPU-hours. The token
streams are published: [calibration](https://huggingface.co/datasets/azul-labs/ergo-calibration-traces) and
[held-out test](https://huggingface.co/datasets/azul-labs/ergo-eval-traces) traces.

## Things we learned the hard way

- **Estimates from per-layer error were far too optimistic.** Noise probes and single-expert errors suggested a
  whole-model KL near 0.07; the measured figure was 0.218. Score the real thing as early as you can: one quantised
  layer in the otherwise untouched model is enough to see the scale.
- **Calibration rows flatter a quant.** One layer's error was 1.75% on tokens it was calibrated on and 3.03% on
  held-out ones. Choose bits on held-out rows.
- **The matrix that needs the extra bit changes with depth.** The first layer said up was nearly free at 2 bits. By
  the middle of the model the opposite was true.
- **exllamav3's factorisation can fail outright on an expert's own statistics.** After its damping retries it
  raises, which would end a 12-hour job. `ergo_convert.py` falls back to plain statistics, then heavier damping,
  and records each fallback in the layer's report.
- **A second GPU job will not start beside a large one on unified memory** until the page cache is dropped.

## Caveats

- The calibration and test text was written by another model and re-rendered in Ergo's chat format, because we
  cannot serve Ergo to write its own.
- One test set, one seed. Most lever tests were run on layer 32 only.
- The embeddings and the output head are not quantised, and the layer files are not packed into a loadable model.

## Licence and credits

Apache License 2.0 for this repository's own scripts ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). The model is
Amazon's and the quantiser is exllamav3's: see [`CREDITS.md`](CREDITS.md). No model weights are in this repository.
