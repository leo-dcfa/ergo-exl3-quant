# Credits

This repository is a layer of scripts and measurements. The work that makes it possible was done by others.

## Model

- **[Ergo](https://huggingface.co/Amazon-FMR/Ergo)** by Amazon, under the
  [Amazon Ergo Open-Weights License](https://huggingface.co/Amazon-FMR/Ergo-mxfp8/blob/main/LICENSE.md): the model,
  its tokenizer and chat template, and the MXFP8 release every measurement here starts from. That licence governs
  any use of the weights. No weights are part of this repository.
- **[transformers](https://github.com/huggingface/transformers)** by Hugging Face (Apache-2.0): the reference
  implementation, `modeling_ergo.py`, whose maths `ergo_stream.py` and `ergo_convert.py` follow.

## Quantisation

- **[exllamav3](https://github.com/turboderp-org/exllamav3)** by turboderp (MIT): the EXL3 format and the quantiser
  these scripts call as a library (`quantize_exl3`, `LinearEXL3`), plus the prompt sets behind the traces.
- **NVIDIA's [PyTorch container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch)**, the base image,
  under NVIDIA's own terms.
- **[MiaAI-Lab/exl3-fast-quant](https://github.com/MiaAI-Lab/exl3-fast-quant)** by Mia's AI Lab (MIT): its published
  proof files show one bit tier per layer chosen by a held-out score, the idea behind our bit plan. None of its code
  is used here.

## Text

- The calibration and test conversations are
  [`azul-labs/ergo-calibration-traces`](https://huggingface.co/datasets/azul-labs/ergo-calibration-traces) and
  [`azul-labs/ergo-eval-traces`](https://huggingface.co/datasets/azul-labs/ergo-eval-traces). They were written by
  NVIDIA's [`nvidia/GLM-5.3-Flash-FP4-Local`](https://huggingface.co/nvidia/GLM-5.3-Flash-FP4-Local), a build of
  [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) by [Z.ai](https://huggingface.co/zai-org), served
  by [TensorFold](https://github.com/ashhart/TensorFold) by Ash Hart and the TensorFold contributors. Each dataset
  card carries the full provenance and licences.

## Yardstick

- **[HawkBearPig/Ergo-EXL3-3.25bpw](https://huggingface.co/HawkBearPig/Ergo-EXL3-3.25bpw)**: a published EXL3 quant
  of the same model, whose own quality report is quoted in `RESULTS.md` for scale only.
