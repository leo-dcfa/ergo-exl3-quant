# exllamav3, pinned, on NVIDIA's PyTorch image. TORCH_CUDA_ARCH_LIST=12.1 targets the GB10 (DGX Spark class);
# set it for your GPU (for example 9.0 for H100, 12.0 for RTX 50 series) with --build-arg or by editing it here.
FROM nvcr.io/nvidia/pytorch:26.07-py3@sha256:2140e699b3beaf7f96a0081fd9c9406bc3832b435cdb60dfa2d261f7d2f34a1c
ARG EXL3_COMMIT=8c593e4e5c88da76a4aaf8f1b1838bb7c1fce4e0
ARG TORCH_CUDA_ARCH_LIST=12.1
ENV TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST MAX_JOBS=8 PIP_NO_CACHE_DIR=1
RUN git clone https://github.com/turboderp-org/exllamav3 /opt/exllamav3 && cd /opt/exllamav3 \
 && git checkout --detach $EXL3_COMMIT && test "$(git rev-parse HEAD)" = "$EXL3_COMMIT"
WORKDIR /opt/exllamav3
# torch is the image's own; everything else exllamav3 and its eval scripts need
RUN pip install "tokenizers>=0.21.1" rich typing_extensions "safetensors>=0.3.2" ninja pillow pyyaml marisa_trie pydantic "llguidance>=1.7.0" \
      "transformers==5.24.1" datasets matplotlib pandas seaborn tabulate requests hf_xet
RUN pip install --no-build-isolation --no-deps -v . 2>&1 | tail -5 && pip show exllamav3 | head -2
