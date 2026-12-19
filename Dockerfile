FROM ascendai/cann:9.2.0-910b-ubuntu22.04-py3.10
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv

ENV VIRTUAL_ENV=/opt/venv HF_HOME=/data/hf
ENV PATH="/opt/venv/bin:${PATH}"
WORKDIR /opt/build
COPY LICENSE README.md pyproject.toml ./
COPY flide_ascend/ flide_ascend/
RUN uv venv --python 3.10 --no-python-downloads /opt/venv \
 && uv pip install --no-cache --torch-backend=cpu \
    "torch==2.14.0+cpu" "torchvision==0.29.0+cpu" "torch-npu==2.14.0" "flide==0.2.5" "transformers==5.20.2" . \
 && uv pip check

WORKDIR /opt/flide-ascend
RUN TORCH_DEVICE_BACKEND_AUTOLOAD=0 flide serve --help >/dev/null \
 && TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -c "from flide.platforms import get; from flide_ascend import platform; assert get('npu:0') is platform"

LABEL org.opencontainers.image.ref.name="ascend" \
      org.opencontainers.image.source="https://github.com/OmniJev/flide-ascend" \
      org.flide.ascend.version="0.1.1"

# Initialize CANN as in the base image, then pass the container arguments to Flide.
ENTRYPOINT ["/bin/bash", "-c", "source /usr/local/Ascend/ascend-toolkit/set_env.sh && \
    source /usr/local/Ascend/cann-9.2.0/share/info/ascendnpu-ir/bin/set_env.sh && \
    source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=${ATB_CXX_ABI:-1} && \
    exec /opt/venv/bin/flide \"$@\"", "--"]
CMD ["serve", "--model", "OmniJev/OneJev1.6-0.8B", "--name", "onejev", "--device", "npu:0", "--dtype", "bfloat16", "--no-cuda-graphs", "--host", "127.0.0.1", "--port", "8000"]
