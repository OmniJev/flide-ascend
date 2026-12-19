<p align="center">
  <img src=".github/assets/banner.svg" width="100%" alt="Flide Ascend — Fast decision inference on Ascend">
</p>

<p align="center">
  <b>English</b> · <a href=".github/assets/README_zh.md">简体中文</a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.42148"><img alt="arXiv Paper" src="https://img.shields.io/badge/arXiv-Paper-B31B1B?style=flat-square&amp;logo=arxiv&amp;logoColor=white"></a>
  <a href="https://github.com/OmniJev/Flide"><img alt="Flide 0.2.5" src="https://img.shields.io/badge/Flide-0.2.5-2375EB?style=flat-square&amp;logo=github&amp;logoColor=white"></a>
  <a href="https://flide.org"><img alt="Website flide.org" src="https://img.shields.io/badge/Website-flide.org-00A890?style=flat-square&amp;logo=googlechrome&amp;logoColor=white"></a>
  <a href="https://docs.flide.org"><img alt="Documentation" src="https://img.shields.io/badge/Docs-latest-1F5FD1?style=flat-square&amp;logo=readthedocs&amp;logoColor=white"></a>
  <a href="LICENSE"><img alt="License Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-EF476F?style=flat-square&amp;logo=apache&amp;logoColor=white"></a>
</p>

<p align="center">
  <a href="https://www.hiascend.com/"><img alt="Ascend CANN 9.2" src="https://img.shields.io/badge/Ascend-CANN_9.2-D73946?style=flat-square"></a>
  <a href="https://www.python.org/"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-417FAF?style=flat-square&amp;logo=python&amp;logoColor=white"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch 2.14" src="https://img.shields.io/badge/PyTorch-2.14-E95E34?style=flat-square&amp;logo=pytorch&amp;logoColor=white"></a>
</p>

<p align="center"><a href="docs/README.md">Installation</a> · <a href="#quick-start">Quick start</a> · <a href="#models">Models</a> · <a href="https://docs.flide.org/serving/systemone/">API</a> · <a href="#citation">Citation</a></p>

**Flide Ascend** is the Ascend NPU backend for [Flide](https://github.com/OmniJev/Flide). When several questions share a passage, Flide reads it once and forks the model state. Each branch then answers independently.

On an Ascend 910B2, Open-Jev 2B read a QuALITY article and scored 56 options across 14 questions in **10.98 seconds**. Native inference took 362.22 seconds, processing each option separately.

## Quick start

On a Linux server with the Ascend driver and CANN 9.2.0 loaded, use [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv venv --python 3.10
source .venv/bin/activate
uv pip install --torch-backend=cpu \
  "torch==2.14.0+cpu" "torch-npu==2.14.0" "flide==0.2.5" "transformers==5.20.2" flide-ascend
```

Start the server on the first visible NPU. This example uses OneJev.

```bash
flide serve --model OmniJev/OneJev1.6-0.8B --name onejev \
  --device npu:0 --dtype bfloat16 --no-cuda-graphs \
  --host 127.0.0.1 --port 8000
```

In another terminal on the same server, call [`/v1/systemone`](https://docs.flide.org/serving/systemone/).

```bash
curl -fsS http://localhost:8000/v1/systemone \
  -H 'Content-Type: application/json' --data-binary @- <<'JSON'
{
  "model": "onejev",
  "state": "The design review starts at 10 am in Room B.",
  "questions": {
    "time": {"type": "choice", "instructions": "When does the review start?", "criteria": {"A": "10 am", "B": "3 pm"}},
    "room": {"type": "choice", "instructions": "Where is the review?", "criteria": {"A": "Room A", "B": "Room B"}}
  }
}
JSON
```

For more models and details, please refer to [our docs](docs/README.md) and the [Flide docs](https://docs.flide.org/models/).

## Concurrent inference

On compatible 910B devices, 0.1.1 batches short requests and shares each document’s prefix across its questions. For audio, start the server with `--format ascend_audio`. The client API stays the same. [Defaults and benchmark results](docs/README.md#concurrent-inference)

## Models

In our Ascend 910B2 tests, every top choice matched native inference.

| Speedup vs. native | RACE | MultiRC | QuALITY | Speech |
|---|---:|---:|---:|---:|
| [Qwen3.5 0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | 18.79× | 10.69× | 12.15× | — |
| [OneJev1.6 0.8B](https://huggingface.co/OmniJev/OneJev1.6-0.8B) | 11.08× | 5.95× | 1.31× | — |
| [Open-Jev 2B](https://huggingface.co/ZefanCai/Open-Jev-2B) | 31.36× | 22.36× | 32.98× | — |
| [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it) | 1.57× | 4.87× | 4.69× | — |
| [Qwen-Audio-3.1-Jev-Tiny](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny) | — | — | — | 4.56× |

## Citation

If you use Flide in research, please cite the [Flide paper](https://arxiv.org/abs/2610.42148).

```bibtex
@article{li2026flide,
  title   = {Flide: Accelerating Decision Inference with Exact State Forking},
  author  = {Li, Bobo and Song, Jiajia and Fei, Hao and Hsu, Wynne and Lee, Mong Li},
  journal = {arXiv preprint arXiv:2610.42148},
  year    = {2026}
}
```
