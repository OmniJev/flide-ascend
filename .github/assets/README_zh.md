<p align="center">
  <img src="banner.svg" width="100%" alt="Flide Ascend — Fast decision inference on Ascend">
</p>

<p align="center">
  <a href="../../README.md">English</a> · <b>简体中文</b>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.42148"><img alt="arXiv Paper" src="https://img.shields.io/badge/arXiv-Paper-B31B1B?style=flat-square&amp;logo=arxiv&amp;logoColor=white"></a>
  <a href="https://github.com/OmniJev/Flide"><img alt="Flide 0.2.5" src="https://img.shields.io/badge/Flide-0.2.5-2375EB?style=flat-square&amp;logo=github&amp;logoColor=white"></a>
  <a href="https://flide.org"><img alt="Website flide.org" src="https://img.shields.io/badge/Website-flide.org-00A890?style=flat-square&amp;logo=googlechrome&amp;logoColor=white"></a>
  <a href="https://docs.flide.org"><img alt="Documentation" src="https://img.shields.io/badge/Docs-latest-1F5FD1?style=flat-square&amp;logo=readthedocs&amp;logoColor=white"></a>
  <a href="../../LICENSE"><img alt="License Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-EF476F?style=flat-square&amp;logo=apache&amp;logoColor=white"></a>
</p>

<p align="center">
  <a href="https://www.hiascend.com/"><img alt="Ascend CANN 9.2" src="https://img.shields.io/badge/Ascend-CANN_9.2-D73946?style=flat-square"></a>
  <a href="https://www.python.org/"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-417FAF?style=flat-square&amp;logo=python&amp;logoColor=white"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch 2.14" src="https://img.shields.io/badge/PyTorch-2.14-E95E34?style=flat-square&amp;logo=pytorch&amp;logoColor=white"></a>
</p>

<p align="center"><a href="../../docs/README_zh.md">安装</a> · <a href="#快速开始">快速开始</a> · <a href="#模型与性能">模型与性能</a> · <a href="https://docs.flide.org/serving/systemone/">API</a> · <a href="#引用">引用</a></p>

**Flide Ascend** 是 [Flide](https://github.com/OmniJev/Flide) 的昇腾 NPU 后端。多个问题共用一篇文章时，Flide 只读一遍正文，再从同一个模型状态分叉，让每个分支独立作答。

在昇腾 910B2 上，Open-Jev 2B 读完一篇 QuALITY 长文、为 14 道题的 56 个选项打分，用了 **10.98 秒**。原生实现逐个选项计算，用了 362.22 秒。

## 快速开始

在已加载 CANN 9.2.0 环境的昇腾 Linux 服务器上，用 [uv](https://docs.astral.sh/uv/getting-started/installation/) 安装。

```bash
uv venv --python 3.10
source .venv/bin/activate
uv pip install --torch-backend=cpu \
  "torch==2.14.0+cpu" "torch-npu==2.14.0" "flide==0.2.5" "transformers==5.20.2" flide-ascend
```

在第一张可见的 NPU 上启动服务。下面以 OneJev 为例。

```bash
flide serve --model OmniJev/OneJev1.6-0.8B --name onejev \
  --device npu:0 --dtype bfloat16 --no-cuda-graphs \
  --host 127.0.0.1 --port 8000
```

在同一台服务器另开终端，调用 [`/v1/systemone`](https://docs.flide.org/serving/systemone/)。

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

更多模型和使用详情，请参阅[本项目文档](../../docs/README_zh.md)和 [Flide 官方文档](https://docs.flide.org/models/)。

## 并发推理

0.1.1 在兼容的 910B 上自动合批短请求，并在多篇文本间复用各自的文章前缀。语音服务使用 `--format ascend_audio`。客户端继续调用相同的 API。[默认配置和并发测试](../../docs/README_zh.md#并发推理)

## 模型与性能

在本次昇腾 910B2 测试中，Flide 与原生实现的首选答案全部一致。

| 相对原生加速比 | RACE | MultiRC | QuALITY | 语音 |
|---|---:|---:|---:|---:|
| [Qwen3.5 0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | 18.79× | 10.69× | 12.15× | — |
| [OneJev1.6 0.8B](https://huggingface.co/OmniJev/OneJev1.6-0.8B) | 11.08× | 5.95× | 1.31× | — |
| [Open-Jev 2B](https://huggingface.co/ZefanCai/Open-Jev-2B) | 31.36× | 22.36× | 32.98× | — |
| [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it) | 1.57× | 4.87× | 4.69× | — |
| [Qwen-Audio-3.1-Jev-Tiny](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny) | — | — | — | 4.56× |

## 引用

如在研究中使用 Flide，请引用 [Flide 论文](https://arxiv.org/abs/2610.42148)。

```bibtex
@article{li2026flide,
  title   = {Flide: Accelerating Decision Inference with Exact State Forking},
  author  = {Li, Bobo and Song, Jiajia and Fei, Hao and Hsu, Wynne and Lee, Mong Li},
  journal = {arXiv preprint arXiv:2610.42148},
  year    = {2026}
}
```
