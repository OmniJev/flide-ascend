# 在昇腾上运行 Flide

[English](README.md) · **简体中文**

只有服务端需要安装插件。文本、语音和图片请求共用 Flide 的 `/v1/systemone` 接口。

## 安装

在 Linux 服务器上准备好昇腾驱动、CANN 9.2.0 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。加载 CANN 环境后，运行以下命令。

```bash
uv venv --python 3.10
source .venv/bin/activate
uv pip install --torch-backend=cpu \
  "torch==2.14.0+cpu" "torch-npu==2.14.0" "flide==0.2.5" "transformers==5.20.2" flide-ascend
```

PyTorch 使用 CPU 发行包，`torch-npu` 提供昇腾后端。

<details>
<summary>检查驱动和设备</summary>

```bash
npu-smi info
python -c "from flide.platforms import get; get('npu:0').check_device('npu:0')"
```

第一条命令列出设备。第二条检查 Flide 能否找到插件并访问第一张可见的 NPU，成功时没有输出。

</details>

## 启动服务

用 `--model` 指定 Hugging Face 模型 ID 或本地权重目录。下面以 [OneJev1.6-0.8B](https://docs.flide.org/models/onejev/) 为例，客户端通过名称 `onejev` 调用它。

```bash
flide serve --model OmniJev/OneJev1.6-0.8B --name onejev \
  --device npu:0 --dtype bfloat16 --no-cuda-graphs \
  --host 127.0.0.1 --port 8000
```

## 用 Docker 安装并启动

在 Linux（x86_64 或 ARM64）上将 Ascend Docker Runtime 设为默认运行时。Docker 会根据主机 CPU 架构选择镜像。Docker Hub 上的 [`omnijev/flide:ascend`](https://hub.docker.com/r/omnijev/flide/tags?name=ascend) 包含 CANN、Flide 0.2.5 和 Flide Ascend 0.1.0。

```bash
docker pull omnijev/flide:ascend
docker run --rm --network host -e ASCEND_VISIBLE_DEVICES=0 \
  -v flide-hf:/data/hf omnijev/flide:ascend
```

默认启动 OneJev，权重缓存在 `flide-hf` 卷中。要切换模型，在镜像名后接 `serve --model …` 及其余参数，省略命令开头的 `flide`。两种架构均已通过构建和命令行检查。容器内的 NPU 推理仍待验证。

## 调用

以下示例共用本机端口 8000。切换模型前先停止当前服务，在已激活的 uv 环境中启动新模型，再在同一台服务器另开终端运行 `curl`。

### 文本

使用上面启动的 OneJev。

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

返回的 `answers.time.choice` 为 `A`（上午 10 点），`answers.room.choice` 为 `B`（B 会议室）。

### 语音

在客户端当前目录放一段 `speech.wav`（16 kHz、单声道、16 位 PCM）。

```bash
flide serve --model FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny --name audio \
  --format ascend_audio --device npu:0 --dtype bfloat16 --no-cuda-graphs \
  --host 127.0.0.1 --port 8000
```

```bash
curl -fsS http://localhost:8000/v1/systemone \
  -H 'Content-Type: application/json' --data-binary @- <<JSON
{
  "model": "audio",
  "audio": ["$(base64 -w0 < speech.wav)"],
  "questions": {
    "voice": {"type": "noul", "instructions": "Do you hear human speech?"}
  }
}
JSON
```

`answers.voice.noul` 是模型判断「录音中有人声」的概率。

### 图片

在服务端安装 torchvision。将待识别的图片放在客户端当前目录，命名为 `image.png`。

```bash
uv pip install --torch-backend=cpu "torchvision==0.29.0+cpu"
flide serve --model Qwen/Qwen3.5-0.8B --name image \
  --format next_token --device npu:0 --dtype bfloat16 --no-cuda-graphs \
  --host 127.0.0.1 --port 8000
```

```bash
curl -fsS http://localhost:8000/v1/systemone \
  -H 'Content-Type: application/json' --data-binary @- <<JSON
{
  "model": "image",
  "state": "Look at the image.",
  "images": ["$(base64 -w0 < image.png)"],
  "questions": {
    "text": {"type": "noul", "instructions": "Is there any text in the image?"}
  }
}
JSON
```

`answers.text.noul` 是模型判断「图中有文字」的概率。

## 测试配置

910B2 测试结果记录的是单请求离线延迟。每个文本模型分别跑了 RACE、MultiRC 和 QuALITY 各一篇，Audio Tiny 跑了三段人声。加速比为原生耗时除以插件耗时，计入答案复核，排除模型加载。此次未测 HTTP 吞吐。

Gemma 插件使用 FP16 和 `FLIDE_ASCEND_GEMMA_SDPA=1`，原生使用 BF16。其他模型以 BF16 为基准。Qwen 的复核阈值为 0.06，OneJev 在 MultiRC 上使用双路复核，Audio Tiny 使用 `mlp` 混合精度。

## Flide 文档

[服务配置](https://docs.flide.org/serving/serve/) · [HTTP 接口](https://docs.flide.org/serving/systemone/) · [模型](https://docs.flide.org/models/) · [离线推理](https://docs.flide.org/serving/run/) · [Python 接口](https://docs.flide.org/python/engine/)
