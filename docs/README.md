# Run Flide on Ascend

**English** · [简体中文](README_zh.md)

Only the server needs the plugin. Text, audio and image requests all use Flide’s `/v1/systemone` endpoint.

## Installation

On Linux, set up the Ascend driver, CANN 9.2.0 and [uv](https://docs.astral.sh/uv/getting-started/installation/). Load the CANN environment and run the following commands.

```bash
uv venv --python 3.10
source .venv/bin/activate
uv pip install --torch-backend=cpu \
  "torch==2.14.0+cpu" "torch-npu==2.14.0" "flide==0.2.5" "transformers==5.20.2" flide-ascend
```

The CPU build of PyTorch supplies the core libraries. `torch-npu` provides the Ascend backend.

<details>
<summary>Check the driver and device</summary>

```bash
npu-smi info
python -c "from flide.platforms import get; get('npu:0').check_device('npu:0')"
```

The first command lists the devices. The second checks that Flide can load the plugin and access the first visible NPU. It exits silently on success.

</details>

## Start the server

Pass a Hugging Face model ID or a local checkpoint directory to `--model`. This example serves [OneJev1.6-0.8B](https://docs.flide.org/models/onejev/) under the name `onejev`.

```bash
flide serve --model OmniJev/OneJev1.6-0.8B --name onejev \
  --device npu:0 --dtype bfloat16 --no-cuda-graphs \
  --host 127.0.0.1 --port 8000
```

## Install and serve with Docker

On Linux (x86_64 or ARM64), set Ascend Docker Runtime as the default. Docker pulls the matching architecture for your host. The [`omnijev/flide:ascend`](https://hub.docker.com/r/omnijev/flide/tags?name=ascend) tag tracks releases. The Dockerfile in this repository builds an image with CANN, Flide 0.2.5 and Flide Ascend 0.1.1.

```bash
docker pull omnijev/flide:ascend
docker run --rm --network host -e ASCEND_VISIBLE_DEVICES=0 \
  -v flide-hf:/data/hf omnijev/flide:ascend
```

The default command serves OneJev and caches weights in the `flide-hf` volume. To change models, append `serve --model …` and the remaining arguments after the image name, omitting the leading `flide`. Both architectures passed the build and CLI checks. NPU inference in Docker is still unverified.

## API calls

The examples share port 8000. To switch models, stop the current server and start the next model in the same uv environment. Run `curl` in another terminal on the same server.

### Text

Use the OneJev server above.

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

OneJev returns `A` for `answers.time.choice` (10 am) and `B` for `answers.room.choice` (Room B).

### Audio

Use a 16 kHz mono, 16-bit PCM file named `speech.wav` in the client’s working directory.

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

`answers.voice.noul` is the probability that the clip contains speech.

### Images

Install torchvision on the server. Put `image.png` in the client’s working directory.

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

`answers.text.noul` is the probability that the image contains text.

## Concurrent inference

On 910B, 0.1.1 packs independent short requests, combines linear projections and shares each document’s prefix across its questions. Qwen models require BF16 and native GDN support. For Gemma 4 E2B, use `--dtype float16`. Short Gemma requests use a dense mask. For Audio Tiny, use `--format ascend_audio --dtype bfloat16`. The encoder, adaptor and decision heads run in FP32. No environment variables are required.

Set these variables before starting the server to override the defaults.

| Default | Behavior |
|---|---|
| `FLIDE_ASCEND_TEXT_FLAT=1` | Pack short text requests. |
| `FLIDE_ASCEND_DOCUMENT_BATCH=1` | Share document prefixes. Set both text switches to 0 to disable text batching. |
| `FLIDE_ASCEND_AUDIO_PROFILE=flat_packed` | Batch variable-length clips. Use `default` for separate encoding. |
| `FLIDE_ASCEND_AUDIO_PRECISION=encoder` | Use `bf16` to disable FP32 promotion. |
| `FLIDE_ASCEND_SDPA_BUCKETS=1` | Batch short attention sequences by length. Set to 0 for separate calls. |
| `FLIDE_ASCEND_FLAT_GRAPH=0` | Keep one-dimensional graph replay off. |

### Concurrent performance on Ascend 910B3

Clients started 2 ms apart on one 910B3. Each client sent one warm-up request and three timed requests, sending the next as soon as a response arrived. Speedup is native median HTTP latency (P50) divided by Flide P50, before rounding.

| Model | Concurrency | Native P50 | Flide P50 | Speedup |
|---|---:|---:|---:|---:|
| Qwen3.5 0.8B | 8 | 893 ms | 166 ms | **5.39×** |
| OneJev1.6 0.8B | 8 | 1823 ms | 196 ms | **9.30×** |
| Open-Jev 2B | 8 | 842 ms | 214 ms | **3.93×** |
| Gemma 4 E2B | 8 | 1219 ms | 285 ms | **4.27×** |
| Qwen-Audio-3.1-Jev-Tiny | 8 | 2157 ms | 229 ms | **9.44×** |
| Qwen-Audio-3.1-Jev-Tiny | 16 | 4133 ms | 302 ms | **13.69×** |
| Qwen-Audio-3.1-Jev-Tiny | 32 | 8741 ms | 587 ms | **14.90×** |

Audio Tiny reached **53.23 requests/s** with 32 clients. Including a separate OneJev RACE test, 565 of 567 top choices matched. In both disagreements, the two highest native probabilities differed by less than 0.05. A separate audio diagnostic had two more near ties in 48 answers.

## Benchmark settings

The 910B2 results measure single-request offline latency. Each text model ran one article each from RACE, MultiRC and QuALITY. Audio Tiny ran three speech clips. Speedup divides native latency by plugin latency, including answer checks and excluding model loading. HTTP throughput was not measured.

Gemma used FP16 with `FLIDE_ASCEND_GEMMA_SDPA=1` against native BF16. The other models used BF16 as the baseline. Qwen used a verification threshold of 0.06, OneJev used dual verification on MultiRC, and Audio Tiny used the `mlp` mixed-precision profile.

## Flide documentation

[Server options](https://docs.flide.org/serving/serve/) · [HTTP API](https://docs.flide.org/serving/systemone/) · [Models](https://docs.flide.org/models/) · [Offline inference](https://docs.flide.org/serving/run/) · [Python API](https://docs.flide.org/python/engine/)
