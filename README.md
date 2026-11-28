# Fish Speech: Hindi LoRA Fine-tuning and S3 TTS Serving (fork)

Experiments in LoRA fine-tuning of [Fish Speech 1.5](https://github.com/fishaudio/fish-speech) on Hindi speech data, plus a prototype FastAPI service that runs voice-cloned TTS using reference audio and checkpoints stored in Amazon S3.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4-EE4C2C?logo=pytorch&logoColor=white)
![Lightning](https://img.shields.io/badge/Lightning-Hydra-792EE5)
![FastAPI](https://img.shields.io/badge/FastAPI-prototype-009688?logo=fastapi&logoColor=white)

> **This is not the official Fish Speech repository.** Almost all of the code here (the `fish_speech/` package, `tools/`, `docs/`, Docker and install files) was written by the [Fish Audio](https://fish.audio) team and contributors. It is a snapshot of upstream as of **30 Dec 2024 (upstream commit `74c3cb3`)**. The full upstream git history is kept, so every upstream author keeps credit for their commits. The fork-specific changes are a single commit on top of it (`8cafc58`), listed in [What this fork adds](#what-this-fork-adds).
>
> For installation details, inference options, the full API reference and the latest code, use the **upstream project and docs**: [github.com/fishaudio/fish-speech](https://github.com/fishaudio/fish-speech) and [speech.fish.audio](https://speech.fish.audio/).

## Table of Contents

- [Overview](#overview)
- [What this fork adds](#what-this-fork-adds)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Architecture](#architecture)
- [Directory Structure](#directory-structure)
- [File Reference](#file-reference)
- [Getting Started](#getting-started)
- [How to Run](#how-to-run)
- [Usage / API Reference](#usage--api-reference)
- [Configuration](#configuration)
- [Deployment](#deployment)
- [Troubleshooting / Notes](#troubleshooting--notes)
- [Credits and License](#credits-and-license)

## Overview

Fish Speech is an open-source multilingual text-to-speech system. A dual-autoregressive LLM ("text2semantic") predicts semantic audio tokens, and a Firefly-GAN VQ vocoder decodes them to a waveform. It supports zero-shot voice cloning from a short reference clip.

This fork records one round of work on top of Fish Speech 1.5:

1. **Data preparation** for a multi-speaker Hindi speech corpus, converted into the `data/<speaker>/*.wav + *.lab` layout that Fish Speech fine-tuning expects.
2. **LoRA fine-tuning** of the text2semantic model (`r=8`, `alpha=16`) and merging the adapter into standalone checkpoints.
3. **Serving**: a FastAPI wrapper that downloads reference audio (and optionally a checkpoint folder) from S3, synthesises speech through the upstream HTTP API, and uploads the result back to S3.

It is useful as a worked example of the upstream fine-tuning workflow on a non-English dataset. It is **not** a maintained or production-ready fork.

## What this fork adds

All of the following comes from commit `8cafc58` ("first commit") on top of the upstream snapshot.

| File | Change | What it does |
|---|---|---|
| [`help.ipynb`](help.ipynb) | New | Data-prep notebook. Repairs a malformed metadata JSON (concatenated objects), groups utterances by `speaker_id`, computes per-speaker counts and durations with `pydub`, moves the `.wav` files into one folder per speaker, writes the `.lab` transcript files (from the `verbatim` field, or from `.txt` transcripts for other sources), and deletes `.lab` files that have no matching `.wav`. |
| [`fixed_Again.json`](fixed_Again.json) | New | Cleaned metadata written by the notebook: **26,318 Hindi (`hi`) utterances from 368 speakers, about 72 hours of audio**. Metadata only, no audio (46 MB). |
| [`notes.txt`](notes.txt) | New | The exact commands used: LoRA fine-tune (`project=h_train_4`), LoRA merge, WebUI launch and API-server launch with the merged model. |
| [`server.py`](server.py) | New | FastAPI service exposing `POST /generate-audio/` (S3 in, TTS, S3 out). See [Usage](#usage--api-reference). Prototype with known bugs. |
| [`MODELS.json`](MODELS.json) | New | Model version to port and checkpoint map: `V1` is the base `fish-speech-1.5` on port 8080, `V2` is the fine-tuned `fish-speech-h_train_4-55k` on port 8081. The same map is hard-coded as `MODELS` in `server.py`, but the code that used it is commented out. |
| [`API_FLAGS.txt`](API_FLAGS.txt) | Upstream file | Default flags for launching the API server with the base 1.5 checkpoint. |
| `audios/` | New | Six WAV files produced by `server.py` during testing. |
| `fish_speech/configs/text2semantic_finetune.yaml` | Modified | `max_steps: 10000` changed to `max_steps: -1` and `max_epochs: -1`, so training runs until it is stopped manually. |
| `tools/api_client.py` | Modified | Removed PyAudio streaming playback, so the client always writes the response to a file and can run headless on a server. Added debug prints. |
| `tools/run_webui.py` | Modified | `app.launch(show_api=True, share=True)` creates a public Gradio link for a remote GPU machine. |
| `tools/api_server_2.py` | New | Byte-for-byte copy of `tools/api_server.py` (no functional change). |
| `tools/__init__.py` | New | Empty file that makes `tools` an importable package for `python -m tools.*`. |

No evaluation results for the fine-tuned checkpoints are published, and the checkpoints are not in this repository.

## Key Features

Upstream Fish Speech features (see [upstream docs](https://speech.fish.audio/)):

- Zero-shot and few-shot voice cloning from 10 to 30 s of reference audio.
- Multilingual TTS with no phoneme dependency.
- Gradio WebUI (`tools/run_webui.py`) and an HTTP API server (`tools/api_server.py`) with optional bearer-token auth.
- LoRA or full fine-tuning with PyTorch Lightning and Hydra configs.

Added in this fork:

- A Hindi corpus preparation pipeline (`help.ipynb`) producing Fish Speech's speaker-folder layout.
- A recorded LoRA fine-tune, merge and serve recipe (`notes.txt`).
- An S3-backed TTS microservice (`server.py`) that can pull a fine-tuned checkpoint folder from S3 on demand and start a dedicated upstream API server for it on a free port (8500 to 8600).

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ (`pyproject.toml`: `requires-python >=3.10`) |
| Model | Fish Speech 1.5: dual-AR LLaMA-style text2semantic model + Firefly-GAN VQ decoder |
| Training | PyTorch, PyTorch Lightning, Hydra, `loralib` (LoRA), TensorBoard / W&B logging |
| Data prep | Jupyter, `pydub` (durations), `json` / `shutil` |
| Upstream serving | Kui (ASGI) + Uvicorn (`tools/api_server.py`), Gradio (`tools/run_webui.py`) |
| Fork serving | FastAPI + Uvicorn (`server.py`), `boto3` for S3 |
| Packaging / deployment | `pyproject.toml` (setuptools), `dockerfile`, `dockerfile.dev`, `docker-compose.dev.yml` |

## Architecture

### Fine-tuning workflow

```mermaid
flowchart LR
    A[Raw Hindi corpus<br/>wavs + metadata JSON] --> B[help.ipynb<br/>fix JSON, group by speaker,<br/>write .lab files]
    B --> C[data/&lt;speaker&gt;/*.wav + *.lab]
    C --> D[tools/vqgan/extract_vq.py<br/>semantic tokens .npy]
    D --> E[tools/llama/build_dataset.py<br/>data/protos]
    E --> F[fish_speech/train.py<br/>text2semantic_finetune + LoRA r8/a16]
    F --> G[results/h_train_4/checkpoints/*.ckpt]
    G --> H[tools/llama/merge_lora.py]
    H --> I[checkpoints/fish-speech-h_train_4-&lt;step&gt;/]
```

### Serving flow (`server.py`)

```mermaid
sequenceDiagram
    participant Client
    participant S as server.py (FastAPI :8000)
    participant S3 as Amazon S3
    participant API as tools.api_server (:8500-8600)
    Client->>S: POST /generate-audio/ (form)
    S->>S3: download reference_audio_s3 -> reference_audio.wav
    S->>S3: if checkpoint folder not in checkpoints/, list + download it
    S->>API: if newly downloaded, start python -m tools.api_server on a free port
    S->>API: python -m tools.api_client --url .../v1/tts (reference audio + text)
    API-->>S: audios/output_<uuid>.wav
    S->>S3: upload to fish_speech_audios/<uuid>.wav
    S-->>Client: {"s3_url": "https://<bucket>.s3.ap-south-1.amazonaws.com/..."}
```

## Directory Structure

Only the important paths are shown. Upstream folders are summarised, and their full layout is documented upstream.

```text
Fish_Speech/
├── server.py                    # ▶ [fork] FastAPI S3 -> TTS -> S3 service (POST /generate-audio/, port 8000)
├── help.ipynb                   # [fork] Hindi dataset preparation notebook
├── fixed_Again.json             # [fork] Cleaned per-speaker metadata (26,318 utterances, 368 speakers), no audio
├── notes.txt                    # [fork] Commands used for LoRA fine-tune, merge, WebUI and API server
├── MODELS.json                  # [fork] Model version -> port / checkpoint map (V1 base, V2 fine-tuned)
├── audios/                      # [fork] Sample WAVs generated by server.py during testing
├── API_FLAGS.txt                # Default API-server flags (base 1.5 checkpoint)
├── inference.ipynb              # Upstream quick-start inference notebook
├── pyproject.toml               # Package metadata + dependencies (pip install -e .[stable])
├── dockerfile                   # Upstream image: downloads fish-speech-1.5, runs the WebUI on :7860
├── dockerfile.dev               # Upstream dev image (based on ghcr.io/fishaudio/fish-speech)
├── docker-compose.dev.yml       # Upstream dev container with GPU, mounts repo at /exp
├── entrypoint.sh                # Docker entrypoint: python tools/run_webui.py (CPU if CUDA_ENABLED != true)
├── install_env.bat / start.bat / run_cmd.bat   # Upstream Windows helpers
├── mkdocs.yml, .readthedocs.yaml, docs/        # Upstream documentation site (en, zh, ja, ko, pt)
├── LICENSE                      # Apache License 2.0 (code)
├── fish_speech/                 # Upstream core package
│   ├── train.py                 # ▶ Hydra/Lightning training entry point
│   ├── configs/
│   │   ├── text2semantic_finetune.yaml   # [fork-modified] fine-tune config (max_steps/max_epochs = -1)
│   │   ├── lora/r_8_alpha_16.yaml        # LoRA config used here (r=8, alpha=16, dropout=0.01)
│   │   ├── firefly_gan_vq.yaml           # Decoder (vocoder) config
│   │   └── base.yaml                     # Shared trainer/logging defaults
│   ├── models/                  # text2semantic (LLaMA + LoRA) and vqgan (Firefly-GAN) models
│   ├── datasets/                # Semantic/VQ datasets and protobuf definitions
│   ├── text/, tokenizer.py      # Text cleaning and tiktoken-based tokenizer
│   └── webui/                   # WebUI assets/helpers
└── tools/                       # Upstream CLIs and servers
    ├── api_server.py            # ▶ Upstream HTTP API (Kui/Uvicorn): /v1/tts, /v1/health, ...
    ├── api_server_2.py          # [fork] identical copy of api_server.py
    ├── api_client.py            # [fork-modified] CLI client for /v1/tts, always writes to a file
    ├── run_webui.py             # ▶ [fork-modified] Gradio WebUI, launched with share=True
    ├── download_models.py       # Upstream Windows-installer helper: model files + FFmpeg/ASR binaries
    ├── vqgan/                   # extract_vq.py (tokens), inference.py (encode/decode audio), create_train_split.py
    ├── llama/                   # build_dataset.py, generate.py, merge_lora.py, quantize.py, ...
    ├── server/                  # API internals: routes (views.py), args (api_utils.py), model manager
    ├── inference_engine/        # Shared TTS inference engine and reference loader
    ├── webui/, sensevoice/, whisper_asr.py     # WebUI pieces and ASR helpers
    └── __init__.py              # [fork] makes tools a package
```

Not committed (ignored): `checkpoints/` (model weights), `data/` (training audio and protos), `results/` (training runs), `reference_audio.wav`, `.gradio/`.

## File Reference

| File | Purpose | How / when to run |
|---|---|---|
| ▶ `server.py` | [fork] S3-backed TTS microservice | `python server.py` (listens on `0.0.0.0:8000`) |
| `help.ipynb` | [fork] Prepare the Hindi dataset into `data/<speaker>/` | Open in Jupyter and run the cells in order, after editing the hard-coded paths |
| `notes.txt` | [fork] Reference commands | Copy the commands from it, it is not executable |
| ▶ `fish_speech/train.py` | Train or fine-tune (Hydra) | `python fish_speech/train.py --config-name text2semantic_finetune ...` |
| `tools/vqgan/extract_vq.py` | Extract semantic tokens from `data/` | Before `build_dataset.py` |
| `tools/llama/build_dataset.py` | Pack `.npy` tokens + `.lab` text into `data/protos` | Before training |
| `tools/llama/merge_lora.py` | Merge a LoRA `.ckpt` into base weights | After training |
| ▶ `tools/run_webui.py` | Gradio WebUI for interactive TTS | `python -m tools.run_webui ...` |
| ▶ `tools/api_server.py` | Upstream HTTP API | `python -m tools.api_server --listen 0.0.0.0:8080 ...` |
| `tools/api_client.py` | CLI client for `/v1/tts` (used by `server.py`) | `python -m tools.api_client --url ... --text ...` |
| `tools/download_models.py` | Upstream helper for the Windows installer: downloads fish-speech-1.5 files plus Windows FFmpeg/ASR binaries | `python tools/download_models.py` (on Linux, prefer `huggingface-cli download`) |
| `inference.ipynb` | Upstream step-by-step inference notebook (references fish-speech-1.4) | Jupyter |
| `MODELS.json`, `API_FLAGS.txt` | Reference config | Read only (`server.py` does not load `MODELS.json`) |

## Getting Started

### Prerequisites

| Requirement | Notes |
|---|---|
| Linux + NVIDIA GPU with CUDA | Training uses `bf16-true` precision, so it needs a bf16-capable GPU |
| Python 3.10 (conda recommended) | As in the upstream install guide |
| `libsox-dev`, `ffmpeg`, `portaudio19-dev` | System libraries (`pyaudio` needs portaudio) |
| Hugging Face CLI | To download `fishaudio/fish-speech-1.5` |
| AWS credentials | Only for `server.py` |

### Clone and install

These steps follow the upstream Linux guide ([docs/en/index.md](docs/en/index.md)):

```bash
git clone https://github.com/SprshGupta/Fish_Speech.git
cd Fish_Speech

conda create -n fish-speech python=3.10
conda activate fish-speech
pip3 install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1
sudo apt install libsox-dev ffmpeg portaudio19-dev
pip3 install -e .[stable]
```

The extra packages for the fork's `server.py` are not listed in `pyproject.toml`, so install them separately:

```bash
pip install fastapi python-multipart boto3
```

### Download the base model

```bash
huggingface-cli download fishaudio/fish-speech-1.5 --local-dir checkpoints/fish-speech-1.5
```

### Environment variables

The fork's code reads no custom environment variables. `server.py` uses the default `boto3` credential chain.

| Variable | Required | Description |
|---|---|---|
| `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` | For `server.py` | AWS credentials (or use an instance role / `~/.aws/credentials`) |
| `AWS_DEFAULT_REGION` | Optional | S3 client region. Returned URLs assume `ap-south-1` |
| `HF_ENDPOINT` | Optional | Hugging Face mirror (upstream option) |
| `CUDA_ENABLED` | Docker only | `entrypoint.sh` adds `--device cpu` when this is not `true` |
| `GRADIO_SERVER_NAME` | Docker only | Set to `0.0.0.0` in the dockerfile so the WebUI is reachable |

The S3 output bucket is a hard-coded constant (`BUCKET_NAME` in `server.py`), not an environment variable. Change it before use.

## How to Run

Run everything from the repository root. The `python -m tools.*` commands rely on it.

### 1. Prepare the data (`help.ipynb`)

Edit the input and output paths in each cell, then run the cells in order. The result should look like this:

```text
data/
├── <speaker_id_1>/
│   ├── utt_0001.wav
│   ├── utt_0001.lab      # transcript
│   └── ...
└── <speaker_id_2>/ ...
```

### 2. Extract tokens and build the dataset (upstream, [docs/en/finetune.md](docs/en/finetune.md))

```bash
python tools/vqgan/extract_vq.py data \
    --num-workers 1 --batch-size 16 \
    --config-name "firefly_gan_vq" \
    --checkpoint-path "checkpoints/fish-speech-1.5/firefly-gan-vq-fsq-8x1024-21hz-generator.pth"

python tools/llama/build_dataset.py \
    --input "data" \
    --output "data/protos" \
    --text-extension .lab \
    --num-workers 16
```

### 3. LoRA fine-tune (`fish_speech/train.py`, from `notes.txt`)

```bash
python fish_speech/train.py --config-name text2semantic_finetune \
    project=h_train_4 \
    +lora@model.model.lora_config=r_8_alpha_16
```

Checkpoints are written to `results/h_train_4/checkpoints/`. With this fork's config (`max_steps: -1`, `max_epochs: -1`), training runs until you stop it.

### 4. Merge LoRA weights (`tools/llama/merge_lora.py`)

```bash
python tools/llama/merge_lora.py \
    --lora-config r_8_alpha_16 \
    --base-weight checkpoints/fish-speech-1.5 \
    --lora-weight results/h_train_4/checkpoints/<step_file>.ckpt \
    --output checkpoints/fish-speech-h_train_4-<step>/
```

### 5. Inference: WebUI (`tools/run_webui.py`)

```bash
python -m tools.run_webui \
    --llama-checkpoint-path "checkpoints/fish-speech-h_train_4-<step>" \
    --decoder-checkpoint-path "checkpoints/fish-speech-1.5/firefly-gan-vq-fsq-8x1024-21hz-generator.pth" \
    --decoder-config-name firefly_gan_vq
```

### 6. Inference: HTTP API (`tools/api_server.py`)

```bash
python -m tools.api_server \
    --listen 0.0.0.0:8081 \
    --llama-checkpoint-path "checkpoints/fish-speech-h_train_4-<step>" \
    --decoder-checkpoint-path "checkpoints/fish-speech-1.5/firefly-gan-vq-fsq-8x1024-21hz-generator.pth" \
    --decoder-config-name firefly_gan_vq
# optional: --api-key <token> to require "Authorization: Bearer <token>"
```

Client call (the fork's `api_client.py` always saves to `<output>.<format>`):

```bash
python -m tools.api_client \
    --url http://127.0.0.1:8081/v1/tts \
    --text "नमस्ते, आप कैसे हैं?" \
    --reference_audio ref.wav \
    --reference_text "transcript of ref.wav" \
    --output out --format wav
```

### 7. S3 service (`server.py`, prototype)

```bash
python server.py     # Uvicorn on 0.0.0.0:8000
```

### Docker (upstream)

```bash
docker build -t fish-speech -f dockerfile .
docker run --gpus all -p 7860:7860 fish-speech      # WebUI on :7860

docker compose -f docker-compose.dev.yml up -d       # dev container (GPU), repo mounted at /exp
```

The Docker images run the upstream WebUI. They do not include `server.py` or its extra dependencies.

There is no test suite or Makefile in this repository.

## Usage / API Reference

### Fork service: `server.py`

| Method | Path | Description |
|---|---|---|
| POST | `/generate-audio/` | Clone the voice in an S3 reference clip, synthesise `text`, upload the WAV to S3, return its URL |

Form fields (`multipart/form-data` or `application/x-www-form-urlencoded`), all required:

| Field | Description |
|---|---|
| `text` | Text to synthesise |
| `reference_audio_s3` | `s3://bucket/key.wav` reference voice clip |
| `reference_audio_text` | Transcript of the reference clip |
| `model` | Model label (for example `V1` / `V2`). Accepted but currently unused |
| `checkpoint_path` | `s3://bucket/.../<checkpoint_folder>` containing `config.json`, `model.pth`, `special_tokens.json`, `tokenizer.tiktoken`. Downloaded into `checkpoints/<checkpoint_folder>` if missing |

Example:

```bash
curl -X POST http://localhost:8000/generate-audio/ \
  -F 'text=नमस्ते, आपका स्वागत है।' \
  -F 'reference_audio_s3=s3://<bucket>/refs/speaker.wav' \
  -F 'reference_audio_text=<transcript of the reference clip>' \
  -F 'model=V2' \
  -F 'checkpoint_path=s3://<bucket>/checkpoints/fish-speech-h_train_4-55k'
```

Response:

```json
{ "s3_url": "https://<BUCKET_NAME>.s3.ap-south-1.amazonaws.com/fish_speech_audios/<uuid>.wav" }
```

Errors are returned as HTTP 400 (bad S3 path or download failure) or 500 (generation or upload failure) with a `detail` message.

### Upstream API server: `tools/api_server.py`

| Method | Path | Description |
|---|---|---|
| POST | `/v1/tts` | Text to speech (optionally with reference audio/text or `reference_id`) |
| POST | `/v1/health` | Health check |
| POST | `/v1/vqgan/encode` | Encode audio to VQ tokens |
| POST | `/v1/vqgan/decode` | Decode VQ tokens to audio |
| POST | `/v1/asr` | Speech recognition (needs `--load-asr-model`) |
| POST | `/v1/chat` | Agent mode (`--mode agent`) |

See the [upstream inference docs](docs/en/inference.md) for request schemas.

## Configuration

| File | Key options |
|---|---|
| `fish_speech/configs/text2semantic_finetune.yaml` | `pretrained_ckpt_path: checkpoints/fish-speech-1.5`, `max_length: 4096`, `trainer.max_steps: -1`, `trainer.max_epochs: -1` (fork), `precision: bf16-true`, `val_check_interval: 100`, `data.batch_size: 4`, AdamW `lr: 1e-4`, `train_dataset.proto_files: [data/protos]` |
| `fish_speech/configs/lora/r_8_alpha_16.yaml` | `r: 8`, `lora_alpha: 16`, `lora_dropout: 0.01` |
| `MODELS.json` | `V1` port 8080 / `fish-speech-1.5`, `V2` port 8081 / `fish-speech-h_train_4-55k` |
| `API_FLAGS.txt` | `--api --listen 0.0.0.0:8080` with base checkpoint and `firefly_gan_vq` decoder |
| `server.py` constants | `BUCKET_NAME` (output bucket), output prefix `fish_speech_audios/`, port range 8500-8600, decoder checkpoint path |
| `tools/server/api_utils.py` | API server flags: `--mode`, `--listen`, `--device`, `--half`, `--compile`, `--workers`, `--api-key`, `--max-text-length` |

## Deployment

Upstream ships a `dockerfile` (two-stage build that downloads `fishaudio/fish-speech-1.5` into the image and runs the WebUI on port 7860), `dockerfile.dev`, `docker-compose.dev.yml`, and GitHub Actions workflows under `.github/workflows/` (Docker image build, docs, stale issues). Those workflows target upstream's registries and docs site, so disable them in this fork if GitHub Actions is enabled.

`server.py` has no Dockerfile of its own. It was run directly on a GPU VM.

## Troubleshooting / Notes

`server.py` is an unfinished prototype. These issues come from reading the code:

- **`port` is used before it is assigned.** `server_url = f"http://127.0.0.1:{port}/v1/tts"` runs before the port loop, and the computed `use_port` is never used. Requests therefore fail with an `UnboundLocalError`, which is returned as HTTP 500. Build `server_url` after choosing the port, and remember the port for checkpoints that already exist locally.
- **Partial checkpoint download.** The download loop iterates over `page["Contents"]` from the *last* paginator page only, so a folder with more than 1,000 objects would be downloaded incompletely.
- **A server is started only for newly downloaded checkpoints.** If the folder already exists locally, no API server is started for it.
- **Shared temp file.** `reference_audio.wav` is a fixed filename, so concurrent requests overwrite each other.
- **Hard-coded values.** Output bucket, region in the returned URL (`ap-south-1`) and decoder path are constants in the file.

Other notes:

- `help.ipynb` contains absolute paths from the original training machine. Edit them before running. The notebook *moves* files (`shutil.move`) rather than copying them.
- `inference.ipynb` is the upstream notebook and still points at `fish-speech-1.4`.
- `tools/run_webui.py` uses `share=True`, which creates a public Gradio URL. Remove it for private use.
- `pyproject.toml` declares `license = "CC BY-NC-SA 4.0"`, while `LICENSE` is Apache 2.0. Both are inherited from upstream (code under Apache 2.0, weights under CC-BY-NC-SA-4.0).

## Credits and License

- **Fish Speech** by Fish Audio and contributors: [github.com/fishaudio/fish-speech](https://github.com/fishaudio/fish-speech). Docs: [speech.fish.audio](https://speech.fish.audio/). Model: [`fishaudio/fish-speech-1.5`](https://huggingface.co/fishaudio/fish-speech-1.5).
- **Code license:** Apache License 2.0 (see [LICENSE](LICENSE)). The upstream copyright belongs to the Fish Audio team and contributors. This fork's modifications are released under the same license.
- **Model weights license:** at this snapshot, upstream released all Fish Speech weights under **CC-BY-NC-SA-4.0**. That means **non-commercial use only**, with attribution, and derivatives (including LoRA-fine-tuned or merged checkpoints) must be shared under the same terms. Check upstream for the current terms before using any checkpoint.
- **Training data:** `fixed_Again.json` is metadata derived from a third-party Hindi speech corpus. Check that dataset's own license before redistributing the metadata or any model trained on it.
- **Responsible use:** as upstream states, the authors take no responsibility for illegal use of this codebase. Only clone voices you have permission to use.

If you use Fish Speech, cite the upstream paper:

```bibtex
@misc{fish-speech-v1.4,
      title={Fish-Speech: Leveraging Large Language Models for Advanced Multilingual Text-to-Speech Synthesis},
      author={Shijia Liao and Yuxuan Wang and Tianyu Li and Yifan Cheng and Ruoyi Zhang and Rongzhi Zhou and Yijin Xing},
      year={2024},
      eprint={2411.01156},
      archivePrefix={arXiv},
      primaryClass={cs.SD},
      url={https://arxiv.org/abs/2411.01156},
}
```
