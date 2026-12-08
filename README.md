# MouSSe

**Mo**del of **U**ncertainty for **S**peech **Se**paration — a single-stage,
flow-matching speech separator with a per-frame uncertainty (UQ) head and
adaptive UQ-guided classifier-free guidance.

This repository contains the MOUSSE training and evaluation code for
English–Korean (bilingual) MuSSeD. The separator is evaluated with a known
speaker count and supports mixtures of two, three, and four speakers.

## Examples

Each panel shows the input mixture (top) and, per source, the
ground-truth (left) vs. the model's separated mel-spectrogram (right),
across increasing speaker counts and overlap ratios.

| 2 speakers · 25% overlap | 3 speakers · 50% overlap | 4 speakers · 75% overlap |
|:---:|:---:|:---:|
| ![2-speaker separation example](assets/demos/2spk_ov25.png) | ![3-speaker separation example](assets/demos/3spk_ov50.png) | ![4-speaker separation example](assets/demos/4spk_ov75.png) |

## Repository layout

```
MOUSSE/
├── mousse/
│   ├── configs/
│   │   └── config.py
│   ├── models/
│   │   ├── audio_flow.py
│   │   ├── transformer.py
│   │   └── tensors.py
│   └── utils/
│       ├── audio.py
│       ├── misc.py
│       └── dataset/
│           ├── mussed.py
│           ├── generate_mussed.py
│           ├── generate_scp.py
│           └── scp/
├── training/
│   └── train.py
├── inference/
│   ├── eval.py
│   └── eval.sh
├── requirements.txt
└── LICENSE
```

All scripts are meant to be run from the repository root so that the `mousse` package is importable.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Versions in `requirements.txt` are pinned to those used for the paper. The
waveform-domain metrics load an external vocoder at runtime via
`torch.hub.load("ex3ndr/supervoice-vocoder", "bigvsan")`, so network access is
required the first time evaluation runs.

## Data

Training and evaluation read local WAVs from `.scp` manifests, with one path
per line. Mixture manifests are included in
[mousse/utils/dataset/scp/](mousse/utils/dataset/scp/).

```
scp/<N>spk/
  tt_mix_clean.scp   # mixtures; tt test, cv dev, tr train
  tt_s1.scp ...      # supply one matching source manifest per speaker
```

Generate matching mixture and source manifests from local WAV paths and JSON
metadata. Use the bundled mixture manifests to preserve the benchmark order.

```bash
python mousse/utils/dataset/generate_scp.py \
    --audio-root /path/to/mussed \
    --mix-scp-dir mousse/utils/dataset/scp \
    --out-dir /path/to/scp
```

Use the same `--audio-root` and pass the generated directory as `--scp-dir`
when training or evaluating. Omit `--mix-scp-dir` to enumerate mixtures in
`<split>/<N>spk/raw/` by filename. The generator reads JSONs from
`<split>/<N>spk/metadata/` by default. For metadata downloaded from
[Hugging Face](https://huggingface.co/datasets/syshim/MuSSeD-EnKo), pass
`--metadata-root /path/to/snapshot` to use its `<N>spk/metadata/<split>/` layout.
Each `wav_path` is relative to the split directory under `--audio-root`.

### Regenerating the mixtures

Generate MuSSeD from LibriTTS-R and the Korean multi-speaker corpus using
[generate_mussed.py](mousse/utils/dataset/generate_mussed.py).

```bash
python mousse/utils/dataset/generate_mussed.py \
    --libritts-root /path/to/libritts-r \
    --korean-train-root /path/to/korean/training \
    --korean-validation-root /path/to/korean/validation \
    --output-dir /path/to/mussed
```

The generator writes mixture WAVs under `<split>/<N>spk/raw/`, JSON metadata
in the Hugging Face format under `<split>/<N>spk/metadata/`, and the matching
source WAVs under `<split>/source/<N>spk/`. Generation requires PyDub and FFmpeg.

## Configuration

All audio and model hyper-parameters live in
[mousse/configs/config.py](mousse/configs/config.py) and are the single source
of truth for both training and evaluation:

| field | value |
|-------|-------|
| sample_rate | 16000 |
| n_mels / n_fft / hop / win | 100 / 1024 / 256 / 1024 |
| mel_norm / mel_scale | slaney / slaney |
| norm_mean / norm_std | -5.6395 / 5.0133 |
| transformer | 24 layers, 16 heads, dim 1024, ffn 4096 |

Evaluation seeds with the default `random.seed(42)`.

## Training

```bash
python training/train.py --scp-dir /path/to/scp --audio-root /path/to/mussed \
    --checkpoint /path/to/backbone.pt
```

> Note: `training/train.py` pins `CUDA_VISIBLE_DEVICES = "0"`. Change this value when selecting another GPU.
> Runs are logged to Weights & Biases under the project `mousse`.

## Evaluation

Run the driver from the repository root with the `CKPT` environment variable.

```bash
CKPT=/path/to/mousse-checkpoint.pt bash inference/eval.sh main \
    --scp-dir /path/to/scp --audio-root /path/to/mussed
```

Or call the evaluator directly.

```bash
python inference/eval.py \
    --ckpt /path/to/mousse-checkpoint.pt \
    --scp-dir /path/to/scp \
    --audio-root /path/to/mussed \
    --gpu 0 --cap 1300 \
    --out results/
```
