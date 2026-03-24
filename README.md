# ESP AVES2 EAT Explorer

This repo contains a small Streamlit app for inspecting a single audio sample from the Hugging Face dataset `EarthSpeciesProject/NatureLM-audio-training` as it moves through an EAT model loaded via `avex`.

The app is designed for model introspection rather than batch inference. It lets you pick a dataset row, download and cache the source audio locally, run a forward pass, and visualize intermediate representations from the model.

Public app: https://aves2-eat-explorer.streamlit.app

## What The App Shows

- Audio playback for the selected sample
- The resampled mono waveform passed into the model
- The AVEX frontend log-mel filterbank
- The local encoder projection view
- The full local encoder activation map
- Optional 2D PCA plots for captured residual-layer activations

## Project Layout

- `eat_audio_activation_explorer.py`: the Streamlit app
- `pyproject.toml`: project metadata and Python dependencies
- `uv.lock`: locked dependency set for reproducible installs

## Requirements

- Python 3.12
- `uv`

The app depends on `avex`, PyTorch, Streamlit, Hugging Face `datasets`, and plotting/audio libraries declared in [`pyproject.toml`](/Users/rapsar/Documents/Repos/esp-aves2-eat-explorer/pyproject.toml).

## Setup

Install dependencies:

```bash
uv sync
```

If you have not installed dependencies yet, `uv sync` will create `.venv` and install everything from the lockfile.

## Run The App

```bash
uv run streamlit run eat_audio_activation_explorer.py
```

Then open the local Streamlit URL shown in the terminal.

## How It Works

1. The app streams rows from `EarthSpeciesProject/NatureLM-audio-training`.
2. It extracts audio URLs from row metadata and lets you choose one sample.
3. The selected file is downloaded into `app/.hf_audio_cache/`.
4. Audio is decoded, converted to mono, and resampled to 16 kHz.
5. An EAT model is loaded through `avex.load_model(..., return_features_only=True)`.
6. Forward hooks capture the frontend, local encoder projection, local encoder output, and residual block outputs for visualization.

## Notes

- The app currently forces inference on `cpu`.
- Audio downloads and model artifacts may require network access on first run.
- Cached audio files are stored under `app/.hf_audio_cache/`.
- `transformers` must stay below version 5 for the current `avex` EAT loading path. This repo pins `transformers<5` for that reason.

## Models

The UI currently offers these Earth Species Project model repos:

- `EarthSpeciesProject/esp-aves2-eat-all`
- `EarthSpeciesProject/esp-aves2-eat-bio`
- `EarthSpeciesProject/esp-aves2-sl-eat-all-ssl-all`
- `EarthSpeciesProject/esp-aves2-sl-eat-bio-ssl-all`

Internally, the app converts those Hugging Face repo IDs into the underscore-form model names expected by `avex`.
