from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from urllib.request import urlopen

import librosa
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import soundfile as sf
import streamlit as st
import torch
import torchaudio
from avex import load_model
from datasets import Audio, load_dataset

HF_MODEL_REPOS = [
    "EarthSpeciesProject/esp-aves2-sl-beats-all",
    "EarthSpeciesProject/esp-aves2-eat-all",
    "EarthSpeciesProject/esp-aves2-eat-bio",
    "EarthSpeciesProject/esp-aves2-effnetb0-all",
    "EarthSpeciesProject/esp-aves2-effnetb0-audioset",
    "EarthSpeciesProject/esp-aves2-effnetb0-bio",
    "EarthSpeciesProject/esp-aves2-naturelm-audio-v1-beats",
    "EarthSpeciesProject/esp-aves2-sl-beats-bio",
    "EarthSpeciesProject/esp-aves2-sl-eat-all-ssl-all",
    "EarthSpeciesProject/esp-aves2-sl-eat-bio-ssl-all",
]

EAT_MODEL_REPOS = [m for m in HF_MODEL_REPOS if "-eat-" in m.split("/", maxsplit=1)[1]]
DEFAULT_MODEL_REPO = "EarthSpeciesProject/esp-aves2-eat-all"

HF_DATASET_ID = "EarthSpeciesProject/NatureLM-audio-training"
HF_ROWS_TO_QUERY = 100
CACHE_DIR = Path("app/.hf_audio_cache")


def to_avex_model_name(hf_repo_id: str) -> str:
    model_slug = hf_repo_id.split("/", maxsplit=1)[1]
    return model_slug.replace("-", "_")


def short_model_label(hf_repo_id: str) -> str:
    return hf_repo_id.split("/", maxsplit=1)[1]


def _metadata_url(row: dict[str, Any]) -> str | None:
    metadata = row.get("metadata")
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except Exception:
            metadata = None
    if isinstance(metadata, dict):
        url = metadata.get("url")
        if isinstance(url, str) and url.strip():
            return url.strip()
    return None


@st.cache_data(show_spinner=False)
def get_hf_rows(dataset_id: str, n_rows: int) -> list[dict[str, Any]]:
    ds = load_dataset(dataset_id, split="train", streaming=True)
    # Avoid decoding the audio feature while streaming metadata.
    try:
        ds = ds.cast_column("audio", Audio(decode=False))
    except Exception:
        pass

    rows: list[dict[str, Any]] = []
    scanned = 0
    for row in ds:
        scanned += 1
        url = _metadata_url(row)
        if not url:
            continue
        file_name = str(row.get("file_name") or f"row_{scanned}")
        rows.append(
            {
                "row_idx": scanned,
                "file_name": file_name,
                "url": url,
            }
        )
        if len(rows) >= n_rows:
            break
    return rows


def _cached_audio_path(url: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    url_path = urlsplit(url).path
    suffix = Path(url_path).suffix if Path(url_path).suffix else ".bin"
    key = hashlib.sha1(url.encode("utf-8")).hexdigest()
    return CACHE_DIR / f"{key}{suffix}"


def fetch_audio_to_cache(url: str) -> Path:
    target = _cached_audio_path(url)
    if target.exists() and target.stat().st_size > 0:
        return target
    with urlopen(url, timeout=30) as resp:
        data = resp.read()
    target.write_bytes(data)
    return target


def load_audio_16k_mono(audio_path: Path, target_sr: int = 16000, max_seconds: int | None = None) -> torch.Tensor:
    last_error: Exception | None = None
    try:
        wav_np, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        wav = torch.from_numpy(wav_np.T)
    except Exception as exc_sf:
        last_error = exc_sf
        try:
            wav_np, sr = librosa.load(str(audio_path), sr=None, mono=False)
            if wav_np.ndim == 1:
                wav_np = wav_np[None, :]
            wav = torch.from_numpy(wav_np).float()
        except Exception as exc_librosa:
            last_error = exc_librosa
            try:
                wav, sr = torchaudio.load(str(audio_path))
            except Exception as exc_ta:
                raise RuntimeError(
                    f"Failed to decode {audio_path} with soundfile/librosa/torchaudio. Last error: {exc_ta}"
                ) from last_error

    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    if max_seconds is not None:
        wav = wav[:, : target_sr * max_seconds]
    return wav.squeeze(0).unsqueeze(0)


@st.cache_resource(show_spinner=False)
def get_model(model_repo_id: str, device: str) -> Any:
    model_name = to_avex_model_name(model_repo_id)
    model = load_model(model_name, device=device, return_features_only=True)
    model.eval()
    return model


@dataclass
class ForwardArtifacts:
    x: torch.Tensor
    frontend: torch.Tensor
    local_proj: torch.Tensor
    local_encoder: torch.Tensor
    residual_by_layer: dict[int, torch.Tensor]


def extract_tensor(v: Any) -> torch.Tensor | None:
    if isinstance(v, torch.Tensor):
        return v.detach().cpu()
    if isinstance(v, (list, tuple)):
        for item in v:
            t = extract_tensor(item)
            if t is not None:
                return t
    if isinstance(v, dict):
        for item in v.values():
            t = extract_tensor(item)
            if t is not None:
                return t
    return None


def run_forward_with_hooks(model: Any, x: torch.Tensor) -> ForwardArtifacts:
    captures: dict[str, Any] = {}
    name_to_module = dict(model.named_modules())

    if "backbone.model.local_encoder.proj" not in name_to_module:
        raise RuntimeError("Could not find backbone.model.local_encoder.proj")
    if "backbone.model.local_encoder" not in name_to_module:
        raise RuntimeError("Could not find backbone.model.local_encoder")

    local_proj_mod = name_to_module["backbone.model.local_encoder.proj"]
    local_encoder_mod = name_to_module["backbone.model.local_encoder"]

    residual_modules: list[tuple[int, Any]] = []
    for name, module in name_to_module.items():
        if name.startswith("backbone.model.blocks."):
            try:
                idx = int(name.split(".")[-1])
            except ValueError:
                continue
            residual_modules.append((idx, module))
    residual_modules.sort(key=lambda t: t[0])

    hooks = []

    def hook_local_proj(_m: Any, _inp: Any, out: Any) -> None:
        if isinstance(out, torch.Tensor):
            captures["local_proj"] = out.detach().cpu()

    def hook_local_encoder(_m: Any, _inp: Any, out: Any) -> None:
        t = extract_tensor(out)
        if t is not None:
            captures["local_encoder"] = t.detach().cpu()

    hooks.append(local_proj_mod.register_forward_hook(hook_local_proj))
    hooks.append(local_encoder_mod.register_forward_hook(hook_local_encoder))

    residual_by_layer: dict[int, torch.Tensor] = {}
    for idx, module in residual_modules:
        def make_hook(layer_idx: int):
            def _hook(_m: Any, _inp: Any, out: Any) -> None:
                t = extract_tensor(out)
                if t is not None:
                    residual_by_layer[layer_idx] = t.detach().cpu()

            return _hook

        hooks.append(module.register_forward_hook(make_hook(idx)))

    with torch.no_grad():
        frontend = model.process_audio(x).detach().cpu()
        _ = model(x)

    for h in hooks:
        h.remove()

    return ForwardArtifacts(
        x=x.detach().cpu(),
        frontend=frontend,
        local_proj=captures["local_proj"],
        local_encoder=captures["local_encoder"],
        residual_by_layer=residual_by_layer,
    )


def render_audio_player(audio_path: Path) -> None:
    st.subheader("Audio playback")
    try:
        st.audio(audio_path.read_bytes())
        st.caption(str(audio_path))
    except Exception as exc:
        st.warning(f"Could not load audio for playback: {exc}")


def render_waveform(x: torch.Tensor, sr: int) -> None:
    samples = x[0].numpy()
    time_s = np.arange(samples.shape[0]) / sr
    fig = px.line(
        x=time_s,
        y=samples,
        labels={"x": "Time (s)", "y": "Amplitude"},
        title=f"Model input waveform x (shape={tuple(x.shape)})",
    )
    st.plotly_chart(fig, use_container_width=True)


def render_frontend(frontend: torch.Tensor) -> None:
    fb = frontend[0].numpy().T
    fig = px.imshow(
        fb,
        origin="lower",
        aspect="auto",
        labels={"x": "Frame index", "y": "Mel bin", "color": "Value"},
        title=f"AVEX frontend log-mel filterbank (shown={tuple(fb.shape)}, raw={tuple(frontend.shape)})",
        color_continuous_scale="viridis",
    )
    st.plotly_chart(fig, use_container_width=True)


def render_local_proj(local_proj: torch.Tensor) -> None:
    proj = local_proj[0].numpy()  # [768, 64, 8]
    patch_idx_1based = st.slider(
        "Select patch to display",
        min_value=1,
        max_value=int(proj.shape[2]),
        value=1,
        step=1,
        key="local_proj_patch_idx_hf",
    )
    patch_view = proj[:, :, patch_idx_1based - 1].T  # [64, 768]
    fig = px.imshow(
        patch_view,
        origin="lower",
        aspect="auto",
        labels={"x": "Embedding dimension (768)", "y": "Patch axis (64)", "color": "Activation"},
        title=(
            "Local encoder patch projection "
            f"(selected patch={patch_idx_1based}, slice shape={tuple(patch_view.shape)}, raw={tuple(local_proj.shape)})"
        ),
        color_continuous_scale="RdBu_r",
    )
    fig.update_coloraxes(cmid=0.0)
    st.plotly_chart(fig, use_container_width=True)


def render_local_encoder(local_encoder: torch.Tensor) -> None:
    mat = local_encoder[0].numpy() if local_encoder.ndim == 3 else local_encoder.numpy()
    fig = px.imshow(
        mat,
        origin="lower",
        aspect="auto",
        labels={"x": "Embedding dimension (768)", "y": "Token axis (T)", "color": "Activation"},
        title=f"Local encoder full output (T x D view, shown shape={tuple(mat.shape)}, raw={tuple(local_encoder.shape)})",
        color_continuous_scale="RdBu_r",
    )
    fig.update_coloraxes(cmid=0.0)
    fig.update_layout(height=900)
    st.plotly_chart(fig, use_container_width=True)


def render_residual_pca(residual_by_layer: dict[int, torch.Tensor]) -> None:
    per_layer: list[tuple[int, pd.DataFrame]] = []
    for layer_idx in sorted(residual_by_layer.keys()):
        t = residual_by_layer[layer_idx]
        if t.ndim == 3:
            mat = t[0].float()
        elif t.ndim == 2:
            mat = t.float()
        else:
            continue
        if mat.shape[0] < 2 or mat.shape[1] < 2:
            continue
        mat = mat - mat.mean(dim=0, keepdim=True)
        u, s, _v = torch.linalg.svd(mat, full_matrices=False)
        z = (u[:, :2] * s[:2]).cpu().numpy()
        per_layer.append(
            (
                layer_idx,
                pd.DataFrame({"pc1": z[:, 0], "pc2": z[:, 1], "token_idx": np.arange(z.shape[0])}),
            )
        )

    if not per_layer:
        st.warning("No residual layers with valid PCA inputs were captured.")
        return

    st.subheader("Residual stream PCA (2D), one plot per layer")
    cols = st.columns(3)
    for i, (layer_idx, df) in enumerate(per_layer):
        show_scale = (i % 3) == 2
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=df["pc1"],
                y=df["pc2"],
                mode="markers",
                marker={
                    "size": 7,
                    "opacity": 0.85,
                    "color": df["token_idx"],
                    "colorscale": "Turbo",
                    "showscale": show_scale,
                    "colorbar": {"title": "token_idx"},
                },
                text=[f"token_idx={t}" for t in df["token_idx"]],
                hovertemplate="pc1=%{x:.3f}<br>pc2=%{y:.3f}<br>%{text}<extra></extra>",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=df["pc1"],
                y=df["pc2"],
                mode="lines",
                line={"width": 0.6, "color": "rgba(120,170,220,0.35)"},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.update_layout(
            title=f"Layer {layer_idx} PCA (tokens={len(df)})",
            xaxis_title="pc1",
            yaxis_title="pc2",
            template="plotly_dark",
            margin={"l": 40, "r": 10, "t": 50, "b": 40},
        )
        with cols[i % 3]:
            st.plotly_chart(fig, use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="EAT HF Single-File Explorer", layout="wide")
    st.title("EAT HF Single-File Explorer")
    st.caption(
        "Inspect one HF dataset sample through the EAT pipeline: waveform, AVEX frontend, "
        "local encoder views, and optional residual-layer PCA."
    )

    with st.sidebar:
        st.header("Inputs")
        model_repo = st.selectbox(
            "Select model",
            EAT_MODEL_REPOS,
            index=EAT_MODEL_REPOS.index(DEFAULT_MODEL_REPO),
            format_func=short_model_label,
            key="model_repo_hf",
        )
        device = "cpu"
        max_seconds = st.slider("Max seconds (0 = full)", min_value=0, max_value=100, value=60, step=1, key="max_s_hf")
        rows = get_hf_rows(HF_DATASET_ID, HF_ROWS_TO_QUERY)
        if not rows:
            st.error("No dataset rows with audio URLs found.")
            return
        labels = [f"{r['row_idx']:05d} | {Path(r['file_name']).name}" for r in rows]
        sel = st.selectbox("Select HF dataset row", list(range(len(rows))), format_func=lambda i: labels[i], key="hf_row_sel")
        run_btn = st.button("Run analysis", type="primary", key="run_hf")

    if run_btn:
        row = rows[sel]
        url = row["url"]
        max_s = None if int(max_seconds) == 0 else int(max_seconds)
        target_sr = 16000

        try:
            cached_path = fetch_audio_to_cache(url)
            x = load_audio_16k_mono(cached_path, target_sr=target_sr, max_seconds=max_s).to(device)
            model = get_model(model_repo, device)
            artifacts = run_forward_with_hooks(model, x)
            st.session_state["hf_artifacts"] = artifacts
            st.session_state["hf_audio_path"] = str(cached_path)
            st.session_state["hf_model_repo"] = model_repo
            st.session_state["hf_target_sr"] = target_sr
            st.session_state["hf_show_pca"] = False
        except Exception as exc:
            st.exception(exc)
            return

    if "hf_artifacts" not in st.session_state:
        st.info("Select a dataset row and click `Run analysis`.")
        return

    artifacts: ForwardArtifacts = st.session_state["hf_artifacts"]
    target_sr = st.session_state["hf_target_sr"]
    st.success(f"Loaded cached sample `{st.session_state['hf_audio_path']}` and ran `{st.session_state['hf_model_repo']}`")

    render_audio_player(Path(st.session_state["hf_audio_path"]))

    c1, c2 = st.columns(2)
    with c1:
        render_waveform(artifacts.x, target_sr)
    with c2:
        render_frontend(artifacts.frontend)

    render_local_proj(artifacts.local_proj)
    render_local_encoder(artifacts.local_encoder)

    if st.button("Generate PCA plots", type="secondary", key="gen_pca_hf"):
        st.session_state["hf_show_pca"] = True
    if st.session_state.get("hf_show_pca", False):
        render_residual_pca(artifacts.residual_by_layer)


if __name__ == "__main__":
    main()
