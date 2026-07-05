# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

This repository currently contains only planning artifacts (`spec.md`, `environment.yml`, `.vscode/settings.json`) — no application code has been written yet. When implementing, follow the design described below rather than assuming existing conventions.

## Environment setup

The project uses a conda environment defined in `environment.yml`:

```bash
conda env create -f environment.yml
conda activate streamlit.env
```

Key dependencies (see `environment.yml` for exact pins): `python=3.12`, `streamlit=1.58.0`, `pytorch=2.12.0`, `torchvision=0.27.0`.

The VS Code Python interpreter is expected at `/opt/anaconda3/envs/streamlit.env/bin/python`.

Once a Streamlit entrypoint exists, run it with:

```bash
streamlit run <entrypoint>.py
```

## Product spec (`spec.md`)

This is a Streamlit application for neural style transfer between two user-supplied images:

- **Input**: user uploads two images and labels each as either the *content* image or the *style* image.
- **Configuration**: user sets pretrained model, number of transfer epochs, content weight, and style weight.
- **Output**: the style-transfer result is shown updating in real time as it optimizes, with a final download option.

## Architecture guidance

- Backend style-transfer logic must use `torchvision` pretrained models (e.g. VGG-based feature extractors), accessed through a **generic interface** that abstracts model-specific details — the spec explicitly calls for pluggable pretrained models rather than a hardcoded one. Design the model-loading/inference layer so a new torchvision backbone can be swapped in without changing the optimization loop or UI code.
- Keep the Streamlit UI layer (image upload, parameter widgets, progress/result display) separate from the style-transfer engine (model loading, loss computation, optimization loop) so the engine can be tested or reused independently of Streamlit.
- "Real-time" result presentation implies the optimization loop needs to yield/stream intermediate images back to the UI per epoch/iteration rather than blocking until completion.
