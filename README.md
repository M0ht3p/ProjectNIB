# Project NIB (Neural Ink Biometrics)

[![DOI](https://zenodo.org/badge/github/1493955455.svg)](https://doi.org/10.5281/zenodo.25126667)

A Python toolkit for handwritten text recognition (HTR) and handwriting style analysis, starting with line-level handwriting transcription powered by **TrOCR** (`microsoft/trocr-large-handwritten` and `microsoft/trocr-base-handwritten`).

## Features

- **Handwriting Transcription (HTR):** Converts line images of handwritten text into digital text using Vision Transformer / Transformer sequence models via Hugging Face `transformers`.
- **Single Image & Batch Folder Support:** Process a single line image or an entire directory of cropped lines in batches.
- **Automatic Device Selection:** Uses `cuda` or `mps` when available, falling back cleanly to `cpu`.
- **Plain-Text Output:** Saves line-by-line results to `transcriptions.txt` (or a custom output path).

## Requirements

- Python 3.9+
- Dependencies: `torch`, `transformers`, `pillow`

Install them with:

```bash
pip install torch transformers pillow
