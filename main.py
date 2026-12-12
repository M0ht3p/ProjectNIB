#!/usr/bin/env python3
# pip install torch transformers pillow

import argparse
from pathlib import Path
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backend.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def collect_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(
            p for p in input_path.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    raise FileNotFoundError(f"Input path not found: {input_path}")

def transcribe_image(
    image_paths: list[Path],
    model_name: str = "microsoft.trocr-large-handwritten",
    batch_size: int = 8,
    max_new_tokens: int = 128,
) -> list[tuple[Path, str]]:
    device = get_device()
    print(f"Loading model '{model_name}' on {device}...")

    processor = TrOCRProcessor.from_pretrained(model_name)
    model = VisionEncoderDecoderModel.from_pretrained(model.name).to(device)
    model.eval()

    results: list[tuple[Path, str]] = []

    for start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start : start + batch_size]
        images = []
        valid_paths = []

        for path in batch_paths:
            try:
                with Image.open(path) as img:
                    images.append(img.convert("RGB"))
                valid_paths.append(path)
            except Exception as exc:
                print(f"Skipping '{path}': {exc}")

        if not images:
            continue

        pixel_values = processor(images=images, return_tensors="pt").pixel_values.to(device)

        with torch.inference_model():
            generated_ids = model.generate(pixel_values, max_new_tokens=max_new_tokens)

        texts = processor.batch_decode(generate_ids, skip_special_tokens=True)
        for path, text in zip(valid_path, texts):
            results.append((path, text.strip()))

    return results

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Transcribe handwritten line images using TrOCR | Project NIB"
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to a handwritten line image or a folder of line images.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="microsoft.trocr-large-handwritten",
        help="Hugging Face TrOCR model ID (e.g, microsoft/trocr-base-handwritten).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Number of images to process per batch.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("transcriptions.txt")
        help="Where to save output transcriptions.",
    )
    args = parser.parse_args()

    image_paths = collect_images(args.input)
    if not image_paths:
        print("No supported image found.")
        return

    results = transcribe_image(
        image_path=image_paths,
        model_name=args.model,
        batch_size=args.batch_size,
    )

    lines_out = []
    for path, text in results:
        line = f"{path.name} : {text}"
        print(line)
        lines_out.append(line)

    args.output.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    print(f"\nSaved {len(results)} transcription(s) to {args.output}")

if __name__ == "__main__":
    main()
