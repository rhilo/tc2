#!/usr/bin/env python3
"""JoyCaption Alpha Two captioning pipeline for FLUX LoRA training datasets."""

from __future__ import annotations

import argparse
import gc
import multiprocessing as mp
import queue
import sys
from pathlib import Path
from typing import Iterator, Sequence

import torch
import torchvision.transforms.functional as TVF
from PIL import Image
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn
from transformers import AutoTokenizer, LlavaForConditionalGeneration

MODEL_NAME = "fancyfeast/llama-joycaption-alpha-two-hf-llava"
JOYCAPTION_IMAGE_SIZE = (384, 384)
SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png"}

SYSTEM_PROMPT = (
    "You are a helpful image captioner. Write pure descriptive prose focusing on "
    "textiles, hair structures, stance, background environment, and lighting. "
    "Do not invent personal identification names."
)
USER_PROMPT = (
    "Write a long descriptive caption for this image in a formal tone. "
    "Describe only what is visible."
)

console = Console(stderr=True)


class CaptionError(Exception):
    """Raised when captioning cannot continue safely."""


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate JoyCaption Alpha Two captions for a cleaned dataset.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Directory containing cleaned training images.",
    )
    parser.add_argument(
        "--trigger",
        type=str,
        required=True,
        help="Trigger token prepended to every caption file.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate captions even when a matching .txt file already exists.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=300,
        help="Maximum tokens to generate per image.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Images processed per GPU generation call.",
    )
    parser.add_argument(
        "--devices",
        type=str,
        default="all",
        help="CUDA device indexes to use, for example '0,1', or 'all'.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=MODEL_NAME,
        help=f"Hugging Face captioning model id (default: {MODEL_NAME}).",
    )
    return parser.parse_args(argv)


def validate_dataset(dataset_dir: Path) -> None:
    if not dataset_dir.is_dir():
        raise CaptionError(f"Dataset directory not found: {dataset_dir}")


def resolve_cuda_devices(devices: str) -> list[int]:
    if not torch.cuda.is_available():
        raise CaptionError("CUDA is required for JoyCaption inference but no GPU was detected.")
    device_count = torch.cuda.device_count()
    requested = devices.strip().lower()
    if requested == "all":
        return list(range(device_count))

    device_ids: list[int] = []
    for raw_device in requested.split(","):
        raw_device = raw_device.strip()
        if not raw_device:
            continue
        try:
            device_id = int(raw_device)
        except ValueError as exc:
            raise CaptionError(f"Invalid CUDA device id: {raw_device}") from exc
        if device_id < 0 or device_id >= device_count:
            raise CaptionError(
                f"CUDA device {device_id} unavailable; detected {device_count} device(s)."
            )
        if device_id not in device_ids:
            device_ids.append(device_id)

    if not device_ids:
        raise CaptionError("No CUDA devices selected.")
    return device_ids


def configure_torch_runtime() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except AttributeError:
        pass


def list_images(dataset_dir: Path) -> list[Path]:
    images = [
        path
        for path in sorted(dataset_dir.iterdir())
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    ]
    if not images:
        raise CaptionError(f"No supported images found in dataset: {dataset_dir}")
    return images


def load_model(model_name: str, device_id: int) -> tuple[AutoTokenizer, LlavaForConditionalGeneration]:
    configure_torch_runtime()
    torch.cuda.set_device(device_id)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = LlavaForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.to(torch.device(f"cuda:{device_id}"))
    model.eval()
    return tokenizer, model


def preprocess_images(image_paths: Sequence[Path], device: torch.device) -> torch.Tensor:
    pixel_batches: list[torch.Tensor] = []
    for image_path in image_paths:
        with Image.open(image_path) as image:
            if image.size != JOYCAPTION_IMAGE_SIZE:
                image = image.resize(JOYCAPTION_IMAGE_SIZE, Image.LANCZOS)
            image = image.convert("RGB")
            pixel_values = TVF.pil_to_tensor(image)
        pixel_values = pixel_values / 255.0
        pixel_values = TVF.normalize(pixel_values, [0.5], [0.5])
        pixel_batches.append(pixel_values.to(torch.bfloat16))
    return torch.stack(pixel_batches, dim=0).to(device, non_blocking=True)


def build_input_ids(
    tokenizer: AutoTokenizer,
    model: LlavaForConditionalGeneration,
) -> tuple[torch.Tensor, torch.Tensor]:
    conversation = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT},
    ]
    conversation_string = tokenizer.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=True,
    )
    conversation_tokens = tokenizer.encode(
        conversation_string,
        add_special_tokens=False,
        truncation=False,
    )

    input_tokens: list[int] = []
    for token in conversation_tokens:
        if token == model.config.image_token_index:
            input_tokens.extend(
                [model.config.image_token_index] * model.config.image_seq_length
            )
        else:
            input_tokens.append(token)

    input_ids = torch.tensor(input_tokens, dtype=torch.long).unsqueeze(0)
    attention_mask = torch.ones_like(input_ids)
    return input_ids, attention_mask


def generate_captions(
    model: LlavaForConditionalGeneration,
    tokenizer: AutoTokenizer,
    image_paths: Sequence[Path],
    device: torch.device,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    max_new_tokens: int,
) -> list[str]:
    batch_size = len(image_paths)
    pixel_values = preprocess_images(image_paths, device)
    batch_input_ids = input_ids.repeat(batch_size, 1).to(device, non_blocking=True)
    batch_attention_mask = attention_mask.repeat(batch_size, 1).to(device, non_blocking=True)

    with torch.inference_mode():
        generated_ids = model.generate(
            input_ids=batch_input_ids,
            pixel_values=pixel_values,
            attention_mask=batch_attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            suppress_tokens=None,
            use_cache=True,
        )

    captions: list[str] = []
    prompt_length = batch_input_ids.shape[1]
    for generated_row in generated_ids:
        generated_row = generated_row[prompt_length:]
        caption = tokenizer.decode(
            generated_row,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        captions.append(caption.strip())
    return captions


def format_caption(trigger_word: str, caption_body: str) -> str:
    cleaned = " ".join(caption_body.split())
    return f"{trigger_word}, {cleaned}"


def write_caption(image_path: Path, trigger_word: str, caption_body: str) -> Path:
    caption_path = image_path.with_suffix(".txt")
    caption_path.write_text(format_caption(trigger_word, caption_body) + "\n", encoding="utf-8")
    return caption_path


def batched(paths: Sequence[Path], batch_size: int) -> Iterator[Sequence[Path]]:
    for index in range(0, len(paths), batch_size):
        yield paths[index : index + batch_size]


def caption_worker(
    device_id: int,
    image_paths: Sequence[str],
    trigger_word: str,
    max_new_tokens: int,
    batch_size: int,
    model_name: str,
    progress_queue: mp.Queue,
) -> None:
    device = torch.device(f"cuda:{device_id}")
    try:
        tokenizer, model = load_model(model_name, device_id)
        input_ids, attention_mask = build_input_ids(tokenizer, model)
        written = 0

        paths = [Path(image_path) for image_path in image_paths]
        for batch_paths in batched(paths, batch_size):
            captions = generate_captions(
                model,
                tokenizer,
                batch_paths,
                device,
                input_ids,
                attention_mask,
                max_new_tokens,
            )
            for image_path, caption_body in zip(batch_paths, captions, strict=True):
                write_caption(image_path, trigger_word, caption_body)
            written += len(batch_paths)
            progress_queue.put(("progress", device_id, len(batch_paths)))

        progress_queue.put(("done", device_id, written))
    except Exception as exc:  # noqa: BLE001
        progress_queue.put(("error", device_id, repr(exc)))
    finally:
        torch.cuda.empty_cache()
        gc.collect()


def stop_processes(processes: Sequence[mp.Process]) -> None:
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join()


def shard_images(images: Sequence[Path], device_count: int) -> list[list[str]]:
    shards: list[list[str]] = [[] for _ in range(device_count)]
    for index, image_path in enumerate(images):
        shards[index % device_count].append(str(image_path))
    return shards


def caption_dataset(
    images: Sequence[Path],
    trigger_word: str,
    overwrite: bool,
    max_new_tokens: int,
    batch_size: int,
    devices: str,
    model_name: str,
) -> tuple[int, int]:
    if batch_size < 1:
        raise CaptionError("--batch-size must be at least 1.")
    if max_new_tokens < 1:
        raise CaptionError("--max-new-tokens must be at least 1.")
    if not model_name:
        raise CaptionError("--model-name must not be empty.")

    device_ids = resolve_cuda_devices(devices)
    pending_images: list[Path] = []
    skipped = 0
    for image_path in images:
        caption_path = image_path.with_suffix(".txt")
        if caption_path.exists() and not overwrite:
            skipped += 1
        else:
            pending_images.append(image_path)

    if not pending_images:
        return 0, skipped

    active_device_ids = device_ids[: min(len(device_ids), len(pending_images))]
    shards = shard_images(pending_images, len(active_device_ids))

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    )

    ctx = mp.get_context("spawn")
    progress_queue = ctx.Queue()
    processes: list[mp.Process] = []

    with progress:
        task_id = progress.add_task(
            f"Captioning images on CUDA devices {active_device_ids}",
            total=len(pending_images),
        )
        for device_id, shard in zip(active_device_ids, shards, strict=True):
            process = ctx.Process(
                target=caption_worker,
                args=(
                    device_id,
                    shard,
                    trigger_word,
                    max_new_tokens,
                    batch_size,
                    model_name,
                    progress_queue,
                ),
            )
            process.start()
            processes.append(process)

        completed_workers = 0
        written = 0
        while completed_workers < len(processes):
            try:
                message = progress_queue.get(timeout=1.0)
            except queue.Empty:
                failed_processes = [
                    process
                    for process in processes
                    if process.exitcode not in (None, 0)
                ]
                if failed_processes:
                    stop_processes(processes)
                    failures = ", ".join(
                        f"pid {process.pid}: {process.exitcode}"
                        for process in failed_processes
                    )
                    raise CaptionError(f"Caption worker failed without an error message: {failures}")
                continue

            message_type = message[0]
            if message_type == "progress":
                _, _, completed = message
                progress.advance(task_id, advance=completed)
            elif message_type == "done":
                _, _, worker_written = message
                written += worker_written
                completed_workers += 1
            elif message_type == "error":
                _, device_id, error_text = message
                stop_processes(processes)
                raise CaptionError(f"Caption worker on cuda:{device_id} failed: {error_text}")

        for process in processes:
            process.join()
            if process.exitcode != 0:
                raise CaptionError(
                    f"Caption worker pid {process.pid} exited with code {process.exitcode}."
                )

    return written, skipped


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        validate_dataset(args.dataset)
        images = list_images(args.dataset)
        written, skipped = caption_dataset(
            images,
            args.trigger.strip(),
            args.overwrite,
            args.max_new_tokens,
            args.batch_size,
            args.devices,
            args.model_name.strip(),
        )
    except CaptionError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        return 1

    console.print(
        f"[green]Done.[/green] Wrote {written} captions. Skipped existing: {skipped}. "
        f"Dataset: {args.dataset}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
