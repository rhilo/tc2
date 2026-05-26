#!/usr/bin/env python3
"""Intelligent dataset sanitizer: crop, blur-filter, and deduplicate training images."""

from __future__ import annotations

import argparse
import gc
import io
import multiprocessing as mp
import os
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import cv2
import imagehash
import numpy as np
from PIL import Image
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn

TARGET_WIDTH = 768
TARGET_HEIGHT = 1152
TARGET_ASPECT = TARGET_WIDTH / TARGET_HEIGHT
JPEG_QUALITY = 95
FACE_SHIFT_RATIO = 0.15
SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

console = Console(stderr=True)
DETECTOR: cv2.CascadeClassifier | None = None
PreprocessResult = tuple[str, str, str | None, bytes | None]
HashValue = int


class PreprocessError(Exception):
    """Raised when preprocessing cannot continue safely."""


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sanitize, crop, blur-filter, and deduplicate portrait training images.",
    )
    parser.add_argument(
        "--zip",
        type=Path,
        required=True,
        help="Path to a zip archive of raw source images.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory where cleaned JPEG assets are written.",
    )
    parser.add_argument(
        "--blur-threshold",
        type=float,
        default=80.0,
        help="Minimum Laplacian variance; images below this value are rejected.",
    )
    parser.add_argument(
        "--hash-threshold",
        type=int,
        default=5,
        help="Minimum Hamming distance between perceptual hashes to keep an image.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="CPU worker processes. Default 0 uses all detected vCPUs.",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=8,
        help="Images assigned to each worker per multiprocessing chunk.",
    )
    return parser.parse_args(argv)


def validate_inputs(zip_path: Path, output_dir: Path) -> None:
    if not zip_path.is_file():
        raise PreprocessError(f"Zip archive not found: {zip_path}")
    if not zipfile.is_zipfile(zip_path):
        raise PreprocessError(f"Path is not a valid zip archive: {zip_path}")
    output_dir.mkdir(parents=True, exist_ok=True)


def extract_zip(zip_path: Path, destination: Path) -> None:
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(destination)


def iter_image_paths(root: Path) -> Iterator[Path]:
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            yield path


def load_face_detector() -> cv2.CascadeClassifier:
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not cascade_path.is_file():
        raise PreprocessError(f"OpenCV face cascade not found: {cascade_path}")
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise PreprocessError("Failed to load OpenCV frontal face cascade.")
    return detector


def detect_primary_face(gray: np.ndarray, detector: cv2.CascadeClassifier) -> tuple[int, int, int, int] | None:
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(48, 48),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    if len(faces) == 0:
        return None
    areas = [int(w * h) for (_, _, w, h) in faces]
    index = int(np.argmax(areas))
    x, y, w, h = faces[index]
    return int(x), int(y), int(w), int(h)


def compute_crop_box(
    image_width: int,
    image_height: int,
    face: tuple[int, int, int, int] | None,
) -> tuple[int, int, int, int]:
    if image_width / image_height > TARGET_ASPECT:
        crop_height = image_height
        crop_width = int(round(crop_height * TARGET_ASPECT))
    else:
        crop_width = image_width
        crop_height = int(round(crop_width / TARGET_ASPECT))

    crop_width = min(crop_width, image_width)
    crop_height = min(crop_height, image_height)

    if face is not None:
        fx, fy, fw, fh = face
        center_x = fx + (fw / 2.0)
        center_y = fy + (fh / 2.0) + (FACE_SHIFT_RATIO * crop_height)
    else:
        center_x = image_width / 2.0
        center_y = image_height / 2.0

    left = int(round(center_x - (crop_width / 2.0)))
    top = int(round(center_y - (crop_height / 2.0)))

    left = max(0, min(left, image_width - crop_width))
    top = max(0, min(top, image_height - crop_height))
    right = left + crop_width
    bottom = top + crop_height
    return left, top, right, bottom


def laplacian_variance(image_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def crop_and_resize(image_bgr: np.ndarray, detector: cv2.CascadeClassifier) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    face = detect_primary_face(gray, detector)
    left, top, right, bottom = compute_crop_box(image_bgr.shape[1], image_bgr.shape[0], face)
    cropped = image_bgr[top:bottom, left:right]
    return cv2.resize(cropped, (TARGET_WIDTH, TARGET_HEIGHT), interpolation=cv2.INTER_LANCZOS4)


def image_hash_and_jpeg(image_bgr: np.ndarray) -> tuple[str, bytes]:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)
    perceptual_hash = imagehash.phash(pil_image)
    buffer = io.BytesIO()
    pil_image.save(buffer, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return str(perceptual_hash), buffer.getvalue()


def parse_hash(hash_text: str) -> HashValue:
    try:
        return int(hash_text, 16)
    except ValueError as exc:
        raise PreprocessError(f"Invalid perceptual hash returned by worker: {hash_text}") from exc


def hamming_distance(hash_a: HashValue, hash_b: HashValue) -> int:
    return int(hash_a ^ hash_b).bit_count()


def is_duplicate(candidate: HashValue, accepted: Iterable[HashValue], threshold: int) -> bool:
    for existing in accepted:
        if hamming_distance(candidate, existing) < threshold:
            return True
    return False


def init_preprocess_worker() -> None:
    global DETECTOR
    cv2.setNumThreads(1)
    try:
        cv2.ocl.setUseOpenCL(False)
    except AttributeError:
        pass
    DETECTOR = load_face_detector()


def process_image_worker(job: tuple[str, float]) -> PreprocessResult:
    source_path_text, blur_threshold = job
    source_path = Path(source_path_text)
    detector = DETECTOR
    if detector is None:
        raise PreprocessError("Preprocess worker started without a face detector.")

    image_bgr = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        return "invalid", source_path_text, None, None

    try:
        if laplacian_variance(image_bgr) < blur_threshold:
            return "blur", source_path_text, None, None

        processed = crop_and_resize(image_bgr, detector)
        hash_text, jpeg_bytes = image_hash_and_jpeg(processed)
        return "ok", source_path_text, hash_text, jpeg_bytes
    finally:
        del image_bgr


def process_images(
    source_paths: Sequence[Path],
    output_dir: Path,
    blur_threshold: float,
    hash_threshold: int,
    workers: int,
    chunksize: int,
) -> tuple[int, int, int]:
    if workers < 0:
        raise PreprocessError("--workers must be 0 or greater.")
    if chunksize < 1:
        raise PreprocessError("--chunksize must be at least 1.")
    if blur_threshold < 0:
        raise PreprocessError("--blur-threshold must be 0 or greater.")
    if hash_threshold < 0:
        raise PreprocessError("--hash-threshold must be 0 or greater.")

    worker_count = workers if workers > 0 else (os.cpu_count() or 1)
    worker_count = max(1, min(worker_count, len(source_paths)))
    accepted_hashes: list[HashValue] = []
    kept = 0
    rejected_blur = 0
    rejected_duplicate = 0
    index = 0

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    )

    jobs = [(str(source_path), blur_threshold) for source_path in source_paths]
    ctx = mp.get_context("spawn")

    with progress:
        task_id = progress.add_task(
            f"Processing images with {worker_count} CPU workers",
            total=len(source_paths),
        )
        with ctx.Pool(processes=worker_count, initializer=init_preprocess_worker) as pool:
            for status, _, hash_text, jpeg_bytes in pool.imap(
                process_image_worker,
                jobs,
                chunksize=chunksize,
            ):
                progress.advance(task_id)
                if status == "invalid":
                    continue
                if status == "blur":
                    rejected_blur += 1
                    continue
                if status != "ok" or hash_text is None or jpeg_bytes is None:
                    raise PreprocessError(f"Unexpected worker result status: {status}")

                perceptual_hash = parse_hash(hash_text)
                if is_duplicate(perceptual_hash, accepted_hashes, hash_threshold):
                    rejected_duplicate += 1
                    continue

                accepted_hashes.append(perceptual_hash)
                index += 1
                output_name = f"img_{index:05d}.jpg"
                (output_dir / output_name).write_bytes(jpeg_bytes)
                kept += 1

    gc.collect()
    return kept, rejected_blur, rejected_duplicate


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        validate_inputs(args.zip, args.output)

        with tempfile.TemporaryDirectory(prefix="flux_preprocess_") as temp_dir:
            extract_root = Path(temp_dir) / "extracted"
            extract_root.mkdir(parents=True, exist_ok=True)
            extract_zip(args.zip, extract_root)
            source_paths = list(iter_image_paths(extract_root))
            if not source_paths:
                raise PreprocessError("No supported images found inside zip archive.")

            kept, rejected_blur, rejected_duplicate = process_images(
                source_paths,
                args.output,
                args.blur_threshold,
                args.hash_threshold,
                args.workers,
                args.chunksize,
            )

        if kept == 0:
            raise PreprocessError("All images were rejected by quality or deduplication gates.")
    except PreprocessError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        return 1

    console.print(
        f"[green]Done.[/green] Kept {kept} images. "
        f"Rejected blur: {rejected_blur}. Rejected duplicates: {rejected_duplicate}. "
        f"Output: {args.output}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
