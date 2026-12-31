"""Batch pipeline: images in, masks/overlays/cutouts and JSON metadata out."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageOps

from .config import Config
from .render import (
    instance_color,
    make_binary_mask,
    make_overlay,
    make_transparent,
    prompt_color,
    union_masks,
)
from .types import Prediction

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}
OUTPUT_KINDS = ("masks", "masks_instances", "overlays", "transparent", "metadata")


@dataclass
class RunSummary:
    images_total: int = 0
    images_processed: int = 0
    images_skipped: int = 0
    images_failed: int = 0
    instances_total: int = 0
    seconds: float = 0.0


def discover_images(config: Config) -> list[Path]:
    input_dir = config.input_dir
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    iterator = input_dir.rglob("*") if config.recursive else input_dir.iterdir()
    return sorted(
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def image_key(image_path: Path, input_dir: Path, recursive: bool) -> str:
    """Filename prefix for all outputs of one image."""

    if recursive:
        relative = image_path.relative_to(input_dir).with_suffix("")
        return "__".join(relative.parts)
    return image_path.stem


def _ensure_dirs(output_dir: Path) -> None:
    for kind in OUTPUT_KINDS:
        (output_dir / kind).mkdir(parents=True, exist_ok=True)


def _relative_output(output_dir: Path, kind: str, filename: str) -> str:
    return (Path(kind) / filename).as_posix()


def _metadata_is_current(config: Config, meta_path: Path) -> bool:
    """True when all outputs for this image exist and match the config."""

    if not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if float(meta.get("threshold", -1)) != config.confidence_threshold:
        return False
    prompts = meta.get("prompts", {})
    if not isinstance(prompts, dict):
        return False
    if list(prompts) != [spec.label for spec in config.prompts]:
        return False
    for spec in config.prompts:
        entry = prompts.get(spec.label, {})
        if entry.get("text") != spec.text:
            return False
        outputs = entry.get("outputs", {})
        for kind in ("mask", "overlay", "transparent"):
            relative = outputs.get(kind)
            if not relative or not (config.output_dir / relative).is_file():
                return False
    return True


def _normalize_prediction(
    prediction: Prediction, height: int, width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    masks = np.asarray(prediction.masks)
    if masks.ndim == 2:
        masks = masks[None]
    if masks.ndim != 3:
        raise ValueError(f"Expected masks of shape (N, H, W), got {masks.shape}")
    if masks.shape[1:] != (height, width):
        raise ValueError(
            f"Mask size {masks.shape[1:]} does not match image size "
            f"{(height, width)}"
        )
    masks = masks.astype(bool, copy=False)

    boxes = np.asarray(prediction.boxes, dtype=np.float32)
    if boxes.size == 0:
        boxes = np.zeros((0, 4), dtype=np.float32)
    boxes = boxes.reshape(-1, 4)
    scores = np.asarray(prediction.scores, dtype=np.float32).reshape(-1)
    count = masks.shape[0]
    if len(boxes) != count or len(scores) != count:
        raise ValueError(
            f"Expected {count} boxes/scores for masks, "
            f"got {len(boxes)}/{len(scores)}"
        )
    return masks, boxes, scores


def _instance_metadata(boxes: np.ndarray, scores: np.ndarray, masks: np.ndarray) -> list:
    instances = []
    for index, (box, score) in enumerate(zip(boxes, scores)):
        instances.append(
            {
                "index": index,
                "score": round(float(score), 4),
                "box_xyxy": [round(float(value), 2) for value in box],
                "area_px": int(masks[index].sum()),
            }
        )
    return instances


def process_image(
    config: Config,
    backend: Backend,
    image_path: Path,
    key: str,
) -> int:
    """Run all prompts for one image and write all outputs. Returns instances."""

    output_dir = config.output_dir
    _ensure_dirs(output_dir)

    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    width, height = image.size

    backend.set_image(image)

    try:
        image_name = image_path.relative_to(config.input_dir).as_posix()
    except ValueError:
        image_name = image_path.name
    metadata: dict = {
        "image": image_name,
        "width": width,
        "height": height,
        "threshold": config.confidence_threshold,
        "prompts": {},
    }
    instances_total = 0

    for prompt_index, spec in enumerate(config.prompts):
        started = time.perf_counter()
        prediction = backend.predict(spec.text)
        elapsed = time.perf_counter() - started
        masks, boxes, scores = _normalize_prediction(prediction, height, width)
        union = union_masks(masks)
        instance_count = masks.shape[0]
        instances_total += instance_count

        stem = f"{key}__{spec.slug}"
        mask_path = output_dir / "masks" / f"{stem}.png"
        overlay_path = output_dir / "overlays" / f"{stem}.png"
        transparent_path = output_dir / "transparent" / f"{stem}.png"

        make_binary_mask(union).save(mask_path)
        make_overlay(
            image,
            union=union,
            boxes=boxes,
            scores=scores,
            label=spec.label,
            tint=prompt_color(prompt_index),
            box_colors=[
                instance_color(prompt_index, index) for index in range(instance_count)
            ],
            alpha=config.mask_alpha,
            draw_boxes=config.draw_boxes,
        ).save(overlay_path)
        make_transparent(image, union).save(transparent_path)

        instance_outputs: list[str] = []
        if config.save_instance_masks:
            for index in range(instance_count):
                filename = f"{stem}__{index:03d}.png"
                instance_path = output_dir / "masks_instances" / filename
                make_binary_mask(masks[index]).save(instance_path)
                instance_outputs.append(
                    _relative_output(output_dir, "masks_instances", filename)
                )

        metadata["prompts"][spec.label] = {
            "text": spec.text,
            "num_instances": instance_count,
            "union_area_px": int(union.sum()),
            "instances": _instance_metadata(boxes, scores, masks),
            "outputs": {
                "mask": _relative_output(output_dir, "masks", mask_path.name),
                "overlay": _relative_output(
                    output_dir, "overlays", overlay_path.name
                ),
                "transparent": _relative_output(
                    output_dir, "transparent", transparent_path.name
                ),
                "instance_masks": instance_outputs,
            },
        }
        logger.info(
            "  prompt %r -> %d instance(s), union %.2f%%, %.1fs",
            spec.text,
            instance_count,
            union.mean() * 100,
            elapsed,
        )

    meta_path = output_dir / "metadata" / f"{key}.json"
    meta_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return instances_total


def run(
    config: Config,
    backend: Backend,
    images: Sequence[Path] | None = None,
    limit: int | None = None,
) -> RunSummary:
    """Process a batch of images. Individual image errors are logged, not fatal."""

    started = time.perf_counter()
    summary = RunSummary()
    image_paths = list(images) if images is not None else discover_images(config)
    if limit is not None:
        image_paths = image_paths[:limit]
    summary.images_total = len(image_paths)

    if not image_paths:
        logger.warning("No images found in %s.", config.input_dir)
        summary.seconds = time.perf_counter() - started
        return summary

    _ensure_dirs(config.output_dir)
    logger.info("Processing %d image(s) from %s", len(image_paths), config.input_dir)

    seen_keys: dict[str, Path] = {}
    for number, image_path in enumerate(image_paths, start=1):
        key = image_key(image_path, config.input_dir, config.recursive)
        if key in seen_keys:
            logger.error(
                "Skipping %s: output prefix %r is already used by %s",
                image_path,
                key,
                seen_keys[key],
            )
            summary.images_failed += 1
            continue
        seen_keys[key] = image_path

        meta_path = config.output_dir / "metadata" / f"{key}.json"
        if config.skip_existing and _metadata_is_current(config, meta_path):
            logger.info("[%d/%d] %s: up to date, skipped", number, len(image_paths), image_path.name)
            summary.images_skipped += 1
            continue

        logger.info(
            "[%d/%d] %s", number, len(image_paths), image_path.relative_to(config.input_dir)
        )
        try:
            with Image.open(image_path) as source:
                width, height = ImageOps.exif_transpose(source).size
            logger.debug("  size %dx%d, %s", width, height, image_path)
            summary.instances_total += process_image(config, backend, image_path, key)
        except Exception:
            logger.exception("Failed to process %s", image_path)
            summary.images_failed += 1
            continue

        summary.images_processed += 1

    summary.seconds = time.perf_counter() - started
    logger.info(
        "Done: %d processed, %d skipped, %d failed, %d instance(s) in %.1fs",
        summary.images_processed,
        summary.images_skipped,
        summary.images_failed,
        summary.instances_total,
        summary.seconds,
    )
    logger.info("Outputs are in %s", config.output_dir)
    return summary
