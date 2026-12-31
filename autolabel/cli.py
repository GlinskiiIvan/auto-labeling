"""Command-line entry point for the auto-labeling demo."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import ConfigError, load_config, normalize_prompts, update_config
from .pipeline import discover_images, image_key, run

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an integer") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Segment every instance of text prompts with SAM 3 and save masks, "
            "overlays and transparent cutouts."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="YAML config file (default: %(default)s)",
    )
    parser.add_argument("--input-dir", type=Path, help="override input directory")
    parser.add_argument("--output-dir", type=Path, help="override output directory")
    parser.add_argument(
        "--prompt",
        action="append",
        metavar="TEXT",
        help=(
            "override configured prompts; repeat for several prompts. "
            "The label is the same as the prompt text."
        ),
    )
    parser.add_argument(
        "--threshold",
        type=float,
        help="override confidence_threshold (0..1)",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        help="override device",
    )
    parser.add_argument("--checkpoint", type=Path, help="local sam3.pt checkpoint")
    parser.add_argument(
        "--limit", type=_positive_int, help="process only the first N images"
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="skip images whose metadata and outputs already match the config",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="show the config and image list without loading the model",
    )
    parser.add_argument("--verbose", action="store_true", help="debug logging")
    return parser


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    for noisy in ("timm", "huggingface_hub", "httpx", "httpx2", "sam3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _apply_cli_overrides(args: argparse.Namespace, config):
    changes: dict = {}
    if args.input_dir is not None:
        changes["input_dir"] = args.input_dir.expanduser().resolve()
    if args.output_dir is not None:
        changes["output_dir"] = args.output_dir.expanduser().resolve()
    if args.prompt:
        changes["prompts"] = normalize_prompts(args.prompt)
    if args.threshold is not None:
        changes["confidence_threshold"] = args.threshold
    if args.device is not None:
        changes["device"] = args.device
    if args.checkpoint is not None:
        changes["checkpoint_path"] = args.checkpoint.expanduser().resolve()
    if args.skip_existing:
        changes["skip_existing"] = True
    return update_config(config, **changes) if changes else config


def _print_dry_run(config, limit: int | None = None) -> int:
    images = discover_images(config)
    if limit is not None:
        images = images[:limit]
    print(f"Input:   {config.input_dir}")
    print(f"Output:  {config.output_dir}")
    print(f"Device:  {config.device}")
    print(f"Prompts:")
    for spec in config.prompts:
        print(f"  - {spec.label!r} -> text {spec.text!r} (files use {spec.slug!r})")
    print(f"Images:  {len(images)}")
    for image_path in images[:20]:
        print(f"  - {image_path.relative_to(config.input_dir)}")
    if len(images) > 20:
        print(f"  ... and {len(images) - 20} more")
    if images:
        first_key = image_key(images[0], config.input_dir, config.recursive)
        first_slug = config.prompts[0].slug
        print("Outputs for the first image and prompt:")
        print(f"  masks/{first_key}__{first_slug}.png")
        print(f"  overlays/{first_key}__{first_slug}.png")
        print(f"  transparent/{first_key}__{first_slug}.png")
        if config.save_instance_masks:
            print(f"  masks_instances/{first_key}__{first_slug}__000.png ...")
        print(f"  metadata/{first_key}.json")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)

    try:
        config = load_config(args.config)
        config = _apply_cli_overrides(args, config)
    except ConfigError as exc:
        logging.getLogger(__name__).error("%s", exc)
        return 2

    if args.dry_run:
        try:
            return _print_dry_run(config, args.limit)
        except FileNotFoundError as exc:
            logging.getLogger(__name__).error("%s", exc)
            return 2

    try:
        images = discover_images(config)
    except FileNotFoundError as exc:
        logging.getLogger(__name__).error("%s", exc)
        return 2
    if not images:
        logging.getLogger(__name__).error(
            "No images found in %s (supported: .jpg, .jpeg, .png, .bmp, .webp, .tif, .tiff).",
            config.input_dir,
        )
        return 2

    # Imported lazily so that --dry-run and tests never import torch/SAM 3.
    from .model import ModelLoadError, Sam3Backend

    backend = Sam3Backend(
        device=config.device,
        confidence_threshold=config.confidence_threshold,
        checkpoint_path=config.checkpoint_path,
        cpu_threads=config.cpu_threads,
    )
    try:
        backend.load()
    except ModelLoadError as exc:
        logging.getLogger(__name__).error("%s", exc)
        return 2
    except KeyboardInterrupt:
        logging.getLogger(__name__).error("Interrupted.")
        return 130

    try:
        summary = run(config, backend, images=images, limit=args.limit)
    except FileNotFoundError as exc:
        logging.getLogger(__name__).error("%s", exc)
        return 2
    except KeyboardInterrupt:
        logging.getLogger(__name__).error("Interrupted.")
        return 130
    return 1 if summary.images_failed else 0
