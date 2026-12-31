"""Configuration loading and validation."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml


class ConfigError(ValueError):
    """Raised when the configuration file or its overrides are invalid."""


@dataclass(frozen=True)
class PromptSpec:
    """A label that is written to files plus the text actually fed to SAM 3."""

    label: str
    text: str

    @property
    def slug(self) -> str:
        return slugify(self.label)


@dataclass(frozen=True)
class Config:
    input_dir: Path
    output_dir: Path
    prompts: tuple[PromptSpec, ...]
    confidence_threshold: float = 0.5
    device: str = "auto"
    checkpoint_path: Path | None = None
    save_instance_masks: bool = True
    mask_alpha: float = 0.45
    draw_boxes: bool = True
    recursive: bool = False
    skip_existing: bool = False
    cpu_threads: int | None = None


def slugify(value: str) -> str:
    """Make a safe, readable filename component from a label."""

    slug = re.sub(r"[^\w.-]+", "_", value.strip(), flags=re.UNICODE).strip("_.")
    return slug or "prompt"


def normalize_prompts(raw: Any) -> tuple[PromptSpec, ...]:
    """Accept strings, mappings and lists; return unique prompt specs."""

    if raw is None:
        raise ConfigError("At least one prompt is required in 'prompts'.")
    if isinstance(raw, (str, Mapping)):
        raw = [raw]
    if not isinstance(raw, Iterable):
        raise ConfigError("'prompts' must be a string, a mapping or a list.")

    prompts: list[PromptSpec] = []
    seen_slugs: dict[str, str] = {}
    for item in raw:
        if isinstance(item, str):
            text = item
            label = item
        elif isinstance(item, Mapping):
            text = item.get("text", item.get("prompt"))
            label = item.get("label", text)
        else:
            raise ConfigError(f"Unsupported prompt entry: {item!r}")

        if not isinstance(text, str) or not text.strip():
            raise ConfigError(f"Prompt text must be a non-empty string: {item!r}")
        if not isinstance(label, str) or not label.strip():
            raise ConfigError(f"Prompt label must be a non-empty string: {item!r}")

        text = text.strip()
        label = label.strip()
        spec = PromptSpec(label=label, text=text)
        if spec.slug in seen_slugs:
            raise ConfigError(
                "Prompt labels produce the same output filename prefix "
                f"({spec.slug!r}): {seen_slugs[spec.slug]!r} and {label!r}. "
                "Use distinct labels."
            )
        seen_slugs[spec.slug] = label
        prompts.append(spec)

    if not prompts:
        raise ConfigError("At least one prompt is required in 'prompts'.")
    return tuple(prompts)


def validate_config(config: Config) -> None:
    """Validate values that may have come from YAML or CLI overrides."""

    if not config.prompts:
        raise ConfigError("At least one prompt is required.")
    if not 0.0 <= config.confidence_threshold <= 1.0:
        raise ConfigError("confidence_threshold must be between 0 and 1.")
    if not 0.0 <= config.mask_alpha <= 1.0:
        raise ConfigError("mask_alpha must be between 0 and 1.")
    if config.cpu_threads is not None and config.cpu_threads <= 0:
        raise ConfigError("cpu_threads must be positive or null.")
    if config.device not in {"auto", "cpu", "cuda"} and not config.device.startswith(
        "cuda:"
    ):
        raise ConfigError(
            f"Unsupported device {config.device!r}. Use auto, cpu, cuda or cuda:N."
        )


def _resolve_path(value: Any, base_dir: Path, field: str) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ConfigError(f"{field} must be a non-empty path.")
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base_dir / path).resolve()


def load_config(path: str | Path) -> Config:
    """Load ``config.yaml``. Relative paths are resolved against its directory."""

    config_path = Path(path).expanduser().resolve()
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"Config file not found: {config_path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"Cannot parse {config_path}: {exc}") from exc

    if not isinstance(raw, Mapping):
        raise ConfigError("Config root must be a mapping.")

    base_dir = config_path.parent
    checkpoint_raw = raw.get("checkpoint_path")
    config = Config(
        input_dir=_resolve_path(raw.get("input_dir", "inputs"), base_dir, "input_dir"),
        output_dir=_resolve_path(
            raw.get("output_dir", "outputs"), base_dir, "output_dir"
        ),
        prompts=normalize_prompts(raw.get("prompts")),
        confidence_threshold=float(raw.get("confidence_threshold", 0.5)),
        device=str(raw.get("device", "auto")),
        checkpoint_path=(
            _resolve_path(checkpoint_raw, base_dir, "checkpoint_path")
            if checkpoint_raw
            else None
        ),
        save_instance_masks=bool(raw.get("save_instance_masks", True)),
        mask_alpha=float(raw.get("mask_alpha", 0.45)),
        draw_boxes=bool(raw.get("draw_boxes", True)),
        recursive=bool(raw.get("recursive", False)),
        skip_existing=bool(raw.get("skip_existing", False)),
        cpu_threads=(
            int(raw["cpu_threads"]) if raw.get("cpu_threads") is not None else None
        ),
    )
    validate_config(config)
    return config


def update_config(config: Config, **changes: Any) -> Config:
    """Return a validated copy with the given fields replaced."""

    updated = replace(config, **changes)
    validate_config(updated)
    return updated
