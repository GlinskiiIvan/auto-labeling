"""SAM 3 image inference backend."""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np

from .sam3_compat import prepare_sam3_for_device
from .types import Prediction

logger = logging.getLogger(__name__)


class ModelLoadError(RuntimeError):
    """Raised when SAM 3 or its checkpoint cannot be loaded."""


_GATED_HELP = (
    "SAM 3 checkpoints are gated on Hugging Face. "
    "Accept the license at https://huggingface.co/facebook/sam3, then authenticate "
    "with `.venv/bin/hf auth login` (or export HF_TOKEN) and run again. "
    "Alternatively, set 'checkpoint_path' to a local sam3.pt checkpoint."
)


class Sam3Backend:
    """Thin wrapper around ``Sam3Processor`` that renders one prompt at a time."""

    def __init__(
        self,
        *,
        device: str = "auto",
        confidence_threshold: float = 0.5,
        resolution: int = 1008,
        checkpoint_path: str | Path | None = None,
        cpu_threads: int | None = None,
    ) -> None:
        self.requested_device = device
        self.confidence_threshold = confidence_threshold
        self.resolution = resolution
        self.checkpoint_path = (
            Path(checkpoint_path).expanduser().resolve() if checkpoint_path else None
        )
        self.cpu_threads = cpu_threads

        self._torch = None
        self._processor = None
        self._state = None
        self.torch_device = None

    @property
    def is_loaded(self) -> bool:
        return self._processor is not None

    def load(self) -> None:
        """Load the model and checkpoint (downloads from HF by default)."""

        if self.is_loaded:
            return

        try:
            import torch
            from huggingface_hub.errors import GatedRepoError
        except ImportError as exc:  # pragma: no cover - environment issue
            raise ModelLoadError(
                "PyTorch is not installed. Run ./scripts/setup_env.sh first."
            ) from exc

        if self.requested_device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = self.requested_device
        torch_device = torch.device(device)
        if torch_device.type == "cuda" and not torch.cuda.is_available():
            raise ModelLoadError(
                "CUDA was requested but is not available. Use device: auto or cpu."
            )
        if torch_device.type not in {"cpu", "cuda"}:
            raise ModelLoadError(f"Unsupported device: {device!r}.")

        if self.cpu_threads:
            torch.set_num_threads(self.cpu_threads)

        if torch_device.type == "cpu":
            logger.warning(
                "Running SAM 3 on CPU: inference is slow "
                "(about 2+ minutes per image on a 16-core machine)."
            )

        # Harmless warnings emitted when SAM 3 / timm are imported on CPU.
        warnings.filterwarnings(
            "ignore",
            message="CUDA is not available or torch_xla is imported.*",
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message="Importing from timm.models.layers is deprecated.*",
            category=FutureWarning,
        )

        prepare_sam3_for_device(str(torch_device))

        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        if self.checkpoint_path:
            logger.info("Loading SAM 3 on %s from %s", torch_device, self.checkpoint_path)
            if not self.checkpoint_path.is_file():
                raise ModelLoadError(f"Checkpoint not found: {self.checkpoint_path}")
            build_kwargs = {"checkpoint_path": str(self.checkpoint_path)}
        else:
            logger.info(
                "Loading SAM 3 on %s; the checkpoint will be downloaded from "
                "Hugging Face if it is not cached yet.",
                torch_device,
            )
            build_kwargs = {}

        try:
            model = build_sam3_image_model(
                device="cuda" if torch_device.type == "cuda" else "cpu",
                **build_kwargs,
            )
        except GatedRepoError as exc:
            raise ModelLoadError(_GATED_HELP) from exc
        except Exception as exc:  # network errors, missing files, etc.
            message = str(exc).lower()
            if "gated" in message or "401" in message or "restricted" in message:
                raise ModelLoadError(_GATED_HELP) from exc
            raise

        if torch_device.type == "cuda":
            model = model.to(torch_device)

        self._torch = torch
        self._processor = Sam3Processor(
            model,
            resolution=self.resolution,
            device=str(torch_device),
            confidence_threshold=self.confidence_threshold,
        )
        self.torch_device = torch_device
        self._state = None
        logger.info("SAM 3 is ready on %s.", torch_device)

    def set_image(self, image) -> None:
        """Encode an image once so several prompts can reuse its features."""

        if not self.is_loaded:
            raise RuntimeError("load() must be called before set_image().")
        torch = self._torch
        with torch.autocast(self.torch_device.type, dtype=torch.bfloat16):
            self._state = self._processor.set_image(image)

    def predict(self, prompt: str) -> Prediction:
        """Run one text prompt and return masks, boxes and scores."""

        if not self.is_loaded or self._state is None:
            raise RuntimeError("set_image() must be called before predict().")
        torch = self._torch
        with torch.autocast(self.torch_device.type, dtype=torch.bfloat16):
            self._processor.reset_all_prompts(self._state)
            output = self._processor.set_text_prompt(
                state=self._state, prompt=prompt
            )

        # Under bfloat16 autocast scores/boxes may be bfloat16, and NumPy does
        # not support that dtype; masks are already boolean after thresholding.
        masks = output["masks"].detach().cpu().numpy()
        boxes = output["boxes"].detach().cpu().to(torch.float32).numpy()
        scores = output["scores"].detach().cpu().to(torch.float32).numpy()

        if masks.ndim == 4:
            # SAM 3 returns (N, 1, H, W); the extra axis is a single mask head.
            masks = masks[:, 0]
        elif masks.ndim == 2:
            masks = masks[None]
        if masks.ndim != 3:
            raise RuntimeError(f"Unexpected mask shape from SAM 3: {masks.shape}")

        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        masks = masks.astype(bool, copy=False)

        if len(scores) != masks.shape[0] or len(boxes) != masks.shape[0]:
            raise RuntimeError(
                "SAM 3 returned inconsistent numbers of masks, boxes and scores."
            )

        if scores.size:
            order = np.argsort(-scores, kind="stable")
            masks, boxes, scores = masks[order], boxes[order], scores[order]
        return Prediction(masks=masks, boxes=boxes, scores=scores)
