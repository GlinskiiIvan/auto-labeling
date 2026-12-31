"""CPU compatibility shims for SAM 3 image inference.

SAM 3 (commit 8a0d491) is written for CUDA in a few places that also affect the
image inference path:

* ``PositionEmbeddingSine`` and ``TransformerDecoder`` precompute caches on a
  hard-coded CUDA device during model construction;
* the geometry encoder calls ``Tensor.pin_memory()``, which requires a CUDA
  accelerator even when the tensor itself is on the CPU;
* the ViT MLP uses a bfloat16 fused op, so inference must run under bfloat16
  autocast (the official examples do the same on CUDA).

For CPU runs we disable those precomputations (they are caches, not model
state), make ``pin_memory`` a no-op (it is meaningless without a CUDA device),
and the backend wraps inference in bfloat16 autocast. CUDA runs are untouched.
The shims are applied in memory; the SAM 3 checkout is never modified.
"""

from __future__ import annotations

import functools


def prepare_sam3_for_device(device: str) -> None:
    """Apply the CPU shims unless inference will actually run on CUDA."""

    import torch

    torch_device = torch.device(device)
    if torch_device.type == "cuda" and torch.cuda.is_available():
        return

    import sam3.model_builder as model_builder
    from sam3.model.decoder import TransformerDecoder

    # The precomputed positional-encoding cache is created on CUDA in __init__.
    # Without precomputation, PositionEmbeddingSine.forward fills the cache on
    # whatever device the input tensor has.
    if not getattr(
        model_builder._create_position_encoding, "_autolabel_cpu_shim", False
    ):
        original_create_position_encoding = model_builder._create_position_encoding

        @functools.wraps(original_create_position_encoding)
        def create_position_encoding(precompute_resolution=None):
            return original_create_position_encoding(precompute_resolution=None)

        create_position_encoding._autolabel_cpu_shim = True
        model_builder._create_position_encoding = create_position_encoding

    # TransformerDecoder uses its resolution/stride arguments only to fill a
    # coordinate cache on CUDA. Dropping them lets the first forward pass fill
    # the cache on the input device instead.
    if not getattr(TransformerDecoder.__init__, "_autolabel_cpu_shim", False):
        original_decoder_init = TransformerDecoder.__init__

        @functools.wraps(original_decoder_init)
        def decoder_init(self, *args, **kwargs):
            kwargs["resolution"] = None
            kwargs["stride"] = None
            return original_decoder_init(self, *args, **kwargs)

        decoder_init._autolabel_cpu_shim = True
        TransformerDecoder.__init__ = decoder_init

    # pin_memory() raises "Cannot access accelerator device" on CPU-only hosts.
    if not getattr(torch.Tensor.pin_memory, "_autolabel_cpu_shim", False):

        def pin_memory(self, device=None):
            return self

        pin_memory._autolabel_cpu_shim = True
        torch.Tensor.pin_memory = pin_memory
