"""OSNet and MobileNetV2 without denormal floats.

Both checkpoints hold weights below 1.2e-38 (38,566 and 321,453 of them) and produce more such values on the way.
The CPU handles those in microcode, many times slower. PyTorch can round them to zero, but the switch belongs to a
thread:

* Linux (Docker): the OpenMP threads that do the work take it over from the thread that creates them, once. Setting it
  later, when another model has already used them, changes nothing. So it is set at start-up, before any thread exists.
* Windows: new threads do not take it over, but OpenMP copies it at each call, so it is set again for every batch."""

from __future__ import annotations

from typing import Any


def round_denormals_to_zero() -> None:
    import torch

    torch.set_flush_denormal(True)


class FastReidEmbedder:
    def __init__(self, inner: Any) -> None:
        self.inner = inner

    def embed_images(self, images):
        round_denormals_to_zero()
        return self.inner.embed_images(images)

    def __getattr__(self, name: str) -> Any:
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)
