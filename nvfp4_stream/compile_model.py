# Copyright (c) 2026 the nvfp4-stream authors
# SPDX-License-Identifier: Apache-2.0

"""Compile the whole one-token decode step of a model whose experts are all in memory.

MLX-LM's attention ``KVCache`` keeps its write position in a Python integer,
which a compiled function advances only while it is traced. ``StaticKVCache``
keeps that position in an array during decode, so the Mamba state and the
attention state are all arrays that ``mx.compile`` carries between tokens.
"""

from __future__ import annotations


def _static_kv_cache_class():
    """Build StaticKVCache; MLX is imported when it is first needed."""
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache

    class StaticKVCache(KVCache):
        """A KVCache that can freeze into fixed-capacity, array-only state."""

        def __init__(self, capacity: int):
            super().__init__()
            self.capacity = capacity
            self.static = None
            self.tracing = False
            self._pos = None

        @property
        def offset(self):
            """The write position: an array while the compiled step is traced."""
            # While the compiled step is traced the position is an array. A
            # model that reads it there (rotary positions) then follows it
            # from token to token instead of keeping the value it was traced
            # with. Everywhere else it is the integer MLX-LM expects.
            return self.static["offset"] if self.tracing else self._offset

        @offset.setter
        def offset(self, value):
            self._offset = value

        def update_and_fetch(self, keys, values):
            """Store one step's keys and values and return all cached ones."""
            if self.static is None:
                if self.keys is None:
                    shape = keys.shape[:2] + (self.capacity,)
                    self.keys = mx.zeros(shape + keys.shape[3:], keys.dtype)
                    self.values = mx.zeros(shape + values.shape[3:], values.dtype)
                return super().update_and_fetch(keys, values)
            # ponytail: rewrites and attends over the whole buffer every token,
            # O(capacity); size capacity to prompt + max_tokens, or switch to a
            # scatter write if long contexts make this the bottleneck.
            state = self.static
            write = (self._pos == state["offset"])[None, None, :, None]
            state["keys"] = mx.where(write, keys, state["keys"])
            state["values"] = mx.where(write, values, state["values"])
            state["offset"] = state["offset"] + 1
            return state["keys"], state["values"]

        def make_mask(self, N, **kwargs):
            """Mask the buffer positions that hold no token yet while frozen."""
            if self.static is None:
                return super().make_mask(N, **kwargs)
            return (self._pos <= self.static["offset"])[None, None, None, :]

        def freeze(self) -> None:
            """Move the eager state into arrays a compiled step can carry."""
            # The eager cache grows its buffer when decode runs past capacity,
            # so the positions follow the buffer, not the requested capacity.
            self._pos = mx.arange(self.keys.shape[2], dtype=mx.int32)
            self.static = {
                "keys": self.keys,
                "values": self.values,
                "offset": mx.array(self._offset, mx.int32),
            }

        def advance(self) -> None:
            """Mirror one compiled token in the eager attributes."""
            self._offset += 1
            self.keys, self.values = self.static["keys"], self.static["values"]

        def thaw(self) -> None:
            """Return to eager updates; the eager attributes are already current."""
            self.static = None

    return StaticKVCache


def enable_model_compile(model, capacity: int) -> None:
    """Make one-token decode calls on ``model`` run as one compiled function.

    ``capacity`` is the most positions an attention layer holds while compiled.
    Prefill, and decode past ``capacity``, run eagerly.
    """
    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache, KVCache

    static_kv = _static_kv_cache_class()
    base = type(model)
    current = {"cache": None, "step": None}

    def ready(inputs, cache, kwargs) -> bool:
        """Whether a call is a one-token decode step whose whole state is arrays."""
        if cache is None or kwargs or tuple(inputs.shape) != (1, 1):
            return False
        for entry in cache:
            if isinstance(entry, ArraysCache):
                if any(item is None for item in entry.cache):
                    return False
            elif (
                not isinstance(entry, static_kv)
                or entry.keys is None
                or entry._offset >= entry.keys.shape[2]
            ):
                return False
        return True

    class CompiledDecode(base):
        """The model's class with its one-token decode calls compiled."""

        def make_cache(self):
            """Make the model's cache with a StaticKVCache for each KVCache."""
            # A model without make_cache gets MLX-LM's default: a KVCache per layer.
            entries = (
                super().make_cache()
                if hasattr(base, "make_cache")
                else [KVCache() for _ in self.layers]
            )
            return [
                static_kv(capacity) if isinstance(entry, KVCache) else entry
                for entry in entries
            ]

        def __call__(self, inputs, cache=None, **kwargs):
            """Run a one-token decode step compiled and every other call eagerly."""
            statics = [e for e in cache or () if isinstance(e, static_kv)]
            if not ready(inputs, cache, kwargs):
                for entry in statics:
                    entry.thaw()
                if current["cache"] is cache:
                    current.update(cache=None, step=None)
                return base.__call__(self, inputs, cache=cache, **kwargs)
            if current["cache"] is not cache:
                for entry in statics:
                    entry.freeze()
                state = [
                    entry.cache if isinstance(entry, ArraysCache) else entry.static
                    for entry in cache
                ]

                def step(tokens):
                    """Run the eager call with the caches marked as traced."""
                    # This body runs only while mx.compile traces it.
                    for entry in statics:
                        entry.tracing = True
                    try:
                        return base.__call__(self, tokens, cache=cache)
                    finally:
                        for entry in statics:
                            entry.tracing = False

                current.update(
                    cache=cache,
                    step=mx.compile(step, inputs=state, outputs=state),
                )
            logits = current["step"](inputs)
            for entry in statics:
                entry.advance()
            return logits

    model.__class__ = CompiledDecode
