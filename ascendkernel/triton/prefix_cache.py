"""Prefix KV cache with explicit ownership and no global mutable state."""

from __future__ import annotations

from dataclasses import dataclass

from ascendkernel.triton.normalization import require_backend

try:
    import torch
except ImportError as import_error:
    torch = None
    IMPORT_ERROR = import_error
else:
    IMPORT_ERROR = None


@dataclass
class PrefixCacheEntry:
    key: torch.Tensor
    value: torch.Tensor
    token_count: int


class PrefixKVCache:
    """Store independent key/value prefixes per sequence ID."""

    def __init__(self) -> None:
        self.entries: dict[int, PrefixCacheEntry] = {}

    def append(
        self,
        sequence_id: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> PrefixCacheEntry:
        """Append BSHD tokens and return the updated cache entry."""
        require_backend()
        if key.ndim != 4 or value.ndim != 4 or key.shape != value.shape:
            raise ValueError("key and value must share BSHD dimensions")
        if key.shape[0] != 1:
            raise ValueError("one sequence is allowed per append")
        previous = self.entries.get(sequence_id)
        if previous is None:
            entry = PrefixCacheEntry(key.clone(), value.clone(), key.shape[1])
        else:
            entry = PrefixCacheEntry(
                torch.cat((previous.key, key), dim=1),
                torch.cat((previous.value, value), dim=1),
                previous.token_count + key.shape[1],
            )
        self.entries[sequence_id] = entry
        return entry

    def get(self, sequence_id: int) -> PrefixCacheEntry | None:
        """Return an entry without transferring ownership."""
        return self.entries.get(sequence_id)

    def remove(self, sequence_id: int) -> None:
        """Release one prefix from the cache."""
        self.entries.pop(sequence_id, None)

    def clear(self) -> None:
        """Release all prefixes."""
        self.entries.clear()
