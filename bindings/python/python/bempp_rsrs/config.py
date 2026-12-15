"""Typed Python configuration for the sample-fed RSRS boundary.

The native Rust binding remains the numerical authority.  This module only
provides a stable, serialisable Python container so experiment code does not
construct JSON by hand.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class RsrsOptions:
    """A versioned native RSRS option mapping.

    ``planner_backend`` is optional Python metadata (``bempp`` or
    ``tetraleaf``) used only by :func:`bempp_rsrs.sample_plan`; it is stripped
    before the mapping reaches the Rust serde configuration.
    """

    values: Mapping[str, Any]

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "RsrsOptions":
        return cls(dict(values))

    def to_mapping(self) -> dict[str, Any]:
        return dict(self.values)

    def to_json_mapping(self) -> dict[str, Any]:
        """Return the current nested Rust wire schema.

        Current modular options are already nested.  The method intentionally
        rejects the old flat RSRS-args schema rather than silently translating
        it differently from ``rsrs-exps``.
        """
        values = self.to_mapping()
        required = {"tree", "sampling", "rank", "null_space", "near_extraction"}
        missing = sorted(required - set(values))
        if missing:
            raise ValueError(
                "RsrsOptions requires the current nested schema; missing "
                + ", ".join(missing)
            )
        return values


__all__ = ["RsrsOptions"]
