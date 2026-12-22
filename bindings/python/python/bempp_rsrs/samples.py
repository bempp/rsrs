"""Validated row-oriented samples at the Python/native boundary."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np


class SampleConvention(str, Enum):
    TRANSPOSE = "transpose"
    ADJOINT = "adjoint"


def _matrix(name: str, value: Any) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a matrix, got {array.shape}")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"{name} must have numeric dtype")
    # PyO3 accepts strided arrays and packs them directly into RLST storage.
    return array


@dataclass(frozen=True)
class SampleBundle:
    """One immutable sample hand-off.

    Rows are samples and columns are operator coordinates.  The Z family is
    the algebraic transpose by default; Hermitian/adjoint caches must opt in
    explicitly so complex data is never silently conjugated.
    """

    y_test: Any
    y_sketch: Any
    z_test: Any | None = None
    z_sketch: Any | None = None
    z_convention: SampleConvention = SampleConvention.TRANSPOSE

    def __post_init__(self) -> None:
        object.__setattr__(self, "z_convention", SampleConvention(self.z_convention))
        object.__setattr__(self, "y_test", _matrix("y_test", self.y_test))
        object.__setattr__(self, "y_sketch", _matrix("y_sketch", self.y_sketch))
        if self.z_test is not None:
            object.__setattr__(self, "z_test", _matrix("z_test", self.z_test))
        if self.z_sketch is not None:
            object.__setattr__(self, "z_sketch", _matrix("z_sketch", self.z_sketch))
        self.validate()

    @property
    def rows(self) -> int:
        return int(self.y_test.shape[0])

    @property
    def sample_count(self) -> int:
        return self.rows

    @property
    def dimension(self) -> int:
        return int(self.y_test.shape[1])

    @property
    def has_z(self) -> bool:
        return self.z_test is not None

    def validate(self, *, require_z: bool = False, dimension: int | None = None) -> None:
        if self.y_test.shape != self.y_sketch.shape:
            raise ValueError("y_test and y_sketch shapes differ")
        if dimension is not None and self.dimension != int(dimension):
            raise ValueError(
                f"sample dimension {self.dimension} does not match operator dimension {dimension}"
            )
        if self.y_test.dtype != self.y_sketch.dtype:
            raise TypeError("y_test and y_sketch dtypes differ")
        if (self.z_test is None) != (self.z_sketch is None):
            raise ValueError("z_test and z_sketch must both be present or absent")
        if require_z and self.z_test is None:
            raise ValueError("this factorization requires Z samples")
        if self.z_test is not None:
            if self.z_test.shape != self.y_test.shape or self.z_sketch.shape != self.y_test.shape:
                raise ValueError("Y and Z families must have identical shapes")
            if self.z_test.dtype != self.y_test.dtype or self.z_sketch.dtype != self.y_test.dtype:
                raise TypeError("all sample arrays must have identical dtypes")

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> "SampleBundle":
        """Create a bundle from stable cache-family names."""
        return cls(
            values["y_test"], values["y_sketch"],
            values.get("z_test"), values.get("z_sketch"),
            values.get("z_convention", SampleConvention.TRANSPOSE),
        )


__all__ = ["SampleBundle", "SampleConvention"]
