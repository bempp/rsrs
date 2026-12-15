"""High-level restart-based Python boundary for modular RSRS."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import RsrsOptions
from .factors import RsrsFactors
from .samples import SampleBundle, SampleConvention


@dataclass(frozen=True)
class NeedsSamples:
    y_rows: int
    z_rows: int
    total_required: int
    level: int | None = None
    limiting_box: int | None = None


class InsufficientSamplesError(RuntimeError):
    """A factorization attempt stopped because its supplied cache was short."""

    def __init__(self, request: NeedsSamples, message: str | None = None):
        self.request = request
        super().__init__(message or (
            "RSRS cannot continue with the supplied cache: "
            f"need {request.y_rows} additional Y rows and "
            f"{request.z_rows} additional Z rows "
            f"({request.total_required} total rows required)"
        ))


def _request_from_error(message: str, available: int) -> NeedsSamples:
    match = re.search(r"need (\d+) additional Y rows and (\d+) additional Z rows \((\d+) total", message)
    if match:
        return NeedsSamples(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    return NeedsSamples(0, 0, available)


class RsrsSession:
    """One disposable sample-fed factorization attempt.

    A sample deficit invalidates the attempt.  Extend the cache and construct
    a fresh session rather than adding rows to a partially transformed state.
    """

    def __init__(self, points: Any, options: RsrsOptions | dict[str, Any], *, dtype=np.float64):
        try:
            from ._bempp_rsrs import (
                RsrsSessionC32,
                RsrsSessionC64,
                RsrsSessionF32,
                RsrsSessionF64,
            )
        except ImportError as exc:  # pragma: no cover
            raise ImportError("the native RSRS extension is not installed") from exc
        self.dtype = np.dtype(dtype)
        if self.dtype not in (
            np.dtype(np.float32), np.dtype(np.float64),
            np.dtype(np.complex64), np.dtype(np.complex128),
        ):
            raise TypeError("RSRS Python sessions support float32, float64, complex64, and complex128")
        mapping = options.to_json_mapping() if isinstance(options, RsrsOptions) else dict(options)
        self._symmetry = str(mapping.get("symmetry", "general")).lower()
        native_type = {
            np.dtype(np.float32): RsrsSessionF32,
            np.dtype(np.float64): RsrsSessionF64,
            np.dtype(np.complex64): RsrsSessionC32,
            np.dtype(np.complex128): RsrsSessionC64,
        }[self.dtype]
        self._native = native_type(np.ascontiguousarray(points, dtype=np.float64), json.dumps(mapping))
        self._started = False

    @property
    def dimension(self) -> int:
        return int(self._native.dimension)

    @property
    def required_sample_rows(self) -> int:
        return int(self._native.required_sample_rows)

    @property
    def requires_z(self) -> bool:
        return self.required_sample_rows > 0 and self._native_options_require_z

    @property
    def _native_options_require_z(self) -> bool:
        # The native planner's general mode uses both families.  Symmetric and
        # Hermitian modes can use the Y family alone.
        return getattr(self, "_symmetry", "general") == "general"

    def factorize(self, samples: SampleBundle) -> RsrsFactors:
        if self._started:
            raise RuntimeError("this RSRS factorization attempt was already used")
        samples.validate(require_z=self.requires_z)
        if samples.dimension != self.dimension:
            raise ValueError(f"sample dimension {samples.dimension} does not match {self.dimension}")
        if samples.z_convention is not SampleConvention.TRANSPOSE:
            raise ValueError("the current native RSRS sample path requires algebraic-transpose Z samples")
        self._started = True
        try:
            native = self._native.factorize(
                samples.y_test,
                samples.y_sketch,
                samples.z_test,
                samples.z_sketch,
            )
        except RuntimeError as exc:
            request = _request_from_error(str(exc), samples.rows)
            raise InsufficientSamplesError(request, str(exc)) from exc
        # The low-level PyO3 object intentionally exposes only ``report_json``
        # and ``matmat``.  Wrap it once with the existing dtype/thread façade
        # before presenting the stable high-level factor object.
        from . import RsrsFactorsC32, RsrsFactorsC64, RsrsFactorsF32, RsrsFactorsF64

        wrapper_type = {
            np.dtype(np.float32): RsrsFactorsF32,
            np.dtype(np.float64): RsrsFactorsF64,
            np.dtype(np.complex64): RsrsFactorsC32,
            np.dtype(np.complex128): RsrsFactorsC64,
        }[self.dtype]
        return RsrsFactors(wrapper_type(native, 1, self.dtype))


__all__ = ["InsufficientSamplesError", "NeedsSamples", "RsrsSession"]
