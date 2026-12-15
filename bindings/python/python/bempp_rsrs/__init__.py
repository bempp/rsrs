"""Sample-fed RSRS factors with independently scoped BLAS threads."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from threadpoolctl import threadpool_limits

from ._bempp_rsrs import (
    RsrsFactorsC64 as _NativeRsrsFactorsC64,
    RsrsFactorsF64 as _NativeRsrsFactorsF64,
    RsrsSessionC64 as _NativeRsrsSessionC64,
    RsrsSessionF64 as _NativeRsrsSessionF64,
    generate_test_entries,
    generate_test_rows,
)


class _Factors:
    def __init__(self, native: Any, blas_threads: int, dtype: Any):
        self._native = native
        self._blas_threads = max(1, int(blas_threads))
        self._report = json.loads(native.report_json)
        self._dtype = np.dtype(dtype)

    @property
    def report_json(self) -> str:
        return self._native.report_json

    @property
    def report(self) -> dict[str, Any]:
        return self._report

    @property
    def dimension(self) -> int:
        return int(self._report.get("dimension", 0))

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    def matmat(self, values: Any, **kwargs: Any) -> Any:
        # This limit applies only while native RSRS/RLST kernels run. Python
        # target operators and FMMs used before or after this call retain their
        # own OpenMP/BLAS settings.
        with threadpool_limits(limits=self._blas_threads, user_api="blas"):
            return self._native.matmat(values, **kwargs)

    def matvec(self, values: Any, **kwargs: Any) -> Any:
        array = np.asarray(values, dtype=self._dtype)
        result = self.matmat(array.reshape((-1, 1)), **kwargs)
        return np.asarray(result)[:, 0]

    def inverse_matmat(self, values: Any, **kwargs: Any) -> Any:
        kwargs["inverse"] = True
        return self.matmat(values, **kwargs)

    def inverse_matvec(self, values: Any, **kwargs: Any) -> Any:
        kwargs["inverse"] = True
        return self.matvec(values, **kwargs)

    def inverse_transpose_matmat(self, values: Any, **kwargs: Any) -> Any:
        kwargs["transpose"] = True
        kwargs["inverse"] = True
        return self.matmat(values, **kwargs)

    def inverse_transpose_matvec(self, values: Any, **kwargs: Any) -> Any:
        kwargs["transpose"] = True
        kwargs["inverse"] = True
        return self.matvec(values, **kwargs)

    def transpose_matmat(self, values: Any, **kwargs: Any) -> Any:
        kwargs["transpose"] = True
        return self.matmat(values, **kwargs)

    def transpose_matvec(self, values: Any, **kwargs: Any) -> Any:
        kwargs["transpose"] = True
        return self.matvec(values, **kwargs)

    def adjoint_matmat(self, values: Any, **kwargs: Any) -> Any:
        kwargs["adjoint"] = True
        return self.matmat(values, **kwargs)

    def adjoint_matvec(self, values: Any, **kwargs: Any) -> Any:
        kwargs["adjoint"] = True
        return self.matvec(values, **kwargs)

    def apply(self, values: Any, *, transpose: bool = False,
              conjugate: bool = False, inverse: bool = False) -> Any:
        """Apply the factor or its inverse.

        ``transpose`` selects the algebraic transpose. ``conjugate`` selects
        the Hermitian adjoint; it is intentionally not used for RSRS Z-sample
        construction, which requires the algebraic transpose only.
        """
        # Preserve the legacy transpose+conjugate spelling for an adjoint,
        # while sending the native binding its distinct mode flags.
        if conjugate:
            transpose = False
        return self.matmat(values, transpose=transpose, adjoint=conjugate,
                           inverse=inverse)

    def aslinearoperator(self, *, inverse: bool = False, transpose: bool = False,
                         adjoint: bool = False) -> Any:
        from scipy.sparse.linalg import LinearOperator
        if adjoint and transpose:
            raise ValueError("transpose and adjoint are mutually exclusive")
        shape = (self.dimension, self.dimension)
        return LinearOperator(
            shape,
            matvec=lambda x: self.matvec(x, inverse=inverse,
                                          transpose=transpose, adjoint=adjoint),
            dtype=self._dtype,
        )


class RsrsFactorsF64(_Factors):
    pass


class RsrsFactorsC64(_Factors):
    pass


class _Session:
    _native_type: type
    _factors_type: type[_Factors]

    def __init__(self, points: Any, options_json: str):
        options = json.loads(options_json)
        self._blas_threads = max(
            1, int(options.get("threads", {}).get("blas_threads", 1))
        )
        self._native = self._native_type(points, options_json)

    @property
    def dimension(self) -> int:
        return self._native.dimension

    @property
    def required_sample_rows(self) -> int:
        return self._native.required_sample_rows

    def factorize(self, *args: Any, **kwargs: Any) -> _Factors:
        with threadpool_limits(limits=self._blas_threads, user_api="blas"):
            native = self._native.factorize(*args, **kwargs)
        return self._factors_type(native, self._blas_threads, self._dtype)

    def factorize_sketches(self, *args: Any, **kwargs: Any) -> _Factors:
        with threadpool_limits(limits=self._blas_threads, user_api="blas"):
            native = self._native.factorize_sketches(*args, **kwargs)
        return self._factors_type(native, self._blas_threads, self._dtype)

    def factorize_dense(self, *args: Any, **kwargs: Any) -> _Factors:
        with threadpool_limits(limits=self._blas_threads, user_api="blas"):
            native = self._native.factorize_dense(*args, **kwargs)
        return self._factors_type(native, self._blas_threads, self._dtype)

    def factorize_hdf5(self, *args: Any, **kwargs: Any) -> _Factors:
        with threadpool_limits(limits=self._blas_threads, user_api="blas"):
            native = self._native.factorize_hdf5(*args, **kwargs)
        return self._factors_type(native, self._blas_threads, self._dtype)


class RsrsSessionF64(_Session):
    _native_type = _NativeRsrsSessionF64
    _factors_type = RsrsFactorsF64

    def __init__(self, points: Any, options_json: str):
        super().__init__(points, options_json)
        self._dtype = np.dtype(np.float64)


class RsrsSessionC64(_Session):
    _native_type = _NativeRsrsSessionC64
    _factors_type = RsrsFactorsC64

    def __init__(self, points: Any, options_json: str):
        super().__init__(points, options_json)
        self._dtype = np.dtype(np.complex128)


__all__ = [
    "RsrsSessionF64",
    "RsrsSessionC64",
    "RsrsFactorsF64",
    "RsrsFactorsC64",
    "generate_test_rows",
    "generate_test_entries",
]
