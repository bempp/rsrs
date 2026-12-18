"""SciPy-compatible view of a completed native RSRS factorization."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.sparse.linalg import LinearOperator


class RsrsFactors:
    def __init__(self, native: Any):
        self._native = native
        self._report = dict(getattr(native, "report", {}))

    @property
    def report(self) -> dict[str, Any]:
        return dict(self._report)

    @property
    def report_json(self) -> str:
        return self._native.report_json

    @property
    def dimension(self) -> int:
        return int(self._native.dimension)

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(self._native.dtype)

    def apply(self, values, *, transpose=False, conjugate=False, inverse=False):
        array = np.ascontiguousarray(values, dtype=self.dtype)
        if array.ndim not in (1, 2):
            raise ValueError("factor input must be a vector or matrix")
        result = self._native.matmat(
            array.reshape(self.dimension, 1) if array.ndim == 1 else array,
            transpose=bool(transpose) and not conjugate,
            adjoint=bool(conjugate),
            inverse=bool(inverse),
        )
        result = np.asarray(result)
        return result[:, 0] if array.ndim == 1 else result

    def matvec(self, vector):
        return self.apply(vector)

    def matmat(self, matrix):
        return self.apply(matrix)

    def transpose_matvec(self, vector):
        return self.apply(vector, transpose=True)

    def transpose_matmat(self, matrix):
        return self.apply(matrix, transpose=True)

    def adjoint_matvec(self, vector):
        return self.apply(vector, conjugate=True)

    def adjoint_matmat(self, matrix):
        return self.apply(matrix, conjugate=True)

    def inverse_matvec(self, vector):
        return self.apply(vector, inverse=True)

    def inverse_matmat(self, matrix):
        return self.apply(matrix, inverse=True)

    def inverse_transpose_matvec(self, vector):
        return self.apply(vector, transpose=True, inverse=True)

    def inverse_transpose_matmat(self, matrix):
        return self.apply(matrix, transpose=True, inverse=True)

    def inverse_adjoint_matvec(self, vector):
        return self.apply(vector, conjugate=True, inverse=True)

    def inverse_adjoint_matmat(self, matrix):
        return self.apply(matrix, conjugate=True, inverse=True)

    def aslinearoperator(self, *, inverse: bool = False) -> "RsrsLinearOperator":
        return RsrsLinearOperator(self, inverse=inverse)


class RsrsLinearOperator(LinearOperator):
    def __init__(self, factors: RsrsFactors, *, inverse: bool = False):
        self.factors = factors
        self.inverse = bool(inverse)
        super().__init__(dtype=factors.dtype, shape=(factors.dimension, factors.dimension))

    def _matvec(self, vector):
        return self.factors.apply(vector, inverse=self.inverse)

    def _matmat(self, matrix):
        return self.factors.apply(matrix, inverse=self.inverse)

    def _rmatvec(self, vector):
        return self.factors.apply(vector, conjugate=True, inverse=self.inverse)


__all__ = ["RsrsFactors", "RsrsLinearOperator"]
