"""Sample-fed RSRS factors with independently scoped BLAS threads."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from threadpoolctl import threadpool_limits

try:
    from ._bempp_rsrs import (
        RsrsFactorsC32 as _NativeRsrsFactorsC32,
        RsrsFactorsC64 as _NativeRsrsFactorsC64,
        RsrsFactorsF32 as _NativeRsrsFactorsF32,
        RsrsFactorsF64 as _NativeRsrsFactorsF64,
        RsrsSessionC32 as _NativeRsrsSessionC32,
        RsrsSessionC64 as _NativeRsrsSessionC64,
        RsrsSessionF32 as _NativeRsrsSessionF32,
        RsrsSessionF64 as _NativeRsrsSessionF64,
        generate_test_entries,
        generate_test_rows,
    )
except ImportError:  # source-tree tools can import the façade before building Rust
    _NativeRsrsFactorsC32 = _NativeRsrsFactorsC64 = None
    _NativeRsrsFactorsF32 = _NativeRsrsFactorsF64 = None
    _NativeRsrsSessionC32 = _NativeRsrsSessionC64 = None
    _NativeRsrsSessionF32 = _NativeRsrsSessionF64 = None

    def generate_test_rows(*args: Any, **kwargs: Any):
        raise ImportError("the native RSRS extension is not installed")

    def generate_test_entries(*args: Any, **kwargs: Any):
        raise ImportError("the native RSRS extension is not installed")


try:
    from ._bempp_rsrs import tetraleaf_fixed_rank_sample_rows
except ImportError:
    def tetraleaf_fixed_rank_sample_rows(*args: Any, **kwargs: Any):
        raise ImportError("the native RSRS extension was not built with the tetraleaf feature")


try:
    from ._bempp_rsrs import application_commit_policies
except ImportError:
    def application_commit_policies():
        return ["serial"]

try:
    from ._bempp_rsrs import factor_snapshot_formats
except ImportError:
    def factor_snapshot_formats():
        return ["json"]


from .samples import SampleBundle, SampleConvention


def _session_for(points: Any, options: Mapping[str, Any]):
    points_array = np.asarray(points)
    if points_array.ndim != 2 or points_array.shape[1] != 3:
        raise ValueError("points must have shape (n, 3)")
    dtype = np.dtype(options.get("dtype", np.float64))
    native_options = dict(options)
    native_options.pop("dtype", None)
    # Planner selection is a Python-side concern.  The native session uses
    # the Bempp-compatible planner unless the caller explicitly asks for the
    # optional Tetraleaf preflight below; never pass this extension key to
    # serde's RSRS configuration.
    native_options.pop("planner_backend", None)
    tree = native_options.get("tree")
    if isinstance(tree, dict):
        tree = dict(tree)
        tree.pop("planner_backend", None)
        tree.pop("backend", None)
        native_options["tree"] = tree
    if dtype == np.dtype(np.complex64):
        session_type = RsrsSessionC32
    elif dtype == np.dtype(np.complex128):
        session_type = RsrsSessionC64
    elif dtype == np.dtype(np.float32):
        session_type = RsrsSessionF32
    else:
        session_type = RsrsSessionF64
    return session_type(points_array, json.dumps(native_options))


def required_sample_rows(points: Any, options: Mapping[str, Any]) -> int:
    """Return the native octree plan's required sample-row count."""
    tree_options = options.get("tree", {})
    if not isinstance(tree_options, Mapping):
        tree_options = {}
    planner = str(options.get("planner_backend", tree_options.get("planner_backend", "bempp"))).lower()
    if planner in {"tetraleaf", "tetra", "tetraleaf_octree"}:
        return int(sample_plan(points, options)["required_rows"])
    return int(_session_for(points, options).required_sample_rows)


def initial_sample_rows(points: Any, options: Mapping[str, Any]) -> int:
    """Ask for the fixed plan budget or the first active tolerance level."""
    if options.get("rank", {}).get("type") == "fixed":
        return required_sample_rows(points, options)
    return int(_session_for(points, options).initial_sample_rows)


def initial_sampling_request(points: Any, options: Mapping[str, Any]):
    """Return plan levels, requesting level, active DOFs and requested rows."""
    if str(options.get("planner_backend", "bempp")).lower() in {"tetraleaf", "tetra", "tetraleaf_octree"}:
        return [], None, len(points), required_sample_rows(points, options)
    return _session_for(points, options)._native.initial_sampling_request()


def sample_plan(
    points: Any,
    options: Mapping[str, Any],
    *,
    requested_rows: int | None = None,
) -> dict[str, Any]:
    """Describe the native RSRS sample budget before loading any samples.

    Fixed-rank plans have a deterministic minimum row count.  Tolerance-ranked
    plans deliberately retain the user's requested prefix and let the native
    factorization report a deficit, because the eventual ranks are data
    dependent.  This function makes that distinction explicit for experiment
    planners without duplicating the octree scheduling logic in Python.
    """
    tree_options = options.get("tree", {})
    if not isinstance(tree_options, Mapping):
        tree_options = {}
    planner = str(options.get("planner_backend", tree_options.get("planner_backend", "bempp"))).lower()
    rank = dict(options.get("rank", {}))
    rank_type = str(rank.get("type", "tolerance")).lower()
    if planner in {"tetraleaf", "tetra", "tetraleaf_octree"}:
        if rank_type != "fixed":
            raise ValueError("the Tetraleaf planner currently supports fixed-rank preflight only")
        tree = dict(tree_options)
        maximum_level = int(tree.get("maximum_level", tree.get("maximum_depth", tree.get("max_tree_depth", 16))))
        # Tetraleaf's ``max_fine_keys`` controls topology refinement, not the
        # RSRS leaf size.  Defaulting to the point count preserves every input
        # point while allowing callers to choose a stricter topology budget.
        max_fine_keys = int(tree.get("max_fine_keys", np.asarray(points).shape[0]))
        minimum_level = int(tree.get("minimum_level", 1))
        padding = options.get("sampling", {}).get("oversampling", 8)
        percentage = isinstance(padding, Mapping)
        required = int(tetraleaf_fixed_rank_sample_rows(
            np.asarray(points, dtype=np.float64), maximum_level, max_fine_keys,
            minimum_level, int(rank.get("value", rank.get("rank", 0))),
            int(padding["legacy_percentage"] if percentage else padding),
            int(options.get("sampling", {}).get("minimum_rows", 0)), percentage,
        ))
        dimension = int(np.asarray(points).shape[0])
    else:
        session = _session_for(points, options)
        required = int(session.required_sample_rows)
        dimension = int(session.dimension)
    fixed_rank = rank_type == "fixed"
    requested = None if requested_rows is None else int(requested_rows)
    if requested is not None and requested < 0:
        raise ValueError("requested_rows must be non-negative")
    if fixed_rank:
        feasible = requested is None or requested >= required
        decision = "sufficient" if feasible else "insufficient"
    else:
        feasible = None
        decision = "runtime_check"
    return {
        "dimension": dimension,
        "rank_mode": "fixed" if fixed_rank else "tolerance",
        "required_rows": required,
        "requested_rows": requested,
        "feasible_without_factorization": feasible,
        "decision": decision,
    }


def factorize(
    points: Any,
    samples: SampleBundle,
    options: Mapping[str, Any],
    *,
    blas_threads: int = 1,
) -> _Factors:
    """Factorize a precomputed sample bundle without a Python callback.

    This is the preferred Python entry point.  It performs planning and the
    exact native factorization once; insufficient samples are reported by the
    Rust binding and are never generated implicitly.
    """
    options_with_dtype = dict(options)
    if "dtype" not in options_with_dtype:
        options_with_dtype["dtype"] = np.asarray(samples.y_test).dtype
    from .session import RsrsSession

    dtype = np.dtype(options_with_dtype["dtype"])
    session = RsrsSession(points, options_with_dtype, dtype=dtype)
    with threadpool_limits(limits=max(1, int(blas_threads)), user_api="blas"):
        return session.factorize(samples)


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

    def save_snapshot(self, path: str | Path) -> None:
        """Atomically save the native sampled-RSRS factor collection."""
        self._native.save_snapshot(str(path))

    def matmat(self, values: Any, **kwargs: Any) -> Any:
        # This limit applies only while native RSRS/RLST kernels run. Python
        # target operators and FMMs used before or after this call retain their
        # own OpenMP/BLAS settings.
        with threadpool_limits(limits=self._blas_threads, user_api="blas"):
            values = np.asarray(values)
            if self._dtype.kind == "f" and np.iscomplexobj(values):
                re = self._native.matmat(np.asarray(values.real, dtype=self._dtype), **kwargs)
                im = self._native.matmat(np.asarray(values.imag, dtype=self._dtype), **kwargs)
                return re + 1j * im
            return self._native.matmat(np.asarray(values, dtype=self._dtype), **kwargs)

    def matvec(self, values: Any, **kwargs: Any) -> Any:
        array = np.asarray(values)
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

    def inverse_adjoint_matmat(self, values: Any, **kwargs: Any) -> Any:
        kwargs["adjoint"] = True
        kwargs["inverse"] = True
        return self.matmat(values, **kwargs)

    def inverse_adjoint_matvec(self, values: Any, **kwargs: Any) -> Any:
        kwargs["adjoint"] = True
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


class RsrsFactorsF32(_Factors):
    pass


class RsrsFactorsC32(_Factors):
    pass


def load_factor_snapshot(path: str | Path, *, dtype: Any, dimension: int,
                         apply_threads: int = 1) -> _Factors:
    """Restore standalone factors using the scalar type recorded by the experiment."""
    dtype = np.dtype(dtype)
    classes = {
        np.dtype(np.float32): (_NativeRsrsFactorsF32, RsrsFactorsF32),
        np.dtype(np.float64): (_NativeRsrsFactorsF64, RsrsFactorsF64),
        np.dtype(np.complex64): (_NativeRsrsFactorsC32, RsrsFactorsC32),
        np.dtype(np.complex128): (_NativeRsrsFactorsC64, RsrsFactorsC64),
    }
    native, wrapper = classes[dtype]
    if dimension < 1 or apply_threads < 1:
        raise ValueError("dimension and apply_threads must be positive")
    return wrapper(native.load_snapshot(str(path), apply_threads, dimension), 1, dtype)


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

    @property
    def initial_sample_rows(self) -> int:
        return self._native.initial_sample_rows

    def level_sample_rows(self, minimum_rank: int = 1) -> list[int]:
        """Return the native planner's sample budget for each tree level."""
        method = getattr(self._native, "level_sample_rows", None)
        if method is None:
            raise RuntimeError("the installed RSRS extension lacks the native per-level sample API")
        return [int(value) for value in method(int(minimum_rank))]

    def factorize(self, *args: Any, **kwargs: Any) -> _Factors:
        with threadpool_limits(limits=self._blas_threads, user_api="blas"):
            native = self._native.factorize(*args, **kwargs)
        return self._factors_type(native, self._blas_threads, self._dtype)

    def factorize_bundle(self, samples: SampleBundle) -> _Factors:
        """Factorize one validated :class:`SampleBundle` in this session."""
        samples.validate(dimension=self.dimension)
        if self._dtype.kind == "f" and np.iscomplexobj(samples.y_test):
            raise TypeError("complex sample bundles require a complex RSRS session")
        return self.factorize(
            np.asarray(samples.y_test, dtype=self._dtype),
            np.asarray(samples.y_sketch, dtype=self._dtype),
            None if samples.z_test is None else np.asarray(samples.z_test, dtype=self._dtype),
            None if samples.z_sketch is None else np.asarray(samples.z_sketch, dtype=self._dtype),
            z_adjoint=samples.z_convention == SampleConvention.ADJOINT,
        )

    def factorize_sketches(self, *args: Any, **kwargs: Any) -> _Factors:
        with threadpool_limits(limits=self._blas_threads, user_api="blas"):
            native = self._native.factorize_sketches(*args, **kwargs)
        return self._factors_type(native, self._blas_threads, self._dtype)

    def factorize_dense(self, *args: Any, **kwargs: Any) -> _Factors:
        with threadpool_limits(limits=self._blas_threads, user_api="blas"):
            native = self._native.factorize_dense(*args, **kwargs)
        return self._factors_type(native, self._blas_threads, self._dtype)

    def factorize_hdf5(self, *args: Any, **kwargs: Any) -> _Factors:
        if self._dtype in (np.dtype(np.float32), np.dtype(np.complex64)):
            raise TypeError(
                "HDF5 working-cache factorization currently supports only "
                "float64 and complex128 caches; use in-memory samples for "
                "float32/complex64"
            )
        with threadpool_limits(limits=self._blas_threads, user_api="blas"):
            native = self._native.factorize_hdf5(*args, **kwargs)
        return self._factors_type(native, self._blas_threads, self._dtype)

    def load_factor_snapshot(self, path: str | Path) -> _Factors:
        """Restore a previously saved sampled-RSRS factor collection."""
        with threadpool_limits(limits=self._blas_threads, user_api="blas"):
            native = self._native.load_factor_snapshot(str(path))
        return self._factors_type(native, self._blas_threads, self._dtype)


class RsrsSessionF64(_Session):
    _native_type = _NativeRsrsSessionF64
    _factors_type = RsrsFactorsF64

    def __init__(self, points: Any, options_json: str):
        super().__init__(points, options_json)
        self._dtype = np.dtype(np.float64)


class RsrsSessionF32(_Session):
    _native_type = _NativeRsrsSessionF32
    _factors_type = RsrsFactorsF32

    def __init__(self, points: Any, options_json: str):
        super().__init__(points, options_json)
        self._dtype = np.dtype(np.float32)


class RsrsSessionC64(_Session):
    _native_type = _NativeRsrsSessionC64
    _factors_type = RsrsFactorsC64

    def __init__(self, points: Any, options_json: str):
        super().__init__(points, options_json)
        self._dtype = np.dtype(np.complex128)


class RsrsSessionC32(_Session):
    _native_type = _NativeRsrsSessionC32
    _factors_type = RsrsFactorsC32

    def __init__(self, points: Any, options_json: str):
        super().__init__(points, options_json)
        self._dtype = np.dtype(np.complex64)


__all__ = [
    "SampleBundle",
    "factorize",
    "required_sample_rows",
    "sample_plan",
    "initial_sample_rows",
    "initial_sampling_request",
    "RsrsSessionF64",
    "RsrsSessionF32",
    "RsrsSessionC64",
    "RsrsSessionC32",
    "load_factor_snapshot",
    "RsrsFactorsF32",
    "RsrsFactorsF64",
    "RsrsFactorsC32",
    "RsrsFactorsC64",
    "generate_test_rows",
    "generate_test_entries",
    "tetraleaf_fixed_rank_sample_rows",
]

# Stable façade restored from the earlier Python sample-interface branch.  The
# low-level classes above remain exported for compatibility and diagnostics.
from .config import RsrsOptions  # noqa: E402
from .factors import RsrsFactors, RsrsLinearOperator  # noqa: E402
from .session import InsufficientSamplesError, NeedsSamples, RsrsSession  # noqa: E402

__all__ += [
    "InsufficientSamplesError",
    "NeedsSamples",
    "RsrsFactors",
    "RsrsLinearOperator",
    "RsrsOptions",
    "RsrsSession",
]
