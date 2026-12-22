//! Numerical choices for sample-driven RSRS.

use crate::configuration::{PivotMethod, SampleUse, TileSchedulingPolicy};
use crate::regularized_least_squares::{Regularization, RegularizedLeastSquaresMethod};
use rlst::RlstScalar;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NullificationMethod<Real> {
    Projection {
        solver: RegularizedLeastSquaresMethod,
        regularization: Regularization<Real>,
    },
    Qr {
        tolerance: Real,
    },
    Svd {
        tolerance: Real,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtractionOptions<Real> {
    pub solver: RegularizedLeastSquaresMethod,
    pub regularization: Regularization<Real>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PivotOptions<Real> {
    pub method: PivotMethod,
    pub shift: Real,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SampledFactorizationOptions<Item: RlstScalar> {
    pub ram_workspace_policy: crate::configuration::RamWorkspacePolicy,
    /// Shared cache-consumption policy selected by the Python runner.
    pub sample_use: SampleUse,
    /// Safety padding used by the native per-level budget checks.
    pub sample_oversampling: crate::configuration::Oversampling,
    /// Whether falling below a native budget is an error or a user-authorized
    /// capped run whose measured accuracy may be worse.
    pub fail_if_insufficient: bool,
    pub nullification: NullificationMethod<Item::Real>,
    pub near_extraction: ExtractionOptions<Item::Real>,
    pub diagonal_extraction: ExtractionOptions<Item::Real>,
    pub near_pivot: PivotOptions<Item::Real>,
    pub diagonal_pivot: PivotOptions<Item::Real>,
    /// Soft upper bound for the union of sample columns materialized by one
    /// read-only joint-batch snapshot. A single cycle is never split, so a
    /// cycle whose near field is wider than this limit remains intact.
    pub snapshot_tile_columns: Option<usize>,
    /// Optional soft cap for the sample matrices in one immutable snapshot.
    /// The effective column limit is derived from the scalar size, sample
    /// rows, and number of Y/Z families, then combined with the explicit
    /// `snapshot_tile_columns` limit. ID and LU sample updates use the same
    /// budget to size groups of independent cycles and sample row windows.
    /// This excludes resident factors, the backing cache and library overhead.
    pub maximum_batch_workspace_bytes: Option<usize>,
    /// Scheduling policy for batches that were split into snapshot tiles.
    pub tile_scheduling_policy: TileSchedulingPolicy,
    /// Retain numerical panels per Rayon worker across cycles and levels.
    /// Disabling this trades repeated allocation for lower retained scratch
    /// memory after a worker processes an unusually large local problem.
    pub reuse_worker_workspaces: bool,
    /// Optional Rayon worker count selected independently at each level.
    /// When absent, the factorization uses the fixed count passed by the API.
    pub rayon_threads_by_level: Option<Vec<usize>>,
}
