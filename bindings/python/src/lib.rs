#![allow(clippy::useless_conversion)]

#[cfg(feature = "hdf5-store")]
use std::path::Path;
use std::{mem, sync::OnceLock};

use bempp_octree::{Octree, Point};
use mpi::{environment::Threading, topology::SimpleCommunicator};
use num_complex::{Complex32, Complex64};
use numpy::{ndarray::Array2, IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use rlst::{dense::array::DynArray, RlstScalar};
#[cfg(feature = "hdf5-store")]
use rsrs::hdf5_workspace::Hdf5SampleWorkspace;
#[cfg(feature = "hdf5-store")]
use rsrs_core::configuration::AdaptiveWorkspaceConfiguration;
use rsrs_core::dense_multilevel::{dense_levels_from_plan, DenseMultilevelFactorization};
#[cfg(feature = "hdf5-store")]
use rsrs_core::sample_workspace::MutableSampleWorkspace;
#[cfg(feature = "tetraleaf")]
use rsrs_core::scheduling::{BatchingStrategy, FixedRankSamplingMode};
use rsrs_core::{
    configuration::{
        IdAlgorithm, LeastSquaresAlgorithm, NullSpaceAlgorithm, RankSelection, RsrsConfiguration,
    },
    elementary_factor::FactorMode,
    factorized_operator::DenseFactorizedOperator,
    interpolative_decomposition::IdMethod,
    regularized_least_squares::{Regularization, RegularizedLeastSquaresMethod},
    sampled_id::{OwnedSampleProvider, SampleBlock, ZMode},
    sampled_multilevel::SampledMultilevelFactorization,
    sampled_options::{
        ExtractionOptions, NullificationMethod, PivotOptions, SampledFactorizationOptions,
    },
    scheduling::FactorizationPlan,
};
#[cfg(feature = "tetraleaf")]
use rsrs_octree::tetraleaf::fixed_rank_plan_from_tetraleaf_with_budget_options;
use rsrs_octree::{
    fixed_rank_plan_from_octree_with_budget_options, tolerance_plan_from_octree_with_options,
};
#[cfg(feature = "hdf5-store")]
use rsrs_samples::hdf5_store::Hdf5SketchCache;
use rsrs_samples::{
    generate_complex, generate_complex_indexed, generate_real, generate_real_indexed,
    GeneratorSpec, TestDistribution, TestFamily, GENERATOR_VERSION,
};
#[cfg(feature = "tetraleaf")]
use tetraleaf_octree::{morton, octree::OctreeOptions, PhysicalBox};

static MPI_INITIALIZED: OnceLock<Result<(), String>> = OnceLock::new();

#[cfg(feature = "hdf5-store")]
trait Hdf5WorkspaceScalar: RlstScalar {
    type Workspace: MutableSampleWorkspace<Self>;

    fn create_workspace(
        raw: &Path,
        workspace: &Path,
        rows: usize,
        block_columns: usize,
        budget_bytes: usize,
    ) -> Result<Self::Workspace, String>
    where
        Self: Sized;

    fn open_checkpoint_workspace(
        raw: &Path,
        workspace: &Path,
        current: &Path,
        rows: usize,
        block_columns: usize,
        budget_bytes: usize,
    ) -> Result<Self::Workspace, String>
    where
        Self: Sized;

    fn configure_adaptive(
        workspace: &mut Self::Workspace,
        configuration: Option<AdaptiveWorkspaceConfiguration>,
    );

    fn configure_checkpoint_retention(workspace: &mut Self::Workspace, retention: Option<usize>);
}

#[cfg(feature = "hdf5-store")]
impl Hdf5WorkspaceScalar for f64 {
    type Workspace = Hdf5SampleWorkspace<Self>;

    fn create_workspace(
        raw: &Path,
        workspace: &Path,
        rows: usize,
        block_columns: usize,
        budget_bytes: usize,
    ) -> Result<Self::Workspace, String> {
        Hdf5SampleWorkspace::create_real(raw, workspace, rows, block_columns, budget_bytes)
            .map_err(|error| error.to_string())
    }

    fn configure_adaptive(
        workspace: &mut Self::Workspace,
        configuration: Option<AdaptiveWorkspaceConfiguration>,
    ) {
        if let Some(configuration) = configuration {
            workspace.configure_adaptive_memory(configuration);
        }
    }

    fn configure_checkpoint_retention(workspace: &mut Self::Workspace, retention: Option<usize>) {
        workspace.set_checkpoint_retention(retention);
    }

    fn open_checkpoint_workspace(
        raw: &Path,
        workspace: &Path,
        current: &Path,
        rows: usize,
        block_columns: usize,
        budget_bytes: usize,
    ) -> Result<Self::Workspace, String> {
        Hdf5SampleWorkspace::open_real_checkpoint(
            raw,
            workspace,
            current,
            rows,
            block_columns,
            budget_bytes,
        )
        .map_err(|error| error.to_string())
    }
}

#[cfg(all(feature = "hdf5-store", any()))]
impl Hdf5WorkspaceScalar for f32 {
    type Workspace = Hdf5SampleWorkspace<Self>;

    fn create_workspace(
        raw: &Path,
        workspace: &Path,
        rows: usize,
        block_columns: usize,
        budget_bytes: usize,
    ) -> Result<Self::Workspace, String> {
        Hdf5SampleWorkspace::create_real(raw, workspace, rows, block_columns, budget_bytes)
            .map_err(|error| error.to_string())
    }

    fn configure_adaptive(
        workspace: &mut Self::Workspace,
        configuration: Option<AdaptiveWorkspaceConfiguration>,
    ) {
        if let Some(configuration) = configuration {
            workspace.configure_adaptive_memory(configuration);
        }
    }

    fn configure_checkpoint_retention(workspace: &mut Self::Workspace, retention: Option<usize>) {
        workspace.set_checkpoint_retention(retention);
    }

    fn open_checkpoint_workspace(
        raw: &Path,
        workspace: &Path,
        current: &Path,
        rows: usize,
        block_columns: usize,
        budget_bytes: usize,
    ) -> Result<Self::Workspace, String> {
        Hdf5SampleWorkspace::open_real_checkpoint(
            raw,
            workspace,
            current,
            rows,
            block_columns,
            budget_bytes,
        )
        .map_err(|error| error.to_string())
    }
}

#[cfg(feature = "hdf5-store")]
impl Hdf5WorkspaceScalar for Complex64 {
    type Workspace = Hdf5SampleWorkspace<Self>;

    fn create_workspace(
        raw: &Path,
        workspace: &Path,
        rows: usize,
        block_columns: usize,
        budget_bytes: usize,
    ) -> Result<Self::Workspace, String> {
        Hdf5SampleWorkspace::create_complex(raw, workspace, rows, block_columns, budget_bytes)
            .map_err(|error| error.to_string())
    }

    fn configure_adaptive(
        workspace: &mut Self::Workspace,
        configuration: Option<AdaptiveWorkspaceConfiguration>,
    ) {
        if let Some(configuration) = configuration {
            workspace.configure_adaptive_memory(configuration);
        }
    }

    fn configure_checkpoint_retention(workspace: &mut Self::Workspace, retention: Option<usize>) {
        workspace.set_checkpoint_retention(retention);
    }

    fn open_checkpoint_workspace(
        raw: &Path,
        workspace: &Path,
        current: &Path,
        rows: usize,
        block_columns: usize,
        budget_bytes: usize,
    ) -> Result<Self::Workspace, String> {
        Hdf5SampleWorkspace::open_complex_checkpoint(
            raw,
            workspace,
            current,
            rows,
            block_columns,
            budget_bytes,
        )
        .map_err(|error| error.to_string())
    }
}

#[cfg(all(feature = "hdf5-store", any()))]
impl Hdf5WorkspaceScalar for Complex32 {
    type Workspace = Hdf5SampleWorkspace<Self>;

    fn create_workspace(
        raw: &Path,
        workspace: &Path,
        rows: usize,
        block_columns: usize,
        budget_bytes: usize,
    ) -> Result<Self::Workspace, String> {
        Hdf5SampleWorkspace::create_complex(raw, workspace, rows, block_columns, budget_bytes)
            .map_err(|error| error.to_string())
    }

    fn configure_adaptive(
        workspace: &mut Self::Workspace,
        configuration: Option<AdaptiveWorkspaceConfiguration>,
    ) {
        if let Some(configuration) = configuration {
            workspace.configure_adaptive_memory(configuration);
        }
    }
}

fn test_distribution(name: &str) -> PyResult<TestDistribution> {
    match name.trim().to_ascii_lowercase().replace(['-', '_'], "").as_str() {
        "gaussian" | "realstandardnormal" => Ok(TestDistribution::Gaussian),
        "circularcomplexgaussian" | "circularcomplexstandardnormal" => {
            Ok(TestDistribution::CircularComplexGaussian)
        }
        "sparsejl" => Ok(TestDistribution::SparseJl),
        "complexsparsejl" => Ok(TestDistribution::ComplexSparseJl),
        "srht" => Ok(TestDistribution::Srht),
        _ => Err(PyValueError::new_err(format!(
            "unknown test distribution {name:?}; expected Gaussian, CircularComplexGaussian, SparseJL, ComplexSparseJL, or SRHT"
        ))),
    }
}

fn test_family(name: &str) -> PyResult<TestFamily> {
    match name.trim().to_ascii_lowercase().as_str() {
        "y" | "y_test" => Ok(TestFamily::Y),
        "z" | "z_test" => Ok(TestFamily::Z),
        _ => Err(PyValueError::new_err("test family must be 'y' or 'z'")),
    }
}

/// Generate a canonical row block shared by Rust and Python sampling.
#[pyfunction]
#[pyo3(signature = (distribution, seed, family, row_offset, rows, columns, complex_output=false, sparse_inverse_density=8, generator_version=GENERATOR_VERSION))]
#[allow(clippy::too_many_arguments, clippy::useless_conversion)]
fn generate_test_rows<'py>(
    py: Python<'py>,
    distribution: &str,
    seed: u64,
    family: &str,
    row_offset: usize,
    rows: usize,
    columns: usize,
    complex_output: bool,
    sparse_inverse_density: u32,
    generator_version: u32,
) -> PyResult<Bound<'py, PyAny>> {
    let mut specification =
        GeneratorSpec::new(seed, test_family(family)?, test_distribution(distribution)?)
            .with_sparse_inverse_density(sparse_inverse_density);
    specification.version = generator_version;
    if complex_output {
        let values = generate_complex(&specification, row_offset, rows, columns)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Array2::from_shape_vec((rows, columns), values)
            .expect("generated shape is valid")
            .into_pyarray_bound(py)
            .into_any())
    } else {
        let values = generate_real(&specification, row_offset, rows, columns)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Array2::from_shape_vec((rows, columns), values)
            .expect("generated shape is valid")
            .into_pyarray_bound(py)
            .into_any())
    }
}

/// Regenerate an arbitrary test submatrix in global coordinates. This is the
/// entry point used by tree-independent block caches.
#[pyfunction]
#[pyo3(signature = (distribution, seed, family, row_indices, column_indices, matrix_columns, complex_output=false, sparse_inverse_density=8, generator_version=GENERATOR_VERSION))]
#[allow(clippy::too_many_arguments, clippy::useless_conversion)]
fn generate_test_entries<'py>(
    py: Python<'py>,
    distribution: &str,
    seed: u64,
    family: &str,
    row_indices: PyReadonlyArray1<'_, usize>,
    column_indices: PyReadonlyArray1<'_, usize>,
    matrix_columns: usize,
    complex_output: bool,
    sparse_inverse_density: u32,
    generator_version: u32,
) -> PyResult<Bound<'py, PyAny>> {
    let rows = row_indices.as_slice()?.to_vec();
    let columns = column_indices.as_slice()?.to_vec();
    let mut specification =
        GeneratorSpec::new(seed, test_family(family)?, test_distribution(distribution)?)
            .with_sparse_inverse_density(sparse_inverse_density);
    specification.version = generator_version;
    if complex_output {
        let values = generate_complex_indexed(
            &specification,
            rows.iter().copied(),
            columns.iter().copied(),
            matrix_columns,
        )
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Array2::from_shape_vec((rows.len(), columns.len()), values)
            .expect("generated shape is valid")
            .into_pyarray_bound(py)
            .into_any())
    } else {
        let values = generate_real_indexed(
            &specification,
            rows.iter().copied(),
            columns.iter().copied(),
            matrix_columns,
        )
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Array2::from_shape_vec((rows.len(), columns.len()), values)
            .expect("generated shape is valid")
            .into_pyarray_bound(py)
            .into_any())
    }
}

fn ensure_mpi() -> Result<(), String> {
    MPI_INITIALIZED
        .get_or_init(|| {
            if let Some((universe, provided)) = mpi::initialize_with_threading(Threading::Multiple)
            {
                if provided < Threading::Serialized {
                    return Err(format!("MPI provides {provided:?}; Serialized is required"));
                }
                mem::forget(universe);
            }
            Ok(())
        })
        .clone()
}

fn plan(
    points: PyReadonlyArray2<'_, f64>,
    options: &RsrsConfiguration,
) -> PyResult<FactorizationPlan> {
    ensure_mpi().map_err(PyRuntimeError::new_err)?;
    let coordinates = points.as_array();
    if coordinates.shape().len() != 2 || coordinates.shape()[1] != 3 {
        return Err(PyRuntimeError::new_err("points must have shape (n, 3)"));
    }
    // bempp-octree uses Morton parents and assumes a non-degenerate 3-D
    // bounding box.  BIEGrid and many surface discretizations are planar,
    // so a constant third coordinate would otherwise make the root key its
    // own parent and trigger the octree's level-zero assertion.  Add a tiny,
    // deterministic spread only to the planning copy; all sample/operator
    // coordinates and their ordering remain unchanged.
    let mut planning_coordinates = coordinates.to_owned();
    for axis in 0..3 {
        let min = planning_coordinates
            .column(axis)
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let max = planning_coordinates
            .column(axis)
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        if (max - min).abs() <= f64::EPSILON * max.abs().max(1.0) {
            let scale = 1.0e-12 * (max.abs().max(1.0));
            for (index, value) in planning_coordinates.column_mut(axis).iter_mut().enumerate() {
                *value += scale * ((index & 1) as f64);
            }
        }
    }
    let octree_points = planning_coordinates
        .outer_iter()
        .enumerate()
        .map(|(index, row)| Point::new([row[0], row[1], row[2]], index))
        .collect::<Vec<_>>();
    let communicator = SimpleCommunicator::self_comm();
    let tree = Octree::new(
        &octree_points,
        options.tree.maximum_depth,
        options.tree.effective_leaf_size(),
        &communicator,
    );
    Ok(match options.rank {
        RankSelection::Fixed { rank } => fixed_rank_plan_from_octree_with_budget_options(
            &tree,
            options.tree.minimum_level,
            rank,
            options.sampling.oversampling,
            options.sampling.minimum_rows,
            options.sampling.fixed_rank_mode,
            options.batching_strategy,
        ),
        selection => tolerance_plan_from_octree_with_options(
            &tree,
            options.tree.minimum_level,
            selection,
            options.parent_rank_policy,
            options.batching_strategy,
        ),
    })
}

#[cfg(feature = "tetraleaf")]
#[pyfunction]
#[pyo3(signature = (points, maximum_level, max_fine_keys, minimum_level, rank, oversampling=8, minimum_rows=0, legacy_percentage=false))]
fn tetraleaf_fixed_rank_sample_rows(
    points: PyReadonlyArray2<'_, f64>,
    maximum_level: usize,
    max_fine_keys: usize,
    minimum_level: usize,
    rank: usize,
    oversampling: usize,
    minimum_rows: usize,
    legacy_percentage: bool,
) -> PyResult<usize> {
    let coordinates = points.as_array();
    if coordinates.shape().len() != 2 || coordinates.shape()[1] != 3 {
        return Err(PyValueError::new_err("points must have shape (n, 3)"));
    }
    if coordinates.shape()[0] == 0 {
        return Err(PyValueError::new_err("points must not be empty"));
    }
    let mut bounds = [
        f64::INFINITY,
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for row in coordinates.outer_iter() {
        for axis in 0..3 {
            bounds[axis] = bounds[axis].min(row[axis]);
            bounds[axis + 3] = bounds[axis + 3].max(row[axis]);
        }
    }
    for axis in 0..3 {
        if bounds[axis + 3] <= bounds[axis] {
            bounds[axis + 3] = bounds[axis] + 1.0e-12 * bounds[axis].abs().max(1.0);
        }
    }
    let domain = PhysicalBox::new(bounds);
    let fine_keys = coordinates
        .outer_iter()
        .map(|row| morton::from_physical_point([row[0], row[1], row[2]], &domain, maximum_level))
        .collect::<Vec<_>>();
    let communicator = SimpleCommunicator::self_comm();
    let tree = tetraleaf_octree::Octree::new(
        &fine_keys,
        OctreeOptions::new()
            .with_max_level(maximum_level)
            .with_max_fine_keys(max_fine_keys),
        &communicator,
    );
    let plan = fixed_rank_plan_from_tetraleaf_with_budget_options(
        &tree,
        &fine_keys,
        minimum_level,
        rank,
        if legacy_percentage { rsrs_core::configuration::Oversampling::Percentage { legacy_percentage: oversampling } } else { oversampling.into() },
        minimum_rows,
        FixedRankSamplingMode::PerLevel,
        BatchingStrategy::ConservativeDisjointNearFields,
    )
    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    Ok(plan.required_sample_rows)
}

fn least_squares(algorithm: LeastSquaresAlgorithm) -> RegularizedLeastSquaresMethod {
    match algorithm {
        LeastSquaresAlgorithm::Lu => RegularizedLeastSquaresMethod::Lu,
        LeastSquaresAlgorithm::Cholesky => RegularizedLeastSquaresMethod::Cholesky,
        LeastSquaresAlgorithm::Svd => RegularizedLeastSquaresMethod::Svd,
    }
}

fn array<Item>(source: PyReadonlyArray2<'_, Item>) -> DynArray<Item, 2>
where
    Item: RlstScalar + numpy::Element,
{
    let view = source.as_array();
    let (rows, columns) = view.dim();
    if view.t().is_standard_layout() {
        if let Some(flat) = view.as_slice_memory_order() {
            return DynArray::from_shape_and_vec([rows, columns], flat.to_vec());
        }
    }
    let mut result = DynArray::<Item, 2>::from_shape([rows, columns]);
    const TILE: usize = 32;
    for row_start in (0..rows).step_by(TILE) {
        for column_start in (0..columns).step_by(TILE) {
            for row in row_start..(row_start + TILE).min(rows) {
                for column in column_start..(column_start + TILE).min(columns) {
                    result[[row, column]] = view[[row, column]];
                }
            }
        }
    }
    result
}

fn numpy_array<'py, Item: RlstScalar + numpy::Element>(
    py: Python<'py>,
    source: &DynArray<Item, 2>,
) -> Bound<'py, PyArray2<Item>> {
    let values = (0..source.shape()[0])
        .flat_map(|row| (0..source.shape()[1]).map(move |column| source[[row, column]]))
        .collect::<Vec<_>>();
    Array2::from_shape_vec((source.shape()[0], source.shape()[1]), values)
        .expect("shape is valid")
        .into_pyarray_bound(py)
}

trait CanonicalTestScalar: RlstScalar {
    const DEFAULT_DISTRIBUTION: TestDistribution;
    fn generate_tests(
        spec: &GeneratorSpec,
        first_row: usize,
        rows: usize,
        columns: usize,
    ) -> Result<Vec<Self>, String>;
}

impl CanonicalTestScalar for f64 {
    const DEFAULT_DISTRIBUTION: TestDistribution = TestDistribution::Gaussian;

    fn generate_tests(
        spec: &GeneratorSpec,
        first_row: usize,
        rows: usize,
        columns: usize,
    ) -> Result<Vec<Self>, String> {
        generate_real(
            spec,
            first_row,
            rows,
            columns,
        )
        .map_err(|error| error.to_string())
    }
}

impl CanonicalTestScalar for f32 {
    const DEFAULT_DISTRIBUTION: TestDistribution = TestDistribution::Gaussian;

    fn generate_tests(
        spec: &GeneratorSpec,
        first_row: usize,
        rows: usize,
        columns: usize,
    ) -> Result<Vec<Self>, String> {
        generate_real(
            spec,
            first_row,
            rows,
            columns,
        )
        .map(|values| values.into_iter().map(|value| value as f32).collect())
        .map_err(|error| error.to_string())
    }
}

impl CanonicalTestScalar for Complex64 {
    const DEFAULT_DISTRIBUTION: TestDistribution = TestDistribution::CircularComplexGaussian;

    fn generate_tests(
        spec: &GeneratorSpec,
        first_row: usize,
        rows: usize,
        columns: usize,
    ) -> Result<Vec<Self>, String> {
        generate_complex(
            spec,
            first_row,
            rows,
            columns,
        )
        .map_err(|error| error.to_string())
    }
}

impl CanonicalTestScalar for Complex32 {
    const DEFAULT_DISTRIBUTION: TestDistribution = TestDistribution::CircularComplexGaussian;

    fn generate_tests(
        spec: &GeneratorSpec,
        first_row: usize,
        rows: usize,
        columns: usize,
    ) -> Result<Vec<Self>, String> {
        generate_complex(
            spec,
            first_row,
            rows,
            columns,
        )
        .map(|values| {
            values
                .into_iter()
                .map(|value| Complex32::new(value.re as f32, value.im as f32))
                .collect()
        })
        .map_err(|error| error.to_string())
    }
}

fn canonical_test_array<Item: CanonicalTestScalar>(
    spec: &GeneratorSpec,
    rows: usize,
    columns: usize,
) -> Result<DynArray<Item, 2>, String> {
    let mut result = DynArray::<Item, 2>::from_shape([rows, columns]);
    if rows == 0 {
        Item::generate_tests(spec, 0, 0, columns)?;
    }
    const TILE: usize = 32;
    for row_start in (0..rows).step_by(TILE) {
        let count = TILE.min(rows - row_start);
        let values = Item::generate_tests(spec, row_start, count, columns)?;
        for column_start in (0..columns).step_by(TILE) {
            for row in row_start..(row_start + TILE).min(rows) {
                for column in column_start..(column_start + TILE).min(columns) {
                    result[[row, column]] = values[(row - row_start) * columns + column];
                }
            }
        }
    }
    Ok(result)
}

macro_rules! binding {
    ($session:ident, $factors:ident, $backend:ident, $item:ty, $real:ty, $hdf5:meta) => {
        enum $backend {
            Sampled(SampledMultilevelFactorization<$item>),
            Dense(DenseFactorizedOperator<$item>),
        }

        impl $backend {
            fn apply(
                &self,
                values: &DynArray<$item, 2>,
                mode: FactorMode,
                inverse: bool,
            ) -> Result<DynArray<$item, 2>, String> {
                match self {
                    Self::Sampled(factors) => factors
                        .apply(values, mode, inverse)
                        .map_err(|error| error.to_string()),
                    Self::Dense(factors) => factors
                        .apply(values, mode, inverse)
                        .map_err(|error| error.to_string()),
                }
            }

            fn save_snapshot(&self, path: &str) -> Result<(), String> {
                match self {
                    Self::Sampled(factors) => factors
                        .save_snapshot(path)
                        .map_err(|error| error.to_string()),
                    Self::Dense(_) => Err("factor snapshots are supported only for sampled RSRS".into()),
                }
            }
        }

        #[pyclass]
        struct $session {
            plan: FactorizationPlan,
            options: RsrsConfiguration,
        }

        #[pyclass]
        struct $factors {
            factors: $backend,
            report_json: String,
        }

        impl $session {
            fn id_method(&self) -> IdMethod<$real> {
                match self.options.id_algorithm {
                    IdAlgorithm::Rrqr => IdMethod::Rrqr,
                    IdAlgorithm::Srrqr => IdMethod::Srrqr {
                        coefficient_bound: self.options.srrqr_coefficient_bound as $real,
                    },
                }
            }

            fn factorization_options(&self) -> SampledFactorizationOptions<$item> {
                let regularization =
                    |configuration: &rsrs_core::configuration::RegularizationConfiguration| {
                        Regularization {
                            mode: configuration.mode,
                            relative: configuration.relative as $real,
                            absolute_floor: configuration.absolute_floor as $real,
                        }
                    };
                let nullification = match self.options.null_space.algorithm {
                    NullSpaceAlgorithm::Projection => NullificationMethod::Projection {
                        solver: least_squares(self.options.null_space.projection_solver),
                        regularization: regularization(&self.options.null_space.regularization),
                    },
                    NullSpaceAlgorithm::Qr => NullificationMethod::Qr {
                        tolerance: self.options.null_space.tolerance as $real,
                    },
                    NullSpaceAlgorithm::Svd => NullificationMethod::Svd {
                        tolerance: self.options.null_space.tolerance as $real,
                    },
                };
                SampledFactorizationOptions {
                    ram_workspace_policy: self.options.sampling.ram_workspace_policy,
                    sample_use: self.options.sampling.sample_use,
                    sample_oversampling: self.options.sampling.oversampling,
                    fail_if_insufficient: self.options.sampling.fail_if_insufficient,
                    nullification,
                    near_extraction: ExtractionOptions {
                        solver: least_squares(self.options.near_extraction.solver),
                        regularization: regularization(
                            &self.options.near_extraction.regularization,
                        ),
                    },
                    diagonal_extraction: ExtractionOptions {
                        solver: least_squares(self.options.diagonal_extraction.solver),
                        regularization: regularization(
                            &self.options.diagonal_extraction.regularization,
                        ),
                    },
                    near_pivot: PivotOptions {
                        method: self.options.near_pivot.method,
                        shift: self.options.near_pivot.shift as $real,
                    },
                    diagonal_pivot: PivotOptions {
                        method: self.options.diagonal_pivot.method,
                        shift: self.options.diagonal_pivot.shift as $real,
                    },
                    snapshot_tile_columns: self.options.sampling.snapshot_tile_columns,
                    maximum_batch_workspace_bytes: self
                        .options
                        .sampling
                        .effective_maximum_batch_workspace_bytes(),
                    tile_scheduling_policy: self.options.sampling.tile_scheduling_policy,
                    reuse_worker_workspaces: self.options.sampling.reuse_worker_workspaces,
                    rayon_threads_by_level: self.options.threads.rayon_threads_by_level.clone(),
                }
            }

            fn factorize_block(
                &self,
                block: SampleBlock<$item>,
                z_mode: ZMode,
            ) -> PyResult<$factors> {
                let rows = block.rows();
                let provider = OwnedSampleProvider::new(block, z_mode)
                    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                let mut plan = self.plan.clone();
                if !self.options.sampling.fail_if_insufficient {
                    plan.required_sample_rows = 0;
                }
                let (factors, report) =
                    SampledMultilevelFactorization::factorize_planned_with_report_and_options(
                        &provider,
                        rows,
                        &plan,
                        self.id_method(),
                        self.factorization_options(),
                        self.options.threads.rayon_threads,
                        self.options.symmetry,
                    )
                    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                let report_json = serde_json::to_string_pretty(&report)
                    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                Ok($factors {
                    factors: $backend::Sampled(factors),
                    report_json,
                })
            }

            fn load_factor_snapshot_native(&self, path: &str) -> PyResult<$factors> {
                $factors::read_snapshot(path, self.options.threads.rayon_threads, self.plan.dimension)
            }

            #[cfg(all(feature = "hdf5-store", $hdf5))]
            fn factorize_workspace<Workspace>(
                &self,
                workspace: &mut Workspace,
                rows: usize,
                resume: Option<(&Path, usize)>,
            ) -> PyResult<$factors>
            where
                Workspace: MutableSampleWorkspace<$item>,
            {
                // The normal mode enforces the planner's strict minimum.  A
                // temporary historical-budget comparison may deliberately
                // provide a smaller prefix; in that mode let the factorizer
                // run and expose the numerical consequences instead of
                // rejecting the prefix during preflight.
                let mut plan = self.plan.clone();
                if !self.options.sampling.fail_if_insufficient {
                    plan.required_sample_rows = 0;
                }
                let (factors, report) = SampledMultilevelFactorization::
                    factorize_workspace_from_checkpoint(
                        workspace,
                        rows,
                        &plan,
                        self.id_method(),
                        self.factorization_options(),
                        self.options.threads.rayon_threads,
                        self.options.symmetry,
                        resume,
                    )
                    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                let report_json = serde_json::to_string_pretty(&report)
                    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                Ok($factors {
                    factors: $backend::Sampled(factors),
                    report_json,
                })
            }

            #[cfg(all(feature = "hdf5-store", $hdf5))]
            fn selected_sample_rows(&self, available: usize) -> PyResult<usize> {
                let selected = self.options.sampling.rows.unwrap_or_else(|| {
                    match self.options.sampling.sample_use {
                        rsrs_core::configuration::SampleUse::FullCache => available,
                        rsrs_core::configuration::SampleUse::LevelBudget => {
                            if matches!(self.plan.rank_selection, RankSelection::Fixed { .. }) {
                                self.plan.required_sample_rows
                            } else {
                                available
                            }
                        }
                    }
                });
                let selected = if selected == 0 { available } else { selected };
                if self.options.sampling.fail_if_insufficient
                    && selected < self.plan.required_sample_rows
                {
                    return Err(PyRuntimeError::new_err(format!(
                        "configured sample prefix {selected} is smaller than the required {} rows",
                        self.plan.required_sample_rows
                    )));
                }
                if selected > available {
                    return Err(PyRuntimeError::new_err(format!(
                        "RSRS requires {selected} sample rows but the cache has {available} committed rows"
                    )));
                }
                Ok(selected)
            }
        }

        #[pymethods]
        impl $session {
            #[new]
            fn new(points: PyReadonlyArray2<'_, f64>, options_json: &str) -> PyResult<Self> {
                let options: RsrsConfiguration = serde_json::from_str(options_json)
                    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                let plan = plan(points, &options)?;
                Ok(Self { plan, options })
            }

            #[getter]
            fn dimension(&self) -> usize {
                self.plan.dimension
            }

            #[getter]
            fn required_sample_rows(&self) -> usize {
                self.plan.required_sample_rows
            }

            #[getter]
            fn initial_sample_rows(&self) -> usize {
                self.initial_sampling_request().3
            }

            fn initial_sampling_request(&self) -> (Vec<usize>, Option<usize>, usize, usize) {
                let levels = self.plan.levels.iter().map(|level| level.level).collect();
                let dimension = self.plan.dimension;
                if matches!(self.plan.rank_selection, rsrs_core::configuration::RankSelection::Fixed { .. }) {
                    return (levels, None, dimension, self.plan.required_sample_rows);
                }
                let active = vec![true; dimension];
                for level in &self.plan.levels {
                    let rows = level.tolerance_budget(
                        &active, &Default::default(), self.plan.parent_rank_policy,
                        self.options.sampling.oversampling,
                    );
                    if rows > 0 {
                        return (levels, Some(level.level), dimension, rows);
                    }
                }
                (levels, None, dimension, dimension)
            }

            /// Conservative initial sample prefixes for tolerance-selected
            /// level budgeting. Later levels may request more rows after
            /// their numerical ranks are known.
            #[pyo3(signature = (minimum_rank=1))]
            fn level_sample_rows(&self, minimum_rank: usize) -> Vec<usize> {
                let budgets = self.plan.level_sample_row_lower_bounds(
                    self.options.sampling.oversampling,
                    minimum_rank,
                );
                if budgets.is_empty() {
                    vec![self.plan.required_sample_rows.max(1)]
                } else {
                    budgets
                }
            }

            #[pyo3(signature = (path))]
            fn load_factor_snapshot(&self, py: Python<'_>, path: &str) -> PyResult<$factors> {
                let path = path.to_owned();
                py.allow_threads(move || self.load_factor_snapshot_native(&path))
            }

            #[pyo3(signature = (y_test, y_sketch, z_test=None, z_sketch=None, *, z_adjoint=false))]
            fn factorize(
                &self,
                py: Python<'_>,
                y_test: PyReadonlyArray2<'_, $item>,
                y_sketch: PyReadonlyArray2<'_, $item>,
                z_test: Option<PyReadonlyArray2<'_, $item>>,
                z_sketch: Option<PyReadonlyArray2<'_, $item>>,
                z_adjoint: bool,
            ) -> PyResult<$factors> {
                let block = SampleBlock {
                    y_test: array(y_test),
                    y_sketch: array(y_sketch),
                    z_test: z_test.map(array),
                    z_sketch: z_sketch.map(array),
                };
                let mode = if z_adjoint { ZMode::Adjoint } else { ZMode::Transpose };
                py.allow_threads(move || self.factorize_block(block, mode))
            }

            /// Factorize from stored sketches and deterministic generator
            /// recipes. Dense test matrices are regenerated in Rust and never
            /// need to be written to the cache.
            #[pyo3(signature = (y_sketch, y_seed, z_sketch=None, z_seed=None, z_adjoint=false, *, distribution=None, sparse_inverse_density=8, generator_version=GENERATOR_VERSION))]
            fn factorize_sketches(
                &self,
                py: Python<'_>,
                y_sketch: PyReadonlyArray2<'_, $item>,
                y_seed: u64,
                z_sketch: Option<PyReadonlyArray2<'_, $item>>,
                z_seed: Option<u64>,
                z_adjoint: bool,
                distribution: Option<&str>,
                sparse_inverse_density: u32,
                generator_version: u32,
            ) -> PyResult<$factors> {
                if z_sketch.is_some() != z_seed.is_some() {
                    return Err(PyRuntimeError::new_err(
                        "z_sketch and z_seed must either both be present or both be absent",
                    ));
                }
                let y_sketch = array(y_sketch);
                let rows = y_sketch.shape()[0];
                let columns = y_sketch.shape()[1];
                let distribution = match distribution {
                    Some(name) => test_distribution(name)?,
                    None => <$item as CanonicalTestScalar>::DEFAULT_DISTRIBUTION,
                };
                let recipe = |seed, family| GeneratorSpec {
                    version: generator_version, seed, family, distribution, sparse_inverse_density,
                };
                let y_test = canonical_test_array::<$item>(&recipe(y_seed, TestFamily::Y), rows, columns)
                    .map_err(PyRuntimeError::new_err)?;
                let (z_test, z_sketch) = match (z_seed, z_sketch) {
                    (Some(seed), Some(sketch)) => {
                        let sketch = array(sketch);
                        if sketch.shape() != [rows, columns] {
                            return Err(PyRuntimeError::new_err(
                                "Z sketch shape must match the Y sketch shape",
                            ));
                        }
                        let test =
                            canonical_test_array::<$item>(&recipe(seed, TestFamily::Z), rows, columns)
                                .map_err(PyRuntimeError::new_err)?;
                        (Some(test), Some(sketch))
                    }
                    (None, None) => (None, None),
                    _ => unreachable!(),
                };
                let block = SampleBlock {
                    y_test,
                    y_sketch,
                    z_test,
                    z_sketch,
                };
                let z_mode = if z_adjoint {
                    ZMode::Adjoint
                } else {
                    ZMode::Transpose
                };
                py.allow_threads(move || self.factorize_block(block, z_mode))
            }

            /// Dense strong recursive skeletonization using the same octree
            /// plan and factor object as sampled RSRS.
            fn factorize_dense(
                &self,
                py: Python<'_>,
                matrix: PyReadonlyArray2<'_, $item>,
            ) -> PyResult<$factors> {
                let matrix = array(matrix);
                if matrix.shape() != [self.plan.dimension, self.plan.dimension] {
                    return Err(PyRuntimeError::new_err(format!(
                        "dense matrix shape {:?} does not match [{}, {}]",
                        matrix.shape(),
                        self.plan.dimension,
                        self.plan.dimension
                    )));
                }
                py.allow_threads(move || {
                    let started = std::time::Instant::now();
                    let levels = dense_levels_from_plan(&self.plan)
                        .map_err(PyRuntimeError::new_err)?;
                    let (dense, transformed) = DenseMultilevelFactorization::factorize(
                        &matrix,
                        &levels,
                        self.id_method(),
                    )
                    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                    let cycles = dense.cycles().len();
                    let active_dofs = dense.active_indices().len();
                    let factors = DenseFactorizedOperator::new(dense, &transformed)
                        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                    let report_json = serde_json::to_string_pretty(&serde_json::json!({
                        "backend": "dense_srs",
                        "dimension": self.plan.dimension,
                        "cycles": cycles,
                        "final_active_dofs": active_dofs,
                        "factorization_seconds": started.elapsed().as_secs_f64(),
                    }))
                    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                    Ok($factors {
                        factors: $backend::Dense(factors),
                        report_json,
                    })
                })
            }
            #[cfg(all(feature = "hdf5-store", $hdf5))]
            #[pyo3(signature = (path, quick_validate=true, working_directory=None, memory_budget_bytes=None, block_columns=None, resume_current_path=None, resume_factor_snapshot=None, resume_next_level=None, rows=None, checkpoint_retention=None))]
            fn factorize_hdf5(
                &self, py: Python<'_>, path: &str, quick_validate: bool,
                working_directory: Option<&str>, memory_budget_bytes: Option<usize>,
                block_columns: Option<usize>,
                resume_current_path: Option<&str>,
                resume_factor_snapshot: Option<&str>,
                resume_next_level: Option<usize>,
                rows: Option<usize>,
                checkpoint_retention: Option<usize>,
            ) -> PyResult<$factors> {
                if !matches!((resume_current_path, resume_factor_snapshot, resume_next_level),
                        (None, None, None) | (Some(_), Some(_), Some(_))) {
                    return Err(PyValueError::new_err("workspace, factor snapshot and next level must be provided together"));
                }
                let cache = Hdf5SketchCache::open(path)
                    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                if cache.metadata().operator_dimension != self.plan.dimension {
                    return Err(PyRuntimeError::new_err(format!(
                        "cache dimension {} differs from session dimension {}",
                        cache.metadata().operator_dimension, self.plan.dimension
                    )));
                }
                if quick_validate {
                    cache.validate_quick().map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                }
                let requested_rows = rows.or(self.options.sampling.rows);
                let rows = if let Some(selected) = requested_rows {
                    if selected == 0 {
                        return Err(PyValueError::new_err("sample rows must be positive"));
                    }
                    if selected > cache.committed_rows() {
                        return Err(PyRuntimeError::new_err(format!(
                            "RSRS requires {selected} sample rows but the cache has {} committed rows",
                            cache.committed_rows()
                        )));
                    }
                    if self.options.sampling.fail_if_insufficient
                        && selected < self.plan.required_sample_rows
                    {
                        return Err(PyRuntimeError::new_err(format!(
                            "RSRS requires {} sample rows but the cache has {selected} selected rows",
                            self.plan.required_sample_rows
                        )));
                    }
                    selected
                } else {
                    self.selected_sample_rows(cache.committed_rows())?
                };
                drop(cache);
                let memory_budget_bytes = memory_budget_bytes.unwrap_or(self.options.sampling.workspace_memory_bytes);
                let block_columns = block_columns.unwrap_or(self.options.sampling.workspace_block_columns);
                if memory_budget_bytes == 0 || block_columns == 0 {
                    return Err(PyValueError::new_err("memory_budget_bytes and block_columns must be positive"));
                }
                if checkpoint_retention == Some(0) {
                    return Err(PyValueError::new_err("checkpoint_retention must be positive or null"));
                }
                let raw_path = std::path::PathBuf::from(path);
                let cleanup_workspace = working_directory.is_none();
                let workspace_path = working_directory.map(std::path::PathBuf::from).unwrap_or_else(|| {
                    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos();
                    std::env::temp_dir().join(format!("rsrs-working-{}-{nonce}", std::process::id()))
                });
                py.allow_threads(move || {
                    let mut workspace = if let (Some(current), Some(_), Some(_)) =
                        (resume_current_path, resume_factor_snapshot, resume_next_level)
                    {
                        <$item as Hdf5WorkspaceScalar>::open_checkpoint_workspace(
                            &raw_path,
                            &workspace_path,
                            std::path::Path::new(current),
                            rows,
                            block_columns,
                            memory_budget_bytes,
                        )
                    } else {
                        <$item as Hdf5WorkspaceScalar>::create_workspace(
                            &raw_path, &workspace_path, rows, block_columns, memory_budget_bytes,
                        )
                    }
                    .map_err(PyRuntimeError::new_err)?;
                    <$item as Hdf5WorkspaceScalar>::configure_adaptive(&mut workspace, self.options.sampling.adaptive_workspace.clone());
                    <$item as Hdf5WorkspaceScalar>::configure_checkpoint_retention(&mut workspace, checkpoint_retention);
                    let resume = resume_factor_snapshot.zip(resume_next_level)
                        .map(|(snapshot, next)| (Path::new(snapshot), next));
                    let result = self.factorize_workspace(&mut workspace, rows, resume);
                    drop(workspace);
                    if result.is_ok() && cleanup_workspace {
                        std::fs::remove_dir_all(&workspace_path).map_err(|error| PyRuntimeError::new_err(format!(
                            "factorization succeeded but temporary sample workspace {} could not be removed: {error}", workspace_path.display()
                        )))?;
                    }
                    result
                })
            }
        }

        impl $factors {
            fn read_snapshot(path: &str, threads: usize, dimension: usize) -> PyResult<Self> {
                let factors = SampledMultilevelFactorization::load_snapshot(path, threads)
                    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                if factors.dimension() != dimension {
                    return Err(PyValueError::new_err("factor snapshot dimension mismatch"));
                }
                let report_json = serde_json::json!({
                    "backend": "sampled_rsrs_snapshot",
                    "dimension": dimension,
                    "snapshot_path": path,
                }).to_string();
                Ok(Self { factors: $backend::Sampled(factors), report_json })
            }
        }

        #[pymethods]
        impl $factors {
            /// Load completed factors without reconstructing the octree or opening sketches.
            #[staticmethod]
            fn load_snapshot(py: Python<'_>, path: String, threads: usize, dimension: usize) -> PyResult<Self> {
                py.allow_threads(move || Self::read_snapshot(&path, threads, dimension))
            }

            #[getter]
            fn report_json(&self) -> &str {
                &self.report_json
            }

            #[pyo3(signature = (path))]
            fn save_snapshot(&self, path: &str) -> PyResult<()> {
                self.factors
                    .save_snapshot(path)
                    .map_err(PyRuntimeError::new_err)
            }

            #[pyo3(signature = (values, transpose=false, adjoint=false, inverse=false))]
            fn matmat<'py>(
                &self,
                py: Python<'py>,
                values: PyReadonlyArray2<'_, $item>,
                transpose: bool,
                adjoint: bool,
                inverse: bool,
            ) -> PyResult<Bound<'py, PyArray2<$item>>> {
                if transpose && adjoint {
                    return Err(PyRuntimeError::new_err(
                        "transpose and adjoint are mutually exclusive",
                    ));
                }
                let mode = if adjoint {
                    FactorMode::Adjoint
                } else if transpose {
                    FactorMode::Transpose
                } else {
                    FactorMode::NoTrans
                };
                let values = array(values);
                let result = py
                    .allow_threads(|| self.factors.apply(&values, mode, inverse))
                    .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                Ok(numpy_array(py, &result))
            }
        }
    };
}

binding!(
    RsrsSessionF32,
    RsrsFactorsF32,
    RsrsBackendF32,
    f32,
    f32,
    any()
);
binding!(
    RsrsSessionF64,
    RsrsFactorsF64,
    RsrsBackendF64,
    f64,
    f64,
    any(feature = "hdf5-store")
);
binding!(
    RsrsSessionC32,
    RsrsFactorsC32,
    RsrsBackendC32,
    Complex32,
    f32,
    any()
);
binding!(
    RsrsSessionC64,
    RsrsFactorsC64,
    RsrsBackendC64,
    Complex64,
    f64,
    any(feature = "hdf5-store")
);

#[pyfunction]
fn factor_snapshot_formats() -> Vec<&'static str> {
    vec!["json", "segments"]
}

#[pyfunction]
fn application_commit_policies() -> Vec<&'static str> {
    vec!["serial", "auto", "planned"]
}

#[pymodule]
fn _bempp_rsrs(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(factor_snapshot_formats, module)?)?;
    module.add_function(wrap_pyfunction!(application_commit_policies, module)?)?;
    module.add_function(wrap_pyfunction!(generate_test_rows, module)?)?;
    module.add_function(wrap_pyfunction!(generate_test_entries, module)?)?;
    #[cfg(feature = "tetraleaf")]
    module.add_function(wrap_pyfunction!(tetraleaf_fixed_rank_sample_rows, module)?)?;
    module.add_class::<RsrsSessionF64>()?;
    module.add_class::<RsrsSessionF32>()?;
    module.add_class::<RsrsSessionC32>()?;
    module.add_class::<RsrsSessionC64>()?;
    module.add_class::<RsrsFactorsF32>()?;
    module.add_class::<RsrsFactorsF64>()?;
    module.add_class::<RsrsFactorsC32>()?;
    module.add_class::<RsrsFactorsC64>()?;
    Ok(())
}
