//! Matched historical/RSRS comparison using the exact bempp-octree
//! hierarchy, deterministic Y samples, and historical numerical choices.

extern crate blas_src;
extern crate lapack_src;
#[cfg(target_os = "linux")]
extern crate openblas_src;

use bempp_octree::{Octree, Point};
use mpi::topology::SimpleCommunicator;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;
use rlst::{dense::array::DynArray, dot_blas, EvaluateArray};
use rsrs_core::{
    configuration::MatrixSymmetry,
    elementary_factor::FactorMode,
    interpolative_decomposition::IdMethod,
    regularized_least_squares::{
        Regularization, RegularizationMode, RegularizedLeastSquaresMethod,
    },
    sampled_id::{OwnedSampleProvider, SampleBlock, ZMode},
    sampled_multilevel::SampledMultilevelFactorization,
    sampled_options::{
        ExtractionOptions, NullificationMethod, PivotOptions, SampledFactorizationOptions,
    },
    scheduling::{BatchingStrategy, FixedRankSamplingMode},
};
use rsrs_octree::fixed_rank_plan_from_octree_with_options;
use std::time::Instant;

const CELLS: usize = 70;
const SIDE: usize = CELLS + 1;
const DIM: usize = SIDE * SIDE;
const RANK: usize = 16;

fn index_fingerprint(values: &[usize]) -> u64 {
    values.iter().fold(0xcbf2_9ce4_8422_2325, |hash, value| {
        (hash ^ (*value as u64)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

fn matrix_fingerprint(values: &DynArray<f64, 2>) -> (f64, f64) {
    let [rows, columns] = values.shape();
    let mut sum = 0.0;
    let mut weighted = 0.0;
    for row in 0..rows {
        for column in 0..columns {
            let value = values[[row, column]];
            sum += value;
            weighted += value * (1 + row * columns + column) as f64;
        }
    }
    (sum, weighted)
}

fn points_and_matrix() -> (Vec<Point>, DynArray<f64, 2>) {
    let h = 1.0 / CELLS as f64;
    let points = (0..SIDE)
        .flat_map(|iy| (0..SIDE).map(move |ix| Point::new([ix as f64 * h, iy as f64 * h, 0.0], 0)))
        .collect::<Vec<_>>();
    let q = 256usize;
    let mut self_integral = 0.0;
    for jy in 0..q {
        for ix in 0..q {
            let x = ((ix as f64 + 0.5) / q as f64) * h * 0.5;
            let y = ((jy as f64 + 0.5) / q as f64) * h * 0.5;
            self_integral += -(x.hypot(y)).ln() / (2.0 * std::f64::consts::PI);
        }
    }
    let diagonal = 4.0 * self_integral * (h * 0.5 / q as f64).powi(2);
    let mut matrix = DynArray::<f64, 2>::from_shape([DIM, DIM]);
    for row in 0..DIM {
        let (ry, rx) = (row / SIDE, row % SIDE);
        for column in 0..DIM {
            matrix[[row, column]] = if row == column {
                diagonal
            } else {
                let (cy, cx) = (column / SIDE, column % SIDE);
                let dx = (rx as f64 - cx as f64) * h;
                let dy = (ry as f64 - cy as f64) * h;
                -(dx.hypot(dy)).ln() / (2.0 * std::f64::consts::PI * DIM as f64)
            };
        }
    }
    (points, matrix)
}

fn factorization_plan(
    points: &[Point],
    communicator: &SimpleCommunicator,
) -> rsrs_core::scheduling::FactorizationPlan {
    let backend = std::env::var("RSRS_OCTREE_BACKEND").unwrap_or_else(|_| "bempp".to_string());
    let batching = match std::env::var("RSRS_BATCHING_STRATEGY")
        .unwrap_or_else(|_| "historical".to_string())
        .as_str()
    {
        "historical" => BatchingStrategy::HistoricalActiveNearFields,
        "target-near" => BatchingStrategy::TargetNearFields,
        "conservative" => BatchingStrategy::ConservativeDisjointNearFields,
        "serial" => BatchingStrategy::Serial,
        other => panic!(
            "unknown RSRS_BATCHING_STRATEGY {other:?}; use historical, target-near, conservative, or serial"
        ),
    };
    match backend.as_str() {
        "bempp" => {
            let tree = Octree::new(points, 6, 50, communicator);
            fixed_rank_plan_from_octree_with_options(
                &tree,
                1,
                RANK,
                8,
                FixedRankSamplingMode::PerLevel,
                batching,
            )
        }
        "tetraleaf" => {
            #[cfg(feature = "tetraleaf")]
            {
                use rsrs_octree::tetraleaf::fixed_rank_plan_from_tetraleaf_with_options;
                use tetraleaf_octree::{morton, octree::OctreeOptions, PhysicalBox};

                // Match bempp-octree's cubic, one-finest-cell-padded domain for
                // this [0,1] x [0,1] planar BIEGrid geometry.
                let diameter = 1.0 + 1.0 / (1_u64 << 16) as f64;
                let half = 0.5 * diameter;
                let domain =
                    PhysicalBox::new([0.5 - half, 0.5 - half, -half, 0.5 + half, 0.5 + half, half]);
                let fine_keys = points
                    .iter()
                    .map(|point| morton::from_physical_point(point.coords(), &domain, 16))
                    .collect::<Vec<_>>();
                let tree = tetraleaf_octree::Octree::new(
                    &fine_keys,
                    OctreeOptions::new()
                        .with_max_level(6)
                        .with_max_fine_keys(50),
                    communicator,
                );
                fixed_rank_plan_from_tetraleaf_with_options(
                    &tree,
                    &fine_keys,
                    1,
                    RANK,
                    8,
                    FixedRankSamplingMode::PerLevel,
                    batching,
                )
                .unwrap()
            }
            #[cfg(not(feature = "tetraleaf"))]
            panic!("RSRS_OCTREE_BACKEND=tetraleaf requires --features tetraleaf");
        }
        other => panic!("unknown RSRS_OCTREE_BACKEND {other:?}; use bempp or tetraleaf"),
    }
}

fn samples(matrix: &DynArray<f64, 2>, rows: usize) -> OwnedSampleProvider<f64> {
    let mut y_test = DynArray::<f64, 2>::from_shape([rows, DIM]);
    let mut rng = ChaCha8Rng::seed_from_u64(0x5253_5253_5041_0001);
    for row in 0..rows {
        for column in 0..DIM {
            y_test[[row, column]] = rng.sample(StandardNormal);
        }
    }
    let transpose = matrix.r().transpose().eval();
    let y_sketch = dot_blas!(y_test.r(), transpose.r());
    OwnedSampleProvider::new(
        SampleBlock {
            y_test,
            y_sketch,
            z_test: None,
            z_sketch: None,
        },
        ZMode::Transpose,
    )
    .unwrap()
}

fn relative_l2(actual: &DynArray<f64, 2>, expected: &DynArray<f64, 2>) -> f64 {
    let mut numerator = 0.0;
    let mut denominator = 0.0;
    for row in 0..actual.shape()[0] {
        for column in 0..actual.shape()[1] {
            numerator += (actual[[row, column]] - expected[[row, column]]).powi(2);
            denominator += expected[[row, column]].powi(2);
        }
    }
    (numerator / denominator).sqrt()
}

fn main() {
    std::env::set_var("OPENBLAS_NUM_THREADS", "1");
    let universe = mpi::initialize().unwrap();
    let communicator: SimpleCommunicator = universe.world();
    let build_started = Instant::now();
    let (points, matrix) = points_and_matrix();
    println!(
        "dense_matrix_build_seconds={:.6}",
        build_started.elapsed().as_secs_f64()
    );

    let plan = factorization_plan(&points, &communicator);
    println!(
        "levels={:?} cycles={:?} batches={:?} required_sample_rows={}",
        plan.levels
            .iter()
            .map(|level| level.level)
            .collect::<Vec<_>>(),
        plan.levels
            .iter()
            .map(|level| level
                .batches
                .iter()
                .map(|batch| batch.cycles.len())
                .sum::<usize>())
            .collect::<Vec<_>>(),
        plan.levels
            .iter()
            .map(|level| level.batches.len())
            .collect::<Vec<_>>(),
        plan.required_sample_rows,
    );
    println!(
        "batch_widths={:?}",
        plan.levels
            .iter()
            .map(|level| level
                .batches
                .iter()
                .map(|batch| batch.cycles.len())
                .collect::<Vec<_>>())
            .collect::<Vec<_>>()
    );
    assert_eq!(plan.required_sample_rows, 602);

    let sampling_started = Instant::now();
    let provider = samples(&matrix, plan.required_sample_rows);
    println!(
        "sampling_seconds={:.6}",
        sampling_started.elapsed().as_secs_f64()
    );
    let historical_regularization = Regularization {
        mode: RegularizationMode::Historical,
        relative: 1.0e-10,
        absolute_floor: 0.0,
    };
    let solver_name = std::env::var("RSRS_LSTSQ_SOLVER").unwrap_or_else(|_| "lu".to_string());
    let solver = match solver_name.as_str() {
        "lu" => RegularizedLeastSquaresMethod::Lu,
        "cholesky" => RegularizedLeastSquaresMethod::Cholesky,
        "svd" => RegularizedLeastSquaresMethod::Svd,
        other => panic!("unknown RSRS_LSTSQ_SOLVER {other:?}; use lu, cholesky, or svd"),
    };
    println!("least_squares_solver={solver_name}");
    let extraction = ExtractionOptions {
        solver,
        regularization: historical_regularization,
    };
    let nullification_name = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "projection".to_string());
    let nullification = match nullification_name.as_str() {
        "projection" => NullificationMethod::Projection {
            solver,
            regularization: historical_regularization,
        },
        "qr" => NullificationMethod::Qr { tolerance: 1.0e-10 },
        "svd" => NullificationMethod::Svd { tolerance: 1.0e-10 },
        other => panic!("unknown nullification method {other:?}; use projection, qr, or svd"),
    };
    println!("nullification={nullification_name}");
    let options = SampledFactorizationOptions {
        ram_workspace_policy: Default::default(),
        sample_use: rsrs_core::configuration::SampleUse::FullCache,
        sample_oversampling: 8.into(),
        fail_if_insufficient: true,
        nullification,
        near_extraction: extraction,
        diagonal_extraction: extraction,
        near_pivot: PivotOptions {
            method: rsrs_core::configuration::PivotMethod::Lu,
            shift: 1.0e-10,
        },
        diagonal_pivot: PivotOptions {
            method: rsrs_core::configuration::PivotMethod::Lu,
            shift: 0.0,
        },
        snapshot_tile_columns: None,
        maximum_batch_workspace_bytes: None,
        tile_scheduling_policy: rsrs_core::configuration::TileSchedulingPolicy::ParallelismFirst,
        reuse_worker_workspaces: true,
        rayon_threads_by_level: None,
    };
    let rayon_threads = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(1);
    let factor_started = Instant::now();
    let (factors, report) =
        SampledMultilevelFactorization::factorize_planned_with_report_and_options(
            &provider,
            plan.required_sample_rows,
            &plan,
            IdMethod::Rrqr,
            options,
            rayon_threads,
            MatrixSymmetry::Symmetric,
        )
        .unwrap();
    println!(
        "factorization_seconds={:.6}",
        factor_started.elapsed().as_secs_f64()
    );
    println!(
        "used_samples={} cycles={} active_dofs={}",
        report.used_sample_rows,
        factors.cycles().len(),
        factors.active_indices().len()
    );
    println!(
        "sample_buffer_bytes={} retained_factor_bytes={} retained_id_bytes={} retained_elimination_bytes={} retained_diagonal_bytes={}",
        report.sample_buffer_bytes,
        report.factor_memory.total_bytes,
        report.factor_memory.id_bytes,
        report.factor_memory.elimination_bytes,
        report.factor_memory.diagonal_bytes,
    );
    let batch_sum = |value: fn(&rsrs_core::reporting::BatchReport) -> f64| {
        report.batches.iter().map(value).sum::<f64>()
    };
    println!(
        "stage_seconds loading={:.6} id={:.6} id_update={:.6} near_extraction={:.6} lu_update={:.6} batch_elapsed_sum={:.6}",
        report.loading_seconds,
        batch_sum(|batch| batch.id_seconds),
        batch_sum(|batch| batch.id_update_seconds),
        batch_sum(|batch| batch.near_extraction_seconds),
        batch_sum(|batch| batch.lu_update_seconds),
        batch_sum(|batch| batch.elapsed_seconds),
    );
    println!(
        "factorization_memory_bytes before_loading={} after_loading={} after_factorization={} peak={}",
        report.resident_memory_before_loading_bytes,
        report.resident_memory_after_loading_bytes,
        report.resident_memory_after_factorization_bytes,
        report.peak_resident_memory_bytes,
    );
    for batch in &report.batches {
        let max_near_size = report
            .cycles
            .iter()
            .filter(|cycle| cycle.level == batch.level && cycle.batch == batch.batch)
            .map(|cycle| cycle.near_size)
            .max()
            .unwrap_or(0);
        let max_target_size = report
            .cycles
            .iter()
            .filter(|cycle| cycle.level == batch.level && cycle.batch == batch.batch)
            .map(|cycle| cycle.target_size)
            .max()
            .unwrap_or(0);
        println!(
            "batch_memory level={} batch={} max_target={} max_near={} after_id={}/{} after_id_update={}/{} after_near={}/{} after_lu={}/{} committed={}/{} retained_factor_bytes={}",
            batch.level,
            batch.batch,
            max_target_size,
            max_near_size,
            batch.resident_memory_after_id_bytes,
            batch.peak_resident_memory_after_id_bytes,
            batch.resident_memory_after_id_update_bytes,
            batch.peak_resident_memory_after_id_update_bytes,
            batch.resident_memory_after_near_extraction_bytes,
            batch.peak_resident_memory_after_near_extraction_bytes,
            batch.resident_memory_after_lu_update_bytes,
            batch.peak_resident_memory_after_lu_update_bytes,
            batch.resident_memory_bytes,
            batch.peak_resident_memory_bytes,
            batch.retained_factor_bytes,
        );
    }
    if std::env::var("RSRS_BENCHMARK_FACTOR_ONLY").as_deref() == Ok("1") {
        return;
    }
    if std::env::var("RSRS_BENCHMARK_TRACE").as_deref() != Ok("0") {
        for (cycle_index, executed) in factors.cycles().iter().enumerate() {
            let interpolation = matrix_fingerprint(executed.cycle.id_update());
            println!(
                "trace_id cycle={} level={} batch={} skeleton_len={} skeleton_hash={:016x} redundant_len={} redundant_hash={:016x} interpolation_sum={:.16e} interpolation_weighted={:.16e}",
                cycle_index,
                executed.level,
                executed.batch,
                executed.cycle.skeleton_indices().len(),
                index_fingerprint(executed.cycle.skeleton_indices()),
                executed.cycle.redundant_indices().len(),
                index_fingerprint(executed.cycle.redundant_indices()),
                interpolation.0,
                interpolation.1,
            );
        }
    }

    let mut rhs = DynArray::<f64, 2>::from_shape([DIM, 1]);
    for row in 0..DIM {
        let t = (row + 1) as f64;
        rhs[[row, 0]] = t.sin() + 0.25 * t.cos();
    }
    let reference = dot_blas!(matrix.r(), rhs.r());
    let approximation = factors.apply(&rhs, FactorMode::NoTrans, false).unwrap();
    let solution = factors.apply(&rhs, FactorMode::NoTrans, true).unwrap();
    let recovered = dot_blas!(matrix.r(), solution.r());
    println!(
        "forward_relative_l2_error={:.12e}",
        relative_l2(&approximation, &reference)
    );
    println!(
        "direct_inverse_true_relative_residual={:.12e}",
        relative_l2(&recovered, &rhs)
    );
}
