// Isolated memory benchmark for the 5,041-DOF BIEGrid case.
//
// `prepare` builds one deterministic sketch-only cache. `memory` and `lru`
// then factorize that exact cache in separate processes, allowing an external
// peak-RSS measurement to exclude dense operator construction.

extern crate blas_src;
extern crate lapack_src;
#[cfg(target_os = "linux")]
extern crate openblas_src;

use hdf5::{types::VarLenUnicode, File};
use ndarray::Array2;
use rlst::{dense::array::DynArray, dot_blas, EvaluateArray};
use rsrs::{
    core::{
        configuration::{MatrixSymmetry, PivotMethod, TileSchedulingPolicy},
        elementary_factor::FactorMode,
        interpolative_decomposition::IdMethod,
        regularized_least_squares::{
            Regularization, RegularizationMode, RegularizedLeastSquaresMethod,
        },
        sampled_id::{InMemorySampleProvider, SampleBlock, ZMode},
        sampled_multilevel::{SampledCyclePlan, SampledMultilevelFactorization},
        sampled_options::{
            ExtractionOptions, NullificationMethod, PivotOptions, SampledFactorizationOptions,
        },
        scheduling::FactorizationPlan,
    },
    hdf5_workspace::Hdf5SampleWorkspace,
    samples::{
        generate_real,
        hdf5_store::{Hdf5SketchCache, SketchBlock},
        GeneratorSpec, SampleCacheMetadata, ScalarKind, TestDistribution, TestFamily,
        TestMatrixRecipe, FORMAT_VERSION,
    },
};
use std::{collections::BTreeMap, path::Path, str::FromStr, time::Instant};

const CELLS: usize = 70;
const SIDE: usize = CELLS + 1;
const DIM: usize = SIDE * SIDE;
const SAMPLE_ROWS: usize = 602;
const RANK: usize = 16;
const SEED: u64 = 0x5253_5253_5041_0001;

fn matrix() -> DynArray<f64, 2> {
    let h = 1.0 / CELLS as f64;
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
    let mut result = DynArray::<f64, 2>::from_shape([DIM, DIM]);
    for row in 0..DIM {
        let (ry, rx) = (row / SIDE, row % SIDE);
        for column in 0..DIM {
            result[[row, column]] = if row == column {
                diagonal
            } else {
                let (cy, cx) = (column / SIDE, column % SIDE);
                let dx = (rx as f64 - cx as f64) * h;
                let dy = (ry as f64 - cy as f64) * h;
                -(dx.hypot(dy)).ln() / (2.0 * std::f64::consts::PI * DIM as f64)
            };
        }
    }
    result
}

fn level(boxes_per_axis: usize) -> Vec<SampledCyclePlan> {
    let mut boxes = vec![Vec::new(); boxes_per_axis * boxes_per_axis];
    for iy in 0..SIDE {
        for ix in 0..SIDE {
            let bx = (ix * boxes_per_axis / SIDE).min(boxes_per_axis - 1);
            let by = (iy * boxes_per_axis / SIDE).min(boxes_per_axis - 1);
            boxes[by * boxes_per_axis + bx].push(iy * SIDE + ix);
        }
    }
    let mut plans = Vec::new();
    for by in 0..boxes_per_axis {
        for bx in 0..boxes_per_axis {
            let target = boxes[by * boxes_per_axis + bx].clone();
            if target.len() <= RANK {
                continue;
            }
            let mut near = Vec::new();
            for ny in by.saturating_sub(1)..=(by + 1).min(boxes_per_axis - 1) {
                for nx in bx.saturating_sub(1)..=(bx + 1).min(boxes_per_axis - 1) {
                    near.extend_from_slice(&boxes[ny * boxes_per_axis + nx]);
                }
            }
            near.sort_unstable();
            near.dedup();
            plans.push(SampledCyclePlan {
                box_id: by * boxes_per_axis + bx,
                parent_id: None,
                target_indices: target,
                near_indices: near,
                rank: RANK,
                sample_rows: None,
            });
        }
    }
    plans
}

fn plan() -> FactorizationPlan {
    FactorizationPlan::from_cycle_levels(DIM, vec![level(16), level(8), level(4)], SAMPLE_ROWS)
}

fn options(
    snapshot_tile_columns: Option<usize>,
    maximum_batch_workspace_bytes: Option<usize>,
    tile_scheduling_policy: TileSchedulingPolicy,
) -> SampledFactorizationOptions<f64> {
    let regularization = Regularization {
        mode: RegularizationMode::Scaled,
        relative: 1.0e-16,
        absolute_floor: 0.0,
    };
    let extraction = ExtractionOptions {
        solver: RegularizedLeastSquaresMethod::Cholesky,
        regularization,
    };
    SampledFactorizationOptions {
        sample_use: rsrs::core::configuration::SampleUse::FullCache,
        sample_oversampling: 8,
                fail_if_insufficient: true,
        nullification: NullificationMethod::Projection {
            solver: RegularizedLeastSquaresMethod::Cholesky,
            regularization,
        },
        near_extraction: extraction,
        diagonal_extraction: extraction,
        near_pivot: PivotOptions {
            method: PivotMethod::Lu,
            shift: 0.0,
        },
        diagonal_pivot: PivotOptions {
            method: PivotMethod::Lu,
            shift: 0.0,
        },
        snapshot_tile_columns,
        maximum_batch_workspace_bytes,
        tile_scheduling_policy,
        reuse_worker_workspaces: true,
        rayon_threads_by_level: std::env::var("RSRS_RAYON_SCHEDULE").ok().map(|value| {
            value
                .split(',')
                .map(|part| part.trim().parse().expect("invalid RSRS_RAYON_SCHEDULE"))
                .collect()
        }),
    }
}

fn array(values: &[f64], rows: usize, columns: usize) -> DynArray<f64, 2> {
    let mut result = DynArray::from_shape([rows, columns]);
    for row in 0..rows {
        for column in 0..columns {
            result[[row, column]] = values[row * columns + column];
        }
    }
    result
}

fn write_cache(
    path: &Path,
    generator: GeneratorSpec,
    y_sketch: &DynArray<f64, 2>,
    rhs: &DynArray<f64, 2>,
    reference: &DynArray<f64, 2>,
) {
    let file = File::create(path).unwrap();
    let sketches = file.create_group("sketches").unwrap();
    let y = sketches.create_group("y").unwrap();
    let sketch = Array2::from_shape_fn((SAMPLE_ROWS, DIM), |(row, column)| y_sketch[[row, column]]);
    y.new_dataset_builder()
        .with_data(&sketch)
        .create("real")
        .unwrap();
    let benchmark = file.create_group("benchmark").unwrap();
    let rhs_values = Array2::from_shape_fn((DIM, 1), |(row, _)| rhs[[row, 0]]);
    let reference_values = Array2::from_shape_fn((DIM, 1), |(row, _)| reference[[row, 0]]);
    benchmark
        .new_dataset_builder()
        .with_data(&rhs_values)
        .create("rhs")
        .unwrap();
    benchmark
        .new_dataset_builder()
        .with_data(&reference_values)
        .create("reference")
        .unwrap();
    let metadata = SampleCacheMetadata {
        format_version: FORMAT_VERSION,
        scalar_kind: ScalarKind::Real64,
        operator_dimension: DIM,
        y_test: TestMatrixRecipe {
            rows: SAMPLE_ROWS,
            columns: DIM,
            generator,
        },
        z_test: None,
        z_mode: None,
        operator_fingerprint: [0x50; 32],
        annotations: BTreeMap::from([
            ("benchmark".into(), "biegrid_memory_5041".into()),
            ("rank".into(), RANK.to_string()),
        ]),
    };
    file.new_attr::<VarLenUnicode>()
        .create("cache_kind")
        .unwrap()
        .write_scalar(&VarLenUnicode::from_str("rsrs_sketch_cache").unwrap())
        .unwrap();
    file.new_attr::<VarLenUnicode>()
        .create("metadata_json")
        .unwrap()
        .write_scalar(&VarLenUnicode::from_str(&serde_json::to_string(&metadata).unwrap()).unwrap())
        .unwrap();
    file.new_attr::<u64>()
        .create("committed_rows")
        .unwrap()
        .write_scalar(&(SAMPLE_ROWS as u64))
        .unwrap();
}

fn prepare(path: &Path) {
    let started = Instant::now();
    let operator = matrix();
    eprintln!(
        "[benchmark] dense operator built seconds={:.3}",
        started.elapsed().as_secs_f64()
    );
    let generator = GeneratorSpec::new(SEED, TestFamily::Y, TestDistribution::Gaussian);
    let y_test_values = generate_real(&generator, 0, SAMPLE_ROWS, DIM).unwrap();
    let y_test = array(&y_test_values, SAMPLE_ROWS, DIM);
    let transpose = operator.r().transpose().eval();
    let y_sketch = dot_blas!(y_test.r(), transpose.r());
    let mut rhs = DynArray::<f64, 2>::from_shape([DIM, 1]);
    for row in 0..DIM {
        let t = (row + 1) as f64;
        rhs[[row, 0]] = t.sin() + 0.25 * t.cos();
    }
    let reference = dot_blas!(operator.r(), rhs.r());
    write_cache(path, generator, &y_sketch, &rhs, &reference);
    println!(
        "prepared_cache={} rows={SAMPLE_ROWS} columns={DIM}",
        path.display()
    );
}

fn benchmark_vectors(path: &Path) -> (DynArray<f64, 2>, DynArray<f64, 2>) {
    let file = File::open(path).unwrap();
    let rhs = file
        .dataset("benchmark/rhs")
        .unwrap()
        .read_2d::<f64>()
        .unwrap()
        .into_raw_vec();
    let reference = file
        .dataset("benchmark/reference")
        .unwrap()
        .read_2d::<f64>()
        .unwrap()
        .into_raw_vec();
    (array(&rhs, DIM, 1), array(&reference, DIM, 1))
}

fn relative_l2(actual: &DynArray<f64, 2>, expected: &DynArray<f64, 2>) -> f64 {
    let mut numerator = 0.0;
    let mut denominator = 0.0;
    for row in 0..actual.shape()[0] {
        numerator += (actual[[row, 0]] - expected[[row, 0]]).powi(2);
        denominator += expected[[row, 0]].powi(2);
    }
    (numerator / denominator).sqrt()
}

fn finish(
    mode: &str,
    factors: SampledMultilevelFactorization<f64>,
    report: rsrs::core::reporting::FactorizationReport,
    seconds: f64,
    path: &Path,
) {
    let (rhs, reference) = benchmark_vectors(path);
    let approximation = factors.apply(&rhs, FactorMode::NoTrans, false).unwrap();
    let solution = factors.apply(&rhs, FactorMode::NoTrans, true).unwrap();
    let solution_norm = (0..DIM)
        .map(|row| solution[[row, 0]] * solution[[row, 0]])
        .sum::<f64>()
        .sqrt();
    let solution_sum = (0..DIM).map(|row| solution[[row, 0]]).sum::<f64>();
    let id_seconds: f64 = report.batches.iter().map(|batch| batch.id_seconds).sum();
    let id_update_seconds: f64 = report
        .batches
        .iter()
        .map(|batch| batch.id_update_seconds)
        .sum();
    let near_extraction_seconds: f64 = report
        .batches
        .iter()
        .map(|batch| batch.near_extraction_seconds)
        .sum();
    let lu_update_seconds: f64 = report
        .batches
        .iter()
        .map(|batch| batch.lu_update_seconds)
        .sum();
    let batch_elapsed_seconds: f64 = report
        .batches
        .iter()
        .map(|batch| batch.elapsed_seconds)
        .sum();
    let batch_stage_seconds = id_seconds
        + id_update_seconds
        + near_extraction_seconds
        + lu_update_seconds;
    let batch_other_seconds = (batch_elapsed_seconds - batch_stage_seconds).max(0.0);
    println!("mode={mode}");
    println!(
        "factorization_seconds={:.6}",
        report.factorization_seconds
    );
    println!("loading_seconds={:.6}", report.loading_seconds);
    println!("checkpoint_seconds={:.6}", report.checkpoint_seconds);
    println!("total_factorization_call_seconds={:.6}", report.total_seconds);
    println!("benchmark_wall_seconds={seconds:.6}");
    println!("id_seconds={id_seconds:.6}");
    println!("id_update_seconds={id_update_seconds:.6}");
    println!("near_extraction_seconds={near_extraction_seconds:.6}");
    println!("lu_update_seconds={lu_update_seconds:.6}");
    println!("final_extraction_seconds={:.6}", report.extraction_seconds);
    println!("batch_elapsed_seconds={batch_elapsed_seconds:.6}");
    println!("batch_other_seconds={batch_other_seconds:.6}");
    for level in &report.levels {
        let sizes = report
            .cycles
            .iter()
            .filter(|cycle| cycle.level == level.level)
            .map(|cycle| cycle.target_size)
            .collect::<Vec<_>>();
        let average_box_size = if sizes.is_empty() {
            0.0
        } else {
            sizes.iter().sum::<usize>() as f64 / sizes.len() as f64
        };
        println!(
            "level={} level_seconds={:.6} boxes={} average_box_size={:.6} samples_used={} resident_bytes={} peak_resident_bytes={}",
            level.level,
            level.elapsed_seconds,
            level.boxes,
            average_box_size,
            level.maximum_sample_rows_used,
            level.resident_memory_bytes,
            level.peak_resident_memory_bytes
        );
    }
    println!("workspace_read_seconds={:.6}", report.workspace_read_seconds);
    println!("workspace_write_seconds={:.6}", report.workspace_write_seconds);
    println!("workspace_compaction_seconds={:.6}", report.workspace_compaction_seconds);
    println!("workspace_read_blocks={}", report.workspace_read_blocks);
    println!("workspace_write_blocks={}", report.workspace_write_blocks);
    println!(
        "forward_relative_l2_error={:.12e}",
        relative_l2(&approximation, &reference)
    );
    println!("solution_norm={solution_norm:.12e}");
    println!("solution_sum={solution_sum:.12e}");
    println!("sample_buffer_bytes={}", report.sample_buffer_bytes);
    println!("factor_bytes={}", report.factor_memory.total_bytes);
    println!(
        "process_peak_resident_bytes={}",
        report.peak_resident_memory_bytes
    );
    println!(
        "cycles={} active_dofs={}",
        factors.cycles().len(),
        factors.active_indices().len()
    );
    let batches = &report.batches;
    println!(
        "id_tiles={} near_tiles={} id_waves={} near_waves={} max_concurrent_tiles={} max_snapshot_bytes={} max_snapshot_columns={}",
        batches.iter().map(|b| b.id_snapshot_tiles).sum::<usize>(),
        batches.iter().map(|b| b.near_snapshot_tiles).sum::<usize>(),
        batches.iter().map(|b| b.id_snapshot_waves).sum::<usize>(),
        batches.iter().map(|b| b.near_snapshot_waves).sum::<usize>(),
        batches
            .iter()
            .map(|b| b.maximum_concurrent_snapshot_tiles)
            .max()
            .unwrap_or(0),
        batches
            .iter()
            .map(|b| b.maximum_concurrent_snapshot_bytes)
            .max()
            .unwrap_or(0),
        batches
            .iter()
            .map(|b| b.maximum_snapshot_columns)
            .max()
            .unwrap_or(0),
    );
}

fn run_memory(
    path: &Path,
    rayon_threads: usize,
    snapshot_tile_columns: Option<usize>,
    maximum_batch_workspace_bytes: Option<usize>,
    tile_scheduling_policy: TileSchedulingPolicy,
) {
    println!(
        "rayon_schedule={:?}",
        std::env::var("RSRS_RAYON_SCHEDULE").ok()
    );
    let cache = Hdf5SketchCache::open(path).unwrap();
    let block = cache.read_block(0, SAMPLE_ROWS).unwrap();
    let SketchBlock::Real {
        y_test, y_sketch, ..
    } = block
    else {
        panic!("expected a real cache")
    };
    let provider = InMemorySampleProvider::new(
        SampleBlock {
            y_test: array(&y_test, SAMPLE_ROWS, DIM),
            y_sketch: array(&y_sketch, SAMPLE_ROWS, DIM),
            z_test: None,
            z_sketch: None,
        },
        ZMode::Transpose,
    )
    .unwrap()
    .into_owned();
    let started = Instant::now();
    let (factors, report) =
        SampledMultilevelFactorization::factorize_planned_with_report_and_options(
            &provider,
            SAMPLE_ROWS,
            &plan(),
            IdMethod::Rrqr,
            options(
                snapshot_tile_columns,
                maximum_batch_workspace_bytes,
                tile_scheduling_policy,
            ),
            rayon_threads,
            MatrixSymmetry::Symmetric,
        )
        .unwrap();
    finish(
        "memory",
        factors,
        report,
        started.elapsed().as_secs_f64(),
        path,
    );
}

#[allow(clippy::too_many_arguments)]
fn run_lru(
    path: &Path,
    workspace_path: &Path,
    budget_bytes: usize,
    block_columns: usize,
    rayon_threads: usize,
    snapshot_tile_columns: Option<usize>,
    maximum_batch_workspace_bytes: Option<usize>,
    tile_scheduling_policy: TileSchedulingPolicy,
) {
    // A resume run must reopen the compacted generation published by the
    // preceding checkpoint.  Creating a fresh working cache here would erase
    // the transformed samples while still restoring the factor metadata,
    // producing a numerically invalid solve.
    let mut workspace = if let Ok(next_level) = std::env::var("RSRS_RESUME_NEXT_LEVEL") {
        let next_level = next_level.parse::<usize>().expect("invalid RSRS_RESUME_NEXT_LEVEL");
        assert!(next_level > 0, "resume level must be positive");
        let current = workspace_path.join(format!(
            "checkpoint_level_{}_generation_{}.h5",
            next_level - 1,
            next_level
        ));
        Hdf5SampleWorkspace::open_real_checkpoint(
            path,
            workspace_path,
            current,
            SAMPLE_ROWS,
            block_columns,
            budget_bytes,
        )
        .unwrap()
    } else {
        Hdf5SampleWorkspace::create_real(
            path,
            workspace_path,
            SAMPLE_ROWS,
            block_columns,
            budget_bytes,
        )
        .unwrap()
    };
    let started = Instant::now();
    let (factors, report) =
        SampledMultilevelFactorization::factorize_planned_workspace_with_report_and_options(
            &mut workspace,
            SAMPLE_ROWS,
            &plan(),
            IdMethod::Rrqr,
            options(
                snapshot_tile_columns,
                maximum_batch_workspace_bytes,
                tile_scheduling_policy,
            ),
            rayon_threads,
            MatrixSymmetry::Symmetric,
        )
        .unwrap();
    println!("lru_budget_bytes={budget_bytes}");
    println!("lru_block_columns={block_columns}");
    println!("snapshot_tile_columns={snapshot_tile_columns:?}");
    println!("maximum_batch_workspace_bytes={maximum_batch_workspace_bytes:?}");
    println!("tile_scheduling_policy={tile_scheduling_policy:?}");
    finish(
        "hdf5_lru",
        factors,
        report,
        started.elapsed().as_secs_f64(),
        path,
    );
}

fn parse_usize(value: Option<String>, name: &str) -> usize {
    value
        .unwrap_or_else(|| panic!("missing {name}"))
        .parse()
        .unwrap_or_else(|_| panic!("invalid {name}"))
}

fn parse_optional_usize(value: Option<String>) -> Option<usize> {
    value.and_then(|value| {
        if value == "none" {
            None
        } else {
            Some(value.parse().expect("invalid optional integer"))
        }
    })
}

fn parse_tile_policy(value: Option<String>) -> TileSchedulingPolicy {
    match value.as_deref().unwrap_or("parallelism_first") {
        "parallelism_first" => TileSchedulingPolicy::ParallelismFirst,
        "memory_first" => TileSchedulingPolicy::MemoryFirst,
        value => panic!("invalid tile policy {value:?}"),
    }
}

fn main() {
    std::env::set_var("OPENBLAS_NUM_THREADS", "1");
    let mut arguments = std::env::args().skip(1);
    let mode = arguments
        .next()
        .expect("mode must be prepare, memory, or lru");
    let path = arguments.next().expect("missing cache path");
    match mode.as_str() {
        "prepare" => prepare(Path::new(&path)),
        "memory" => {
            let threads = parse_usize(arguments.next(), "rayon threads");
            let tile_columns = parse_optional_usize(arguments.next());
            let maximum_batch_mib = parse_optional_usize(arguments.next());
            let tile_policy = parse_tile_policy(arguments.next());
            run_memory(
                Path::new(&path),
                threads,
                tile_columns,
                maximum_batch_mib.map(|mib| mib * 1024 * 1024),
                tile_policy,
            );
        }
        "lru" => {
            let workspace = arguments.next().expect("missing workspace path");
            let budget_mib = parse_usize(arguments.next(), "budget MiB");
            let block_columns = parse_usize(arguments.next(), "block columns");
            let threads = parse_usize(arguments.next(), "rayon threads");
            let tile_columns = parse_optional_usize(arguments.next());
            let maximum_batch_mib = parse_optional_usize(arguments.next());
            let tile_policy = parse_tile_policy(arguments.next());
            run_lru(
                Path::new(&path),
                Path::new(&workspace),
                budget_mib * 1024 * 1024,
                block_columns,
                threads,
                tile_columns,
                maximum_batch_mib.map(|mib| mib * 1024 * 1024),
                tile_policy,
            );
        }
        _ => panic!("unknown mode {mode:?}; use prepare, memory, or lru"),
    }
}
