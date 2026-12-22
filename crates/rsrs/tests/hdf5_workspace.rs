#![cfg(feature = "hdf5-store")]

use hdf5::{types::VarLenUnicode, File};
use ndarray::Array2;
use num_complex::Complex64;
use rlst::{dense::array::DynArray, RlstScalar};
use rsrs::{
    core::{
        configuration::{
            AdaptiveWorkspaceConfiguration, MatrixSymmetry, ParentRankPolicy, PivotMethod,
            RankSelection,
        },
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
        scheduling::{FactorizationPlan, PlannedBatch, PlannedLevel},
    },
    hdf5_workspace::Hdf5SampleWorkspace,
    samples::{
        generate_complex, GeneratorSpec, SampleCacheMetadata, ScalarKind, TestDistribution,
        TestFamily, TestMatrixRecipe, FORMAT_VERSION,
    },
};
use std::{collections::BTreeMap, str::FromStr};

#[cfg(target_os = "macos")]
extern crate blas_src;
#[cfg(target_os = "linux")]
extern crate blas_src;
#[cfg(target_os = "macos")]
extern crate lapack_src;
#[cfg(target_os = "linux")]
extern crate lapack_src;
#[cfg(target_os = "linux")]
extern crate openblas_src;

fn matrix(n: usize) -> DynArray<Complex64, 2> {
    let mut result = DynArray::<Complex64, 2>::from_shape([n, n]);
    for row in 0..n {
        for column in 0..n {
            result[[row, column]] = Complex64::new(
                if row == column { 10.0 } else { 0.0 }
                    + ((3 * row + 5 * column + 1) % 17) as f64 / 31.0,
                ((7 * row + 2 * column + 3) % 13) as f64 / 37.0,
            );
        }
    }
    result
}

fn generated(rows: usize, n: usize, family: TestFamily) -> (GeneratorSpec, DynArray<Complex64, 2>) {
    let spec = GeneratorSpec::new(41, family, TestDistribution::CircularComplexGaussian);
    let values = generate_complex(&spec, 0, rows, n).unwrap();
    let mut result = DynArray::<Complex64, 2>::from_shape([rows, n]);
    for row in 0..rows {
        for column in 0..n {
            result[[row, column]] = values[row * n + column];
        }
    }
    (spec, result)
}

fn sketches(
    operator: &DynArray<Complex64, 2>,
    tests: &DynArray<Complex64, 2>,
    transpose: bool,
    conjugate: bool,
) -> DynArray<Complex64, 2> {
    let rows = tests.shape()[0];
    let n = tests.shape()[1];
    let mut result = DynArray::<Complex64, 2>::from_shape([rows, n]);
    for sample in 0..rows {
        for output in 0..n {
            let mut value = Complex64::new(0.0, 0.0);
            for input in 0..n {
                let coefficient = if transpose {
                    operator[[input, output]]
                } else {
                    operator[[output, input]]
                };
                let coefficient = if conjugate {
                    coefficient.conj()
                } else {
                    coefficient
                };
                value += coefficient * tests[[sample, input]];
            }
            result[[sample, output]] = value;
        }
    }
    result
}

fn write_complex(group: &hdf5::Group, matrix: &DynArray<Complex64, 2>) {
    let shape = (matrix.shape()[0], matrix.shape()[1]);
    let real = Array2::from_shape_fn(shape, |(row, column)| matrix[[row, column]].re);
    let imag = Array2::from_shape_fn(shape, |(row, column)| matrix[[row, column]].im);
    group
        .new_dataset_builder()
        .with_data(&real)
        .create("real")
        .unwrap();
    group
        .new_dataset_builder()
        .with_data(&imag)
        .create("imag")
        .unwrap();
}

fn write_cache(
    path: &std::path::Path,
    y_spec: GeneratorSpec,
    z_spec: GeneratorSpec,
    y: &DynArray<Complex64, 2>,
    z: &DynArray<Complex64, 2>,
) {
    let file = File::create(path).unwrap();
    let sketches = file.create_group("sketches").unwrap();
    write_complex(&sketches.create_group("y").unwrap(), y);
    write_complex(&sketches.create_group("z").unwrap(), z);
    let metadata = SampleCacheMetadata {
        format_version: FORMAT_VERSION,
        scalar_kind: ScalarKind::Complex64,
        operator_dimension: y.shape()[1],
        y_test: TestMatrixRecipe {
            rows: y.shape()[0],
            columns: y.shape()[1],
            generator: y_spec,
        },
        z_test: Some(TestMatrixRecipe {
            rows: z.shape()[0],
            columns: z.shape()[1],
            generator: z_spec,
        }),
        z_mode: Some(rsrs::samples::ZMode::Adjoint),
        operator_fingerprint: [9; 32],
        annotations: BTreeMap::new(),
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
        .write_scalar(&(y.shape()[0] as u64))
        .unwrap();
}

fn plan(n: usize) -> FactorizationPlan {
    let levels = vec![
        vec![SampledCyclePlan {
            box_id: 0,
            parent_id: None,
            target_indices: vec![0, 1, 2, 3],
            near_indices: vec![0, 1, 2, 3, 4, 5, 6, 7],
            rank: 2,
            sample_rows: None,
        }],
        vec![SampledCyclePlan {
            box_id: 0,
            parent_id: None,
            target_indices: vec![4, 5, 6, 7],
            near_indices: (0..10).collect(),
            rank: 2,
            sample_rows: None,
        }],
    ];
    FactorizationPlan {
        dimension: n,
        required_sample_rows: n,
        rank_selection: RankSelection::Fixed { rank: 2 },
        parent_rank_policy: ParentRankPolicy::Minimum,
        levels: levels
            .into_iter()
            .enumerate()
            .map(|(level, cycles)| PlannedLevel {
                level,
                batches: vec![PlannedBatch { cycles }],
            })
            .collect(),
    }
}

fn options() -> SampledFactorizationOptions<Complex64> {
    let regularization = Regularization {
        mode: RegularizationMode::Scaled,
        relative: 1.0e-14,
        absolute_floor: 0.0,
    };
    let extraction = ExtractionOptions {
        solver: RegularizedLeastSquaresMethod::Cholesky,
        regularization,
    };
    SampledFactorizationOptions {
        ram_workspace_policy: Default::default(),
        sample_use: rsrs::core::configuration::SampleUse::FullCache,
        sample_oversampling: 8.into(),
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
            method: PivotMethod::LuHybrid,
            shift: 0.0,
        },
        snapshot_tile_columns: None,
        maximum_batch_workspace_bytes: None,
        tile_scheduling_policy: rsrs_core::configuration::TileSchedulingPolicy::ParallelismFirst,
        reuse_worker_workspaces: true,
        rayon_threads_by_level: None,
    }
}

#[test]
fn hdf5_lru_factorization_matches_in_memory_and_preserves_raw_cache() {
    compare_disk_and_memory(None);
}

#[test]
fn growing_level_prefix_replays_new_rows_and_preserves_raw_cache() {
    compare_disk_and_memory(Some(RankSelection::Fixed { rank: 2 }));
}

#[test]
fn tolerance_prefix_growth_matches_eager_updates_with_inherited_rank() {
    compare_disk_and_memory(Some(RankSelection::ToleranceWithMaximumRank {
        tolerance: 1.0e-3,
        maximum_rank: 2,
    }));
}

fn compare_disk_and_memory(rank: Option<RankSelection>) {
    let n = 12;
    let rows = 32;
    let operator = matrix(n);
    let (y_spec, y_test) = generated(rows, n, TestFamily::Y);
    let (z_spec, z_test) = generated(rows, n, TestFamily::Z);
    let y_sketch = sketches(&operator, &y_test, false, false);
    let z_sketch = sketches(&operator, &z_test, true, true);
    let provider = InMemorySampleProvider::new(
        SampleBlock {
            y_test,
            y_sketch: {
                let mut copy = DynArray::from_shape(y_sketch.shape());
                copy.fill_from(&y_sketch);
                copy
            },
            z_test: Some(z_test),
            z_sketch: Some({
                let mut copy = DynArray::from_shape(z_sketch.shape());
                copy.fill_from(&z_sketch);
                copy
            }),
        },
        ZMode::Adjoint,
    )
    .unwrap();
    let mut plan = plan(n);
    let mut configuration = options();
    if let Some(rank) = rank {
        plan.rank_selection = rank;
        plan.levels[0].batches[0].cycles[0].parent_id = Some(0);
        plan.levels[1].batches[0].cycles[0].near_indices = (0..n).collect();
        configuration.sample_use = rsrs_core::configuration::SampleUse::LevelBudget;
        if matches!(rank, RankSelection::Fixed { .. }) {
            plan.levels[0].batches[0].cycles[0].sample_rows = Some(20);
            plan.levels[1].batches[0].cycles[0].sample_rows = Some(25);
        }
    }
    let (memory_factors, _) =
        SampledMultilevelFactorization::factorize_planned_with_report_and_options(
            &provider,
            rows,
            &plan,
            IdMethod::Rrqr,
            configuration.clone(),
            4,
            MatrixSymmetry::General,
        )
        .unwrap();

    let directory = tempfile::tempdir().unwrap();
    let raw = directory.path().join("raw.h5");
    write_cache(&raw, y_spec, z_spec, &y_sketch, &z_sketch);
    let raw_before = std::fs::read(&raw).unwrap();
    let one_block = rows * 3 * std::mem::size_of::<Complex64>() + 3 * std::mem::size_of::<usize>();
    let mut workspace = Hdf5SampleWorkspace::create_complex(
        &raw,
        directory.path().join("working"),
        rows,
        3,
        one_block,
    )
    .unwrap();
    workspace.configure_adaptive_memory(AdaptiveWorkspaceConfiguration {
        total_memory_bytes: 512 * 1024 * 1024,
        safety_reserve_bytes: 1024 * 1024,
        minimum_cache_bytes: one_block,
        maximum_cache_bytes: Some(one_block),
    });
    let (disk_factors, report) =
        SampledMultilevelFactorization::factorize_planned_workspace_with_report_and_options(
            &mut workspace,
            rows,
            &plan,
            IdMethod::Rrqr,
            // Force non-prefix row windows on all four complex sample families.
            SampledFactorizationOptions {
                ram_workspace_policy: Default::default(),
                maximum_batch_workspace_bytes: Some(1024),
                ..configuration
            },
            4,
            MatrixSymmetry::General,
        )
        .unwrap();
    assert_eq!(std::fs::read(&raw).unwrap(), raw_before);
    if let Some(rank) = rank {
        let second_rows = if matches!(rank, RankSelection::Fixed { .. }) {
            25
        } else {
            4 + report.levels[0].active_dofs_after + 8
        };
        assert_eq!(report.levels[0].maximum_sample_rows_used, 20);
        assert_eq!(report.levels[1].maximum_sample_rows_used, second_rows);
        let first = File::open(
            directory
                .path()
                .join("working/checkpoint_level_0_generation_1.h5"),
        )
        .unwrap();
        let second = File::open(
            directory
                .path()
                .join("working/checkpoint_level_1_generation_2.h5"),
        )
        .unwrap();
        assert_eq!(
            first.dataset("working/y_test/real").unwrap().shape(),
            [20, report.levels[0].active_dofs_after]
        );
        assert_eq!(
            second.dataset("working/y_test/real").unwrap().shape(),
            [second_rows, report.levels[1].active_dofs_after]
        );
    }
    assert!(workspace.current_checkpoint() != workspace.raw_cache());
    assert!(report.sample_buffer_bytes > 0);
    assert!(report.sample_buffer_bytes <= one_block as u64);
    assert_eq!(report.adaptive_memory_target_bytes, 512 * 1024 * 1024);
    assert_eq!(report.minimum_sample_cache_budget_bytes, one_block as u64);
    assert_eq!(report.maximum_sample_cache_budget_bytes, one_block as u64);
    assert!(report.peak_estimated_batch_temporary_bytes > 0);

    let mut rhs = DynArray::<Complex64, 2>::from_shape([n, 2]);
    for row in 0..n {
        for column in 0..2 {
            rhs[[row, column]] = Complex64::new(
                (row + column + 1) as f64 / 9.0,
                (2 * row + column) as f64 / 17.0,
            );
        }
    }
    for mode in [
        FactorMode::NoTrans,
        FactorMode::Transpose,
        FactorMode::Adjoint,
        FactorMode::Conjugate,
    ] {
        for inverse in [false, true] {
            let expected = memory_factors.apply(&rhs, mode, inverse).unwrap();
            let actual = disk_factors.apply(&rhs, mode, inverse).unwrap();
            for row in 0..n {
                for column in 0..2 {
                    assert!(
                        RlstScalar::abs(actual[[row, column]] - expected[[row, column]]) < 2.0e-11
                    );
                }
            }
        }
    }
}

#[test]
fn grouped_disk_updates_keep_overlap_order_and_reduce_cache_reads() {
    use rsrs::core::sample_workspace::{MutableSampleWorkspace, SampleFamily};
    let (rows, n) = (9, 6);
    let operator = matrix(n);
    let (ys, y) = generated(rows, n, TestFamily::Y);
    let (zs, z) = generated(rows, n, TestFamily::Z);
    let raw_dir = tempfile::tempdir().unwrap();
    let raw = raw_dir.path().join("raw.h5");
    write_cache(&raw, ys, zs, &sketches(&operator, &y, false, false),
        &sketches(&operator, &z, true, true));
    let budget = rows * 2 * std::mem::size_of::<Complex64>() + 2 * std::mem::size_of::<usize>();
    let mut sequential = Hdf5SampleWorkspace::create_complex(&raw, raw_dir.path().join("seq"), rows, 2, budget).unwrap();
    let mut grouped = Hdf5SampleWorkspace::create_complex(&raw, raw_dir.path().join("group"), rows, 2, budget).unwrap();
    let columns = [0, 2, 0, 4];
    let first = DynArray::<Complex64, 2>::from_shape_and_vec([5, 4],
        (0..20).map(|i| Complex64::new(i as f64 * 0.025, 0.125)).collect());
    let second = DynArray::<Complex64, 2>::from_shape_and_vec([5, 4],
        (0..20).map(|i| Complex64::new(-0.125, i as f64 * 0.05)).collect());
    for values in [&first, &second] {
        sequential.add_family_window(SampleFamily::YSketch, 2, 5, &columns, values).unwrap();
    }
    grouped.add_family_windows(SampleFamily::YSketch, 2, 5,
        &[(&columns, &first), (&columns, &second)]).unwrap();
    assert!(grouped.io_statistics().read_blocks < sequential.io_statistics().read_blocks);
    let all = (0..n).collect::<Vec<_>>();
    let a = sequential.read_family_columns(SampleFamily::YSketch, rows, &all).unwrap();
    let b = grouped.read_family_columns(SampleFamily::YSketch, rows, &all).unwrap();
    assert_eq!(a.data().unwrap(), b.data().unwrap());
}
