extern crate blas_src;
extern crate lapack_src;
extern crate openblas_src;
use bempp_octree::Octree;
use rand::{Rng,SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;
use rlst::{dense::array::DynArray, dot_blas};
use rsrs_core::{
    configuration::{MatrixSymmetry, PivotMethod, SampleUse, TileSchedulingPolicy},
    elementary_factor::FactorMode, interpolative_decomposition::IdMethod,
    regularized_least_squares::{Regularization,RegularizationMode,RegularizedLeastSquaresMethod},
    sampled_id::{OwnedSampleProvider,SampleBlock,ZMode},
    sampled_multilevel::SampledMultilevelFactorization,
    sampled_options::{SampledFactorizationOptions,ExtractionOptions,NullificationMethod,PivotOptions},
    scheduling::{BatchingStrategy,FixedRankSamplingMode},
};
use rsrs_core::scheduling::build_fixed_rank_plan_with_options;
use rsrs_octree::hierarchy_from_octree;
include!("biegrid_common.inc");

fn mix_seed(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

fn main() {
    let universe = mpi::initialize().unwrap();
    let comm = universe.world();
    let started = Instant::now();
    let cells = cells();
    let side = cells+1;
    let n = side * side;
    let cache = std::env::var_os("BIEGRID_SHARED_FIXTURE").map(std::path::PathBuf::from);
    let pts = benchmark_points(cells, cache.is_some());
    let tree = Octree::new(&pts,6,50,&comm);
    elapsed("point_and_tree_build", started);
    let stage = Instant::now();
    let hierarchy = hierarchy_from_octree(&tree, 1);
    elapsed("hierarchy", stage);
    let stage = Instant::now();
    let plan = build_fixed_rank_plan_with_options(n, &hierarchy, RANK, 8,
        FixedRankSamplingMode::PerLevel,BatchingStrategy::HistoricalActiveNearFields);
    drop(hierarchy);
    elapsed("fixed_rank_plan", stage);
    let rows = plan.required_sample_rows;
    println!("rows={rows}\ndimension={n}");
    elapsed("planning",started);
    if std::env::args().nth(1).as_deref()==Some("plan") { return; }
    let start=Instant::now();
    let (table, weights)=benchmark_kernel(cells, cache.as_deref());
    let mut matrix=DynArray::<f64,2>::from_shape([n,n]);
    for c in 0..n { for r in 0..n {matrix[[r,c]]=benchmark_entry(&table,side,r,c,&weights);} }
    elapsed("assembly",start);
    let start=Instant::now();
    let mut test=DynArray::<f64,2>::from_shape([rows,n]);
    let sketch = if let Some(path) = cache.as_deref() {
        let mut sketch = DynArray::<f64,2>::from_shape([rows,n]);
        read_scalars(&path.join("tests.f64"), test.data_mut().unwrap());
        read_scalars(&path.join("sketches.f64"), sketch.data_mut().unwrap());
        for row in [0, rows/2, rows-1] {
            for dest in [0, n/2, n-1] {
                let expected: f64 = (0..n).map(|col| matrix[[dest,col]] * test[[row,col]]).sum();
                assert!((expected-sketch[[row,dest]]).abs() < 1e-11);
            }
        }
        elapsed("cache_load_and_check",start);
        sketch
    } else {
    for row in 0..rows {
        let mut rng=ChaCha8Rng::seed_from_u64(mix_seed(SEED ^ (row as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ (n as u64).rotate_left(21)));
        for col in 0..n { test[[row,col]]=rng.sample(StandardNormal); }
    }
    let sketch=dot_blas!(test.r(),matrix.r());
    elapsed("sampling",start);
    sketch
    };
    fingerprints(rows,n,|r,c|test[[r,c]],|r,c|sketch[[r,c]]);
    let provider=OwnedSampleProvider::new(SampleBlock{y_test:test,y_sketch:sketch,z_test:None,z_sketch:None},ZMode::Transpose).unwrap();
    let regularization=Regularization{mode:RegularizationMode::Historical,relative:if std::env::var_os("BIEGRID_CHOLESKY").is_some() { 1e-4 } else { 1e-10 },absolute_floor:0.0};
    let solver = if std::env::var_os("BIEGRID_CHOLESKY").is_some() {
        RegularizedLeastSquaresMethod::Cholesky
    } else { RegularizedLeastSquaresMethod::Lu };
    let extract=ExtractionOptions{solver,regularization};
    let mut options=SampledFactorizationOptions{sample_use:SampleUse::LevelBudget,sample_oversampling:8.into(),
        fail_if_insufficient:true,nullification:NullificationMethod::Projection{solver,regularization},
        near_extraction:extract,diagonal_extraction:extract,near_pivot:PivotOptions{method:PivotMethod::Lu,shift:1e-10},
        diagonal_pivot:PivotOptions{method:PivotMethod::Lu,shift:0.0},snapshot_tile_columns:None,
        maximum_batch_workspace_bytes:Some(96<<20),tile_scheduling_policy:TileSchedulingPolicy::MemoryFirst,
        reuse_worker_workspaces:false,rayon_threads_by_level:None};
    if std::env::var_os("BIEGRID_FULL_CACHE").is_some() {
        options.sample_use = SampleUse::FullCache;
    }
    if std::env::var_os("BIEGRID_UNCAPPED_BATCH").is_some() {
        options.maximum_batch_workspace_bytes = None;
    }
    // Optional ablations leave the benchmark defaults, ranks and probes intact.
    if std::env::var_os("BIEGRID_REUSE_WORKSPACE").is_some() {
        options.reuse_worker_workspaces = true;
    }
    if std::env::var_os("BIEGRID_HYBRID_PIVOT").is_some() {
        options.near_pivot.method = PivotMethod::LuHybrid;
    }
    rss_kib("before_factor");
    let start=Instant::now();
    let (factor,report)=SampledMultilevelFactorization::factorize_planned_with_report_and_options(
        &provider,rows,&plan,IdMethod::Rrqr,options,threads(),MatrixSymmetry::Symmetric).unwrap();
    elapsed("factor",start);
    for (threads, calls) in rsrs_core::dense_execution::calls_by_inner_threads() {
        println!("dense_inner_threads={threads} calls={calls}");
    }
    rss_kib("after_factor");
    println!("active_dofs={}\ncycles={}",report.final_active_dofs,factor.cycles().len());
    for level in &report.levels {
        println!("dense_level_policy={} {}", level.level,
            rsrs_core::dense_execution::configuration_for_level(level.level));
        let mut phase = [0.0; 4];
        for b in report.batches.iter().filter(|b| b.level == level.level) {
            for (total, seconds) in phase.iter_mut().zip([b.id_seconds, b.id_update_seconds, b.near_extraction_seconds, b.lu_update_seconds]) {
                *total += seconds;
            }
        }
        println!("level_phase={} {} {} {} {:.6} {:.6} {:.6} {:.6}", level.level, level.active_dofs_before,
            level.active_dofs_after, level.maximum_sample_rows_used, phase[0], phase[1], phase[2], phase[3]);
    }
    for level in &report.levels {
        let batches: Vec<_> = report.batches.iter().filter(|b| b.level == level.level).collect();
        println!("batch_setup={} {} {:.6} {:.6}", level.level, batches.len(),
            batches.iter().map(|b| b.id_batch_setup_seconds).sum::<f64>(),
            batches.iter().map(|b| b.near_batch_setup_seconds).sum::<f64>());
    }
    let x=probe(n);
    let mut rhs=DynArray::<f64,2>::from_shape([n,1]);
    for i in 0..n {rhs[[i,0]]=x[i];}
    let reference=dot_blas!(matrix.r(),rhs.r());
    let start=Instant::now();
    let approx=factor.apply(&rhs,FactorMode::NoTrans,false).unwrap();
    elapsed("apply",start);
    let sol=factor.apply(&rhs,FactorMode::NoTrans,true).unwrap();
    let recovered=dot_blas!(matrix.r(),sol.r());
    println!("forward_error={:.12e}\ninverse_residual={:.12e}",relative(approx.data().unwrap(),reference.data().unwrap()),relative(recovered.data().unwrap(),&x));
    if std::env::var_os("BIEGRID_APPLY_BENCHMARK").is_some() {
        // A 512-DOF explicit diagonal block, as used when restoring a factor
        // snapshot. The orthogonal reflection is its own inverse.
        let size = report.final_active_dofs;
        let make_reflection = || {
            let mut a = DynArray::<f64, 2>::from_shape([size, size]);
            for col in 0..size {
                for row in 0..size {
                    a[[row, col]] = (row == col) as u8 as f64 - 2.0 / size as f64;
                }
            }
            a
        };
        let diagonal = rsrs_core::diagonal_block::SquareBlock::dense(make_reflection(), make_reflection()).unwrap();
        for count in [1, 6] {
            let mut input = DynArray::<f64, 2>::from_shape([n, count]);
            for col in 0..count {
                for row in 0..n {
                    input[[row, col]] = x[(row + 13 * col) % n];
                }
            }
            for inverse in [false, true] {
                let mut times = Vec::with_capacity(11);
                let mut checksum = 0.;
                for rep in 0..12 {
                    let started = Instant::now();
                    let y = factor.apply(&input, FactorMode::NoTrans, inverse).unwrap();
                    let duration = started.elapsed().as_secs_f64();
                    if rep != 0 { times.push(duration); }
                    checksum = y.data().unwrap().iter().step_by(31).sum::<f64>();
                    std::hint::black_box(&y);
                }
                times.sort_by(f64::total_cmp);
                println!("apply_benchmark={count} {inverse} {:.9} {checksum:.14e}", times[5]);
                let mut panel = DynArray::<f64, 2>::from_shape([size, count]);
                for col in 0..count { for row in 0..size { panel[[row,col]]=input[[row,col]]; } }
                let expected_sum: f64 = panel.data().unwrap().iter().sum();
                let mut measurements = Vec::new();
                for _ in 0..11 {
                    let started = Instant::now();
                    for _ in 0..10 {
                        diagonal.apply_left_in_place(&mut panel, FactorMode::NoTrans, inverse).unwrap();
                    }
                    measurements.push(started.elapsed().as_secs_f64() / 10.0);
                }
                assert!((panel.data().unwrap().iter().sum::<f64>() - expected_sum).abs() < 1e-8);
                measurements.sort_by(f64::total_cmp);
                println!("dense_apply={count} {inverse} {:.9}", measurements[5]);
            }
        }
    }

}
