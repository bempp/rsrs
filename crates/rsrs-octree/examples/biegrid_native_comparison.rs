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
use rsrs_octree::fixed_rank_plan_from_octree_with_options;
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
    let pts = points(cells);
    let tree = Octree::new(&pts,6,50,&comm);
    let plan = fixed_rank_plan_from_octree_with_options(&tree,1,RANK,8,
        FixedRankSamplingMode::PerLevel,BatchingStrategy::HistoricalActiveNearFields);
    let rows = plan.required_sample_rows;
    println!("rows={rows}\ndimension={n}");
    elapsed("planning",started);
    if std::env::args().nth(1).as_deref()==Some("plan") { return; }
    let start=Instant::now();
    let table=kernel_table(cells);
    let mut matrix=DynArray::<f64,2>::from_shape([n,n]);
    for c in 0..n { for r in 0..n {matrix[[r,c]]=entry(&table,side,r,c);} }
    elapsed("assembly",start);
    let start=Instant::now();
    let mut test=DynArray::<f64,2>::from_shape([rows,n]);
    for row in 0..rows {
        let mut rng=ChaCha8Rng::seed_from_u64(mix_seed(SEED ^ (row as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ (n as u64).rotate_left(21)));
        for col in 0..n { test[[row,col]]=rng.sample(StandardNormal); }
    }
    let sketch=dot_blas!(test.r(),matrix.r());
    elapsed("sampling",start);
    fingerprints(rows,n,|r,c|test[[r,c]],|r,c|sketch[[r,c]]);
    let provider=OwnedSampleProvider::new(SampleBlock{y_test:test,y_sketch:sketch,z_test:None,z_sketch:None},ZMode::Transpose).unwrap();
    let regularization=Regularization{mode:RegularizationMode::Historical,relative:1e-10,absolute_floor:0.0};
    let solver=RegularizedLeastSquaresMethod::Lu;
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
    rss_kib("after_factor");
    println!("active_dofs={}\ncycles={}",report.final_active_dofs,factor.cycles().len());
    for level in &report.levels {
        let mut phase = [0.0; 4];
        for b in report.batches.iter().filter(|b| b.level == level.level) {
            for (total, seconds) in phase.iter_mut().zip([b.id_seconds, b.id_update_seconds, b.near_extraction_seconds, b.lu_update_seconds]) {
                *total += seconds;
            }
        }
        println!("level_phase={} {} {} {} {:.6} {:.6} {:.6} {:.6}", level.level, level.active_dofs_before,
            level.active_dofs_after, level.maximum_sample_rows_used, phase[0], phase[1], phase[2], phase[3]);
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
}
