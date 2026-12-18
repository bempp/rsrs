//! Native Rust sketch generation for sampled RSRS.
//!
//! Operators receive conventional column batches of shape `(dimension,
//! batch_size)`. The sampler generates canonical seeded Gaussian tests,
//! applies the operator in bounded batches, and returns the row-oriented
//! [`SampleBlock`] consumed by `rsrs-core`.

use rlst::{base_types::c64, dense::array::DynArray, RlstScalar};
use rsrs_core::sampled_id::{InMemorySampleProvider, SampleBlock, SampleError};
use rsrs_samples::{
    generate_complex, generate_real, GeneratorError, GeneratorSpec, SampleCacheMetadata,
    ScalarKind, TestDistribution, TestFamily, TestMatrixRecipe, FORMAT_VERSION,
};
use std::{collections::BTreeMap, error::Error, fmt};

#[cfg(test)]
extern crate blas_src;
#[cfg(test)]
extern crate lapack_src;
#[cfg(all(test, target_os = "linux"))]
extern crate openblas_src;

/// Operator action requested by the native sampler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OperatorMode {
    NoTrans,
    Transpose,
    Adjoint,
}

/// A Rust-native matrix-free operator that can generate RSRS sketches.
///
/// `input` and `output` both have shape `(dimension, number_of_vectors)`.
/// Implementations may use internal Rayon, OpenMP, BLAS, FMM, or other
/// parallelism. Calls are made sequentially in bounded batches so an operator
/// remains free to use all of its configured threads.
pub trait SampleableOperator<Item: RlstScalar>: Sync {
    type Error: Error + Send + Sync + 'static;

    fn dimension(&self) -> usize;

    fn apply(
        &self,
        mode: OperatorMode,
        input: &DynArray<Item, 2>,
        output: &mut DynArray<Item, 2>,
    ) -> Result<(), Self::Error>;
}

/// Configuration for one native sampling pass.
#[derive(Debug, Clone)]
pub struct NativeSamplingConfig {
    pub rows: usize,
    pub batch_size: usize,
    pub seed: u64,
    /// Test distribution. `None` selects real Gaussian tests for real
    /// operators and circular complex Gaussian tests for complex operators.
    pub distribution: Option<TestDistribution>,
    /// Reciprocal nonzero probability used by sparse JL distributions.
    pub sparse_inverse_density: u32,
    /// `None` creates a Y-only sample set. General nonsymmetric RSRS normally
    /// uses `Some(Transpose)` or `Some(Adjoint)`.
    pub z_mode: Option<rsrs_samples::ZMode>,
    pub operator_fingerprint: [u8; 32],
    pub annotations: BTreeMap<String, String>,
}

impl NativeSamplingConfig {
    pub fn new(
        rows: usize,
        batch_size: usize,
        seed: u64,
        z_mode: Option<rsrs_samples::ZMode>,
        operator_fingerprint: [u8; 32],
    ) -> Self {
        Self {
            rows,
            batch_size,
            seed,
            distribution: None,
            sparse_inverse_density: 8,
            z_mode,
            operator_fingerprint,
            annotations: BTreeMap::new(),
        }
    }
}

/// Native samples together with the portable recipe needed to reproduce their
/// test matrices or persist their sketches.
pub struct NativeSamples<Item: RlstScalar> {
    pub block: SampleBlock<Item>,
    pub metadata: SampleCacheMetadata,
}

impl<Item: RlstScalar> NativeSamples<Item> {
    pub fn into_provider(self) -> Result<InMemorySampleProvider<Item>, SampleError> {
        let z_mode = match self.metadata.z_mode {
            Some(rsrs_samples::ZMode::Adjoint) => rsrs_core::sampled_id::ZMode::Adjoint,
            Some(rsrs_samples::ZMode::Transpose) | None => rsrs_core::sampled_id::ZMode::Transpose,
        };
        InMemorySampleProvider::new(self.block, z_mode)
    }
}

#[derive(Debug)]
pub enum NativeSamplingError<OperatorError> {
    InvalidConfiguration(String),
    Generator(GeneratorError),
    Operator(OperatorError),
}

impl<OperatorError: fmt::Display> fmt::Display for NativeSamplingError<OperatorError> {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfiguration(message) => out.write_str(message),
            Self::Generator(error) => error.fmt(out),
            Self::Operator(error) => error.fmt(out),
        }
    }
}

impl<OperatorError: Error + 'static> Error for NativeSamplingError<OperatorError> {}

impl<OperatorError> From<GeneratorError> for NativeSamplingError<OperatorError> {
    fn from(value: GeneratorError) -> Self {
        Self::Generator(value)
    }
}

/// Scalars supported by the portable canonical test generator.
pub trait NativeSampleScalar: RlstScalar {
    const SCALAR_KIND: ScalarKind;
    const DEFAULT_DISTRIBUTION: TestDistribution;

    fn generate(
        specification: &GeneratorSpec,
        first_row: usize,
        rows: usize,
        dimension: usize,
    ) -> Result<Vec<Self>, GeneratorError>;
}

impl NativeSampleScalar for f64 {
    const SCALAR_KIND: ScalarKind = ScalarKind::Real64;
    const DEFAULT_DISTRIBUTION: TestDistribution = TestDistribution::Gaussian;

    fn generate(
        specification: &GeneratorSpec,
        first_row: usize,
        rows: usize,
        dimension: usize,
    ) -> Result<Vec<Self>, GeneratorError> {
        generate_real(specification, first_row, rows, dimension)
    }
}

impl NativeSampleScalar for c64 {
    const SCALAR_KIND: ScalarKind = ScalarKind::Complex64;
    const DEFAULT_DISTRIBUTION: TestDistribution = TestDistribution::CircularComplexGaussian;

    fn generate(
        specification: &GeneratorSpec,
        first_row: usize,
        rows: usize,
        dimension: usize,
    ) -> Result<Vec<Self>, GeneratorError> {
        generate_complex(specification, first_row, rows, dimension)
    }
}

/// Generate canonical tests and native Rust sketches in bounded batches.
pub fn sample_operator<Item, Operator>(
    operator: &Operator,
    configuration: &NativeSamplingConfig,
) -> Result<NativeSamples<Item>, NativeSamplingError<Operator::Error>>
where
    Item: NativeSampleScalar,
    Operator: SampleableOperator<Item>,
{
    let dimension = operator.dimension();
    if dimension == 0 {
        return Err(NativeSamplingError::InvalidConfiguration(
            "native sampling requires a nonzero operator dimension".into(),
        ));
    }
    if configuration.rows == 0 {
        return Err(NativeSamplingError::InvalidConfiguration(
            "native sampling requires at least one row".into(),
        ));
    }
    if configuration.batch_size == 0 {
        return Err(NativeSamplingError::InvalidConfiguration(
            "native sampling batch size must be positive".into(),
        ));
    }

    let distribution = configuration
        .distribution
        .unwrap_or(Item::DEFAULT_DISTRIBUTION);
    let specification = |family| {
        GeneratorSpec::new(configuration.seed, family, distribution)
            .with_sparse_inverse_density(configuration.sparse_inverse_density)
    };
    let y_spec = specification(TestFamily::Y);
    let z_spec = configuration.z_mode.map(|_| specification(TestFamily::Z));
    let mut y_test = DynArray::<Item, 2>::from_shape([configuration.rows, dimension]);
    let mut y_sketch = DynArray::<Item, 2>::from_shape([configuration.rows, dimension]);
    let mut z_test = z_spec
        .as_ref()
        .map(|_| DynArray::<Item, 2>::from_shape([configuration.rows, dimension]));
    let mut z_sketch = z_spec
        .as_ref()
        .map(|_| DynArray::<Item, 2>::from_shape([configuration.rows, dimension]));

    for first in (0..configuration.rows).step_by(configuration.batch_size) {
        let rows = configuration.batch_size.min(configuration.rows - first);
        sample_family(
            operator,
            OperatorMode::NoTrans,
            &y_spec,
            first,
            rows,
            &mut y_test,
            &mut y_sketch,
        )?;
        if let (Some(specification), Some(test), Some(sketch), Some(z_mode)) = (
            z_spec.as_ref(),
            z_test.as_mut(),
            z_sketch.as_mut(),
            configuration.z_mode,
        ) {
            let mode = match z_mode {
                rsrs_samples::ZMode::Transpose => OperatorMode::Transpose,
                rsrs_samples::ZMode::Adjoint => OperatorMode::Adjoint,
            };
            sample_family(operator, mode, specification, first, rows, test, sketch)?;
        }
    }

    let recipe = |generator| TestMatrixRecipe {
        rows: configuration.rows,
        columns: dimension,
        generator,
    };
    let metadata = SampleCacheMetadata {
        format_version: FORMAT_VERSION,
        scalar_kind: Item::SCALAR_KIND,
        operator_dimension: dimension,
        y_test: recipe(y_spec),
        z_test: z_spec.map(recipe),
        z_mode: configuration.z_mode,
        operator_fingerprint: configuration.operator_fingerprint,
        annotations: configuration.annotations.clone(),
    };
    metadata
        .validate()
        .map_err(|error| NativeSamplingError::InvalidConfiguration(error.to_string()))?;
    Ok(NativeSamples {
        block: SampleBlock {
            y_test,
            y_sketch,
            z_test,
            z_sketch,
        },
        metadata,
    })
}

fn sample_family<Item, Operator>(
    operator: &Operator,
    mode: OperatorMode,
    specification: &GeneratorSpec,
    first: usize,
    rows: usize,
    full_test: &mut DynArray<Item, 2>,
    full_sketch: &mut DynArray<Item, 2>,
) -> Result<(), NativeSamplingError<Operator::Error>>
where
    Item: NativeSampleScalar,
    Operator: SampleableOperator<Item>,
{
    let dimension = operator.dimension();
    let values = Item::generate(specification, first, rows, dimension)?;
    let mut input = DynArray::<Item, 2>::from_shape([dimension, rows]);
    for local_row in 0..rows {
        for coordinate in 0..dimension {
            let value = values[local_row * dimension + coordinate];
            full_test[[first + local_row, coordinate]] = value;
            input[[coordinate, local_row]] = value;
        }
    }
    let mut output = DynArray::<Item, 2>::from_shape([dimension, rows]);
    operator
        .apply(mode, &input, &mut output)
        .map_err(NativeSamplingError::Operator)?;
    for local_row in 0..rows {
        for coordinate in 0..dimension {
            full_sketch[[first + local_row, coordinate]] = output[[coordinate, local_row]];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use rsrs_core::{
        interpolative_decomposition::IdMethod,
        regularized_least_squares::{
            Regularization, RegularizationMode, RegularizedLeastSquaresMethod,
        },
        sampled_multilevel::{SampledCyclePlan, SampledMultilevelFactorization},
    };
    use std::convert::Infallible;

    struct DenseOperator<Item: RlstScalar> {
        matrix: DynArray<Item, 2>,
    }

    impl<Item: RlstScalar> SampleableOperator<Item> for DenseOperator<Item> {
        type Error = Infallible;

        fn dimension(&self) -> usize {
            self.matrix.shape()[0]
        }

        fn apply(
            &self,
            mode: OperatorMode,
            input: &DynArray<Item, 2>,
            output: &mut DynArray<Item, 2>,
        ) -> Result<(), Self::Error> {
            let n = self.dimension();
            assert_eq!(self.matrix.shape(), [n, n]);
            assert_eq!(input.shape()[0], n);
            assert_eq!(output.shape(), input.shape());
            for column in 0..input.shape()[1] {
                for row in 0..n {
                    let mut value = Item::zero();
                    for inner in 0..n {
                        let coefficient = match mode {
                            OperatorMode::NoTrans => self.matrix[[row, inner]],
                            OperatorMode::Transpose => self.matrix[[inner, row]],
                            OperatorMode::Adjoint => self.matrix[[inner, row]].conj(),
                        };
                        value += coefficient * input[[inner, column]];
                    }
                    output[[row, column]] = value;
                }
            }
            Ok(())
        }
    }

    fn real_operator() -> DenseOperator<f64> {
        let mut matrix = DynArray::<f64, 2>::from_shape([4, 4]);
        for row in 0..4 {
            for column in 0..4 {
                matrix[[row, column]] = (3 * row + 2 * column + 1) as f64 / 7.0;
            }
        }
        DenseOperator { matrix }
    }

    fn complex_operator() -> DenseOperator<c64> {
        let mut matrix = DynArray::<c64, 2>::from_shape([4, 4]);
        for row in 0..4 {
            for column in 0..4 {
                matrix[[row, column]] = c64::new(
                    (3 * row + 2 * column + 1) as f64 / 7.0,
                    (5 * row + column + 2) as f64 / 11.0,
                );
            }
        }
        DenseOperator { matrix }
    }

    fn check_sketch<Item: NativeSampleScalar>(
        operator: &DenseOperator<Item>,
        samples: &NativeSamples<Item>,
        family: TestFamily,
        mode: OperatorMode,
        tolerance: Item::Real,
    ) {
        let (test, sketch) = match family {
            TestFamily::Y => (&samples.block.y_test, &samples.block.y_sketch),
            TestFamily::Z => (
                samples.block.z_test.as_ref().unwrap(),
                samples.block.z_sketch.as_ref().unwrap(),
            ),
        };
        for sample in 0..test.shape()[0] {
            for row in 0..operator.dimension() {
                let mut expected = Item::zero();
                for inner in 0..operator.dimension() {
                    let coefficient = match mode {
                        OperatorMode::NoTrans => operator.matrix[[row, inner]],
                        OperatorMode::Transpose => operator.matrix[[inner, row]],
                        OperatorMode::Adjoint => operator.matrix[[inner, row]].conj(),
                    };
                    expected += coefficient * test[[sample, inner]];
                }
                assert!(RlstScalar::abs(sketch[[sample, row]] - expected) <= tolerance);
            }
        }
    }

    #[test]
    fn real_transpose_sampling_is_correct_and_batch_invariant() {
        let operator = real_operator();
        let first = sample_operator(
            &operator,
            &NativeSamplingConfig::new(7, 3, 42, Some(rsrs_samples::ZMode::Transpose), [1; 32]),
        )
        .unwrap();
        let second = sample_operator(
            &operator,
            &NativeSamplingConfig::new(7, 7, 42, Some(rsrs_samples::ZMode::Transpose), [1; 32]),
        )
        .unwrap();
        check_sketch(
            &operator,
            &first,
            TestFamily::Y,
            OperatorMode::NoTrans,
            1e-13,
        );
        check_sketch(
            &operator,
            &first,
            TestFamily::Z,
            OperatorMode::Transpose,
            1e-13,
        );
        for row in 0..7 {
            for column in 0..4 {
                assert_eq!(
                    first.block.y_test[[row, column]],
                    second.block.y_test[[row, column]]
                );
                assert_eq!(
                    first.block.y_sketch[[row, column]],
                    second.block.y_sketch[[row, column]]
                );
                assert_eq!(
                    first.block.z_test.as_ref().unwrap()[[row, column]],
                    second.block.z_test.as_ref().unwrap()[[row, column]]
                );
                assert_eq!(
                    first.block.z_sketch.as_ref().unwrap()[[row, column]],
                    second.block.z_sketch.as_ref().unwrap()[[row, column]]
                );
            }
        }
    }

    #[test]
    fn complex_transpose_and_adjoint_sampling_are_distinct_and_correct() {
        let operator = complex_operator();
        let transpose = sample_operator(
            &operator,
            &NativeSamplingConfig::new(6, 2, 17, Some(rsrs_samples::ZMode::Transpose), [2; 32]),
        )
        .unwrap();
        let adjoint = sample_operator(
            &operator,
            &NativeSamplingConfig::new(6, 4, 17, Some(rsrs_samples::ZMode::Adjoint), [2; 32]),
        )
        .unwrap();
        check_sketch(
            &operator,
            &transpose,
            TestFamily::Y,
            OperatorMode::NoTrans,
            1e-13,
        );
        check_sketch(
            &operator,
            &transpose,
            TestFamily::Z,
            OperatorMode::Transpose,
            1e-13,
        );
        check_sketch(
            &operator,
            &adjoint,
            TestFamily::Z,
            OperatorMode::Adjoint,
            1e-13,
        );
        assert_relative_eq!(
            transpose.block.y_test[[0, 0]],
            adjoint.block.y_test[[0, 0]],
            epsilon = 0.0
        );
        assert_ne!(
            transpose.block.z_sketch.as_ref().unwrap()[[0, 0]],
            adjoint.block.z_sketch.as_ref().unwrap()[[0, 0]]
        );
    }

    #[test]
    fn y_only_sampling_omits_the_z_family() {
        let samples = sample_operator(
            &real_operator(),
            &NativeSamplingConfig::new(5, 2, 9, None, [0; 32]),
        )
        .unwrap();
        assert!(samples.block.z_test.is_none());
        assert!(samples.block.z_sketch.is_none());
        assert!(samples.metadata.z_test.is_none());
        assert!(samples.metadata.z_mode.is_none());
    }

    #[test]
    fn every_real_distribution_samples_the_operator_correctly() {
        for distribution in [
            TestDistribution::Gaussian,
            TestDistribution::SparseJl,
            TestDistribution::Srht,
        ] {
            let mut configuration =
                NativeSamplingConfig::new(4, 2, 91, Some(rsrs_samples::ZMode::Transpose), [4; 32]);
            configuration.distribution = Some(distribution);
            configuration.sparse_inverse_density = 4;
            let samples = sample_operator(&real_operator(), &configuration).unwrap();
            assert_eq!(samples.metadata.y_test.generator.distribution, distribution);
            check_sketch(
                &real_operator(),
                &samples,
                TestFamily::Y,
                OperatorMode::NoTrans,
                1e-13,
            );
        }
    }

    #[test]
    fn every_complex_distribution_samples_the_operator_correctly() {
        for distribution in [
            TestDistribution::CircularComplexGaussian,
            TestDistribution::ComplexSparseJl,
        ] {
            let mut configuration =
                NativeSamplingConfig::new(4, 3, 92, Some(rsrs_samples::ZMode::Adjoint), [5; 32]);
            configuration.distribution = Some(distribution);
            let samples = sample_operator(&complex_operator(), &configuration).unwrap();
            assert_eq!(samples.metadata.y_test.generator.distribution, distribution);
            check_sketch(
                &complex_operator(),
                &samples,
                TestFamily::Z,
                OperatorMode::Adjoint,
                1e-13,
            );
        }
    }

    #[test]
    fn new_complex_sampling_rejects_real_test_distributions() {
        for distribution in [
            TestDistribution::Gaussian,
            TestDistribution::SparseJl,
            TestDistribution::Srht,
        ] {
            let mut configuration =
                NativeSamplingConfig::new(4, 3, 92, Some(rsrs_samples::ZMode::Adjoint), [5; 32]);
            configuration.distribution = Some(distribution);
            assert!(sample_operator(&complex_operator(), &configuration).is_err());
        }
    }

    #[test]
    fn native_samples_feed_rsrs_without_an_intermediate_cache() {
        let mut matrix = DynArray::<f64, 2>::from_shape([8, 8]);
        for row in 0..8 {
            for column in 0..8 {
                matrix[[row, column]] = if row == column { 8.0 } else { 0.0 }
                    + ((3 * row + 5 * column + 1) % 11) as f64 / 29.0;
            }
        }
        let samples = sample_operator(
            &DenseOperator { matrix },
            &NativeSamplingConfig::new(16, 5, 123, Some(rsrs_samples::ZMode::Transpose), [3; 32]),
        )
        .unwrap();
        let provider = samples.into_provider().unwrap();
        let levels = vec![vec![SampledCyclePlan {
            box_id: 0,
            parent_id: None,
            target_indices: vec![0, 1, 2, 3],
            near_indices: (0..8).collect(),
            rank: 2,
            sample_rows: None,
        }]];
        let factors = SampledMultilevelFactorization::factorize(
            &provider,
            16,
            &levels,
            IdMethod::Rrqr,
            Regularization {
                mode: RegularizationMode::Scaled,
                relative: 1.0e-12,
                absolute_floor: 0.0,
            },
            RegularizedLeastSquaresMethod::Lu,
        )
        .unwrap();
        assert_eq!(factors.cycles().len(), 1);
    }
}
