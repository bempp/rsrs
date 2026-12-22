use rlst::{dense::array::DynArray, RlstScalar};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// A sparse row update computed from an immutable factor-application input.
/// Conflict-free cycles may compute these concurrently and commit them after
/// the whole joint batch has finished reading the input state.
pub(crate) struct IndexedLeftUpdate<Item: RlstScalar> {
    pub(crate) indices: Vec<usize>,
    pub(crate) values: DynArray<Item, 2>,
}

/// Column-oriented counterpart of [`IndexedLeftUpdate`].
pub(crate) struct IndexedRightUpdate<Item: RlstScalar> {
    pub(crate) indices: Vec<usize>,
    pub(crate) values: DynArray<Item, 2>,
}

pub(crate) fn commit_left_update<Item: RlstScalar>(
    target: &mut DynArray<Item, 2>,
    update: IndexedLeftUpdate<Item>,
) {
    for (local_row, global_row) in update.indices.into_iter().enumerate() {
        for column in 0..target.shape()[1] {
            target[[global_row, column]] += update.values[[local_row, column]];
        }
    }
}

pub(crate) fn commit_right_update<Item: RlstScalar>(
    target: &mut DynArray<Item, 2>,
    update: IndexedRightUpdate<Item>,
) {
    let rows = target.shape()[0];
    let target_stride = target.stride()[1];
    let source_stride = update.values.stride()[1];
    let source = update.values.data().expect("owned update panel is contiguous");
    let target = target.data_mut().expect("owned sample panel is contiguous");
    for (local, global) in update.indices.into_iter().enumerate() {
        let dst = &mut target[global * target_stride..global * target_stride + rows];
        let src = &source[local * source_stride..local * source_stride + rows];
        for (dst, src) in dst.iter_mut().zip(src) {
            *dst += *src;
        }
    }
}

/// Copy a transposed panel in cache-sized tiles without a second allocation.
pub(crate) fn transpose_panel_into<Item: RlstScalar>(
    source: &DynArray<Item, 2>,
    target: &mut DynArray<Item, 2>,
    negate: bool,
) {
    let [rows, columns] = source.shape();
    assert_eq!(target.shape(), [columns, rows]);
    let source_stride = source.stride()[1];
    let target_stride = target.stride()[1];
    let input = source.data().expect("owned source panel is contiguous");
    let output = target.data_mut().expect("owned destination panel is contiguous");
    for row_start in (0..rows).step_by(32) {
        for col_start in (0..columns).step_by(32) {
            for row in row_start..(row_start + 32).min(rows) {
                for col in col_start..(col_start + 32).min(columns) {
                    let value = input[col * source_stride + row];
                    output[row * target_stride + col] = if negate { -value } else { value };
                }
            }
        }
    }
}

/// Orientation in which an RSRS elementary factor is applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FactorMode {
    NoTrans,
    Transpose,
    Adjoint,
    Conjugate,
}

/// Multiply a small column-major factor by one or more RHS. The caller can
/// address a dense RHS or supply the source rows of an indexed factor.
pub(crate) fn local_block_product<Item: RlstScalar>(
    block: &DynArray<Item, 2>,
    rhs_columns: usize,
    mode: FactorMode,
    rhs: impl Fn(usize, usize) -> Item,
) -> DynArray<Item, 2> {
    let [m, n] = block.shape();
    let transposed = matches!(mode, FactorMode::Transpose | FactorMode::Adjoint);
    let conjugate = Item::IS_COMPLEX && matches!(mode, FactorMode::Conjugate | FactorMode::Adjoint);
    let (outputs, inputs) = if transposed { (n, m) } else { (m, n) };
    let mut result = DynArray::<Item, 2>::from_shape([outputs, rhs_columns]);
    if outputs == 0 || inputs == 0 || rhs_columns == 0 {
        return result;
    }
    let matrix = block.data().expect("owned factor is contiguous");
    let stride = block.stride()[1];
    let mut gathered = Vec::new();
    for (j, output) in result
        .data_mut()
        .unwrap()
        .chunks_exact_mut(outputs)
        .enumerate()
    {
        if transposed {
            // Each factor column is one dot product. Read the indexed RHS
            // once per local block instead of gathering it for every dot.
            gathered.clear();
            gathered.extend((0..inputs).map(|i| rhs(i, j)));
            for (i, value) in output.iter_mut().enumerate() {
                let col = &matrix[i * stride..i * stride + inputs];
                if conjugate {
                    for (&a, &x) in col.iter().zip(&gathered) {
                        *value += a.conj() * x;
                    }
                } else {
                    for (&a, &x) in col.iter().zip(&gathered) {
                        *value += a * x;
                    }
                }
            }
        } else {
            // Vector lanes carry independent outputs. Each output sums its
            // input terms in the original order, including for complex data.
            for i in 0..inputs {
                let x = rhs(i, j);
                let col = &matrix[i * stride..i * stride + outputs];
                if conjugate {
                    for (y, &a) in output.iter_mut().zip(col) {
                        *y += a.conj() * x;
                    }
                } else {
                    for (y, &a) in output.iter_mut().zip(col) {
                        *y += a * x;
                    }
                }
            }
        }
    }
    result
}

/// Portable representation of an elementary factor.  The matrix payload is
/// row-major and intentionally independent of RLST's allocator/layout.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ElementaryFactorSnapshot<Item> {
    pub(crate) version: u32,
    pub(crate) dimension: usize,
    pub(crate) source_indices: Vec<usize>,
    pub(crate) target_indices: Vec<usize>,
    pub(crate) rows: usize,
    pub(crate) columns: usize,
    pub(crate) update: Vec<Item>,
}

/// An indexed RSRS elimination factor
///
/// ```text
/// E = I + P_target update P_source^T.
/// ```
///
/// Source and target indices must be disjoint. Consequently the embedded
/// update is nilpotent and `E^-1` is obtained exactly by changing `+` to `-`.
#[derive(Debug)]
pub struct ElementaryFactor<Item: RlstScalar> {
    dimension: usize,
    source_indices: Vec<usize>,
    target_indices: Vec<usize>,
    update: DynArray<Item, 2>,
}

impl<Item: RlstScalar> ElementaryFactor<Item> {
    pub(crate) fn snapshot(&self) -> ElementaryFactorSnapshot<Item> {
        ElementaryFactorSnapshot {
            version: 1,
            dimension: self.dimension,
            source_indices: self.source_indices.clone(),
            target_indices: self.target_indices.clone(),
            rows: self.update.shape()[0],
            columns: self.update.shape()[1],
            update: self
                .update
                .data()
                .expect("owned factor updates are contiguous")
                .to_vec(),
        }
    }

    pub(crate) fn from_snapshot(snapshot: ElementaryFactorSnapshot<Item>) -> Result<Self, String> {
        if snapshot.version != 1 {
            return Err(format!(
                "unsupported elementary factor version {}",
                snapshot.version
            ));
        }
        if snapshot.update.len() != snapshot.rows.saturating_mul(snapshot.columns) {
            return Err("elementary factor snapshot payload has invalid length".into());
        }
        let update =
            DynArray::from_shape_and_vec([snapshot.rows, snapshot.columns], snapshot.update);
        Self::new(
            snapshot.dimension,
            snapshot.source_indices,
            snapshot.target_indices,
            update,
        )
    }

    pub fn new(
        dimension: usize,
        source_indices: Vec<usize>,
        target_indices: Vec<usize>,
        update: DynArray<Item, 2>,
    ) -> Result<Self, String> {
        if update.shape() != [target_indices.len(), source_indices.len()] {
            return Err(format!(
                "update shape {:?} does not match target/source sizes [{}, {}]",
                update.shape(),
                target_indices.len(),
                source_indices.len()
            ));
        }
        if source_indices
            .iter()
            .chain(&target_indices)
            .any(|&i| i >= dimension)
        {
            return Err("factor index is outside the ambient dimension".into());
        }
        let source: HashSet<_> = source_indices.iter().copied().collect();
        let target: HashSet<_> = target_indices.iter().copied().collect();
        if source.len() != source_indices.len() || target.len() != target_indices.len() {
            return Err("factor indices must not contain duplicates".into());
        }
        if !source.is_disjoint(&target) {
            return Err("source and target indices must be disjoint".into());
        }
        Ok(Self {
            dimension,
            source_indices,
            target_indices,
            update,
        })
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    pub fn source_indices(&self) -> &[usize] {
        &self.source_indices
    }

    pub fn target_indices(&self) -> &[usize] {
        &self.target_indices
    }

    pub fn update(&self) -> &DynArray<Item, 2> {
        &self.update
    }

    pub(crate) fn storage_bytes(&self) -> u64 {
        ((self.update.shape()[0] * self.update.shape()[1] * std::mem::size_of::<Item>())
            + (self.source_indices.len() + self.target_indices.len())
                * std::mem::size_of::<usize>()) as u64
    }

    /// Apply `op(E)` or `op(E^-1)` from the left to every RHS column.
    pub fn apply_left_in_place(
        &self,
        target: &mut DynArray<Item, 2>,
        mode: FactorMode,
        inverse: bool,
    ) {
        let update = self.left_update(target, mode, inverse);
        commit_left_update(target, update);
    }

    pub(crate) fn left_update(
        &self,
        target: &DynArray<Item, 2>,
        mode: FactorMode,
        inverse: bool,
    ) -> IndexedLeftUpdate<Item> {
        assert_eq!(target.shape()[0], self.dimension);
        let columns = target.shape()[1];
        let (source, destination) = match mode {
            FactorMode::NoTrans | FactorMode::Conjugate => {
                (&self.source_indices, &self.target_indices)
            }
            FactorMode::Transpose | FactorMode::Adjoint => {
                (&self.target_indices, &self.source_indices)
            }
        };
        let mut delta = local_block_product(&self.update, columns, mode, |i, j| {
            target[[source[i], j]]
        });
        if inverse {
            for value in delta
                .data_mut()
                .expect("elementary update is contiguous")
                .iter_mut()
            {
                *value = -*value;
            }
        }
        IndexedLeftUpdate {
            indices: destination.clone(),
            values: delta,
        }
    }

    /// Apply `op(E)` or `op(E^-1)` from the right to every matrix row.
    pub fn apply_right_in_place(
        &self,
        target: &mut DynArray<Item, 2>,
        mode: FactorMode,
        inverse: bool,
    ) {
        let update = self.right_update(target, mode, inverse);
        commit_right_update(target, update);
    }

    pub(crate) fn right_update(
        &self,
        target: &DynArray<Item, 2>,
        mode: FactorMode,
        inverse: bool,
    ) -> IndexedRightUpdate<Item> {
        assert_eq!(target.shape()[1], self.dimension);
        let source = match mode {
            FactorMode::NoTrans | FactorMode::Conjugate => &self.target_indices,
            FactorMode::Transpose | FactorMode::Adjoint => &self.source_indices,
        };
        let rows = target.shape()[0];
        let mut gathered = DynArray::<Item, 2>::from_shape([rows, source.len()]);
        let stride = target.stride()[1];
        let input = target.data().expect("owned input panel is contiguous");
        let output = gathered.data_mut().expect("owned gather panel is contiguous");
        for (local, &global) in source.iter().enumerate() {
            output[local * rows..(local + 1) * rows]
                .copy_from_slice(&input[global * stride..global * stride + rows]);
        }
        self.right_update_gathered(&gathered, mode, inverse)
    }

    pub(crate) fn right_source_indices(&self, mode: FactorMode) -> &[usize] {
        match mode {
            FactorMode::NoTrans | FactorMode::Conjugate => &self.target_indices,
            FactorMode::Transpose | FactorMode::Adjoint => &self.source_indices,
        }
    }

    /// Compute a right-application delta from columns already gathered in the
    /// exact order returned by [`Self::right_source_indices`].
    pub(crate) fn right_update_gathered(
        &self,
        gathered: &DynArray<Item, 2>,
        mode: FactorMode,
        inverse: bool,
    ) -> IndexedRightUpdate<Item> {
        let (source, destination) = match mode {
            FactorMode::NoTrans | FactorMode::Conjugate => {
                (&self.target_indices, &self.source_indices)
            }
            FactorMode::Transpose | FactorMode::Adjoint => {
                (&self.source_indices, &self.target_indices)
            }
        };
        assert_eq!(gathered.shape()[1], source.len());
        let rows = gathered.shape()[0];
        let mut delta = DynArray::<Item, 2>::from_shape([rows, destination.len()]);
        // One column of the gathered window and one output column are
        // contiguous. Accumulate in the same source order as the scalar dot.
        let input = gathered.data().expect("gathered panel is contiguous");
        let output_values = delta.data_mut().expect("delta is contiguous");
        for output in 0..destination.len() {
            let target = &mut output_values[output * rows..(output + 1) * rows];
            for col in 0..source.len() {
                let coefficient = match mode {
                    FactorMode::NoTrans => self.update[[col, output]],
                    FactorMode::Conjugate => self.update[[col, output]].conj(),
                    FactorMode::Transpose => self.update[[output, col]],
                    FactorMode::Adjoint => self.update[[output, col]].conj(),
                };
                for (out, &value) in target.iter_mut().zip(&input[col * rows..(col + 1) * rows]) {
                    *out += value * coefficient;
                }
            }
        }
        if inverse {
            for value in delta
                .data_mut()
                .expect("elementary update is contiguous")
                .iter_mut()
            {
                *value = -*value;
            }
        }
        IndexedRightUpdate {
            indices: destination.clone(),
            values: delta,
        }
    }
}

impl<Item: RlstScalar + rlst::Gemm> ElementaryFactor<Item> {
    /// Use a matrix kernel when a sample update has enough work to amortise
    /// BLAS dispatch. Small factors retain the contiguous accumulation loop.
    pub(crate) fn right_update_gathered_blas(
        &self,
        gathered: &DynArray<Item, 2>,
        mode: FactorMode,
        inverse: bool,
    ) -> IndexedRightUpdate<Item> {
        use rlst::{base_types::TransMode, MultInto};
        let source = self.right_source_indices(mode);
        assert_eq!(gathered.shape()[1], source.len());
        let rows = gathered.shape()[0];
        let (destination, trans) = match mode {
            FactorMode::NoTrans => (&self.source_indices, TransMode::NoTrans),
            FactorMode::Transpose => (&self.target_indices, TransMode::Trans),
            FactorMode::Adjoint => (&self.target_indices, TransMode::ConjTrans),
            FactorMode::Conjugate => return self.right_update_gathered(gathered, mode, inverse),
        };
        let work = rows.saturating_mul(source.len()).saturating_mul(destination.len());
        if work < 262_144 {
            return self.right_update_gathered(gathered, mode, inverse);
        }
        let alpha = if inverse { -Item::one() } else { Item::one() };
        let values = DynArray::<Item, 2>::from_shape([rows, destination.len()]).mult_into(
            TransMode::NoTrans, trans, alpha, gathered.r(), self.update.r(), Item::zero(),
        );
        IndexedRightUpdate { indices: destination.clone(), values }
    }
}

/// A mathematical product of elementary factors in stored order:
/// `factors[0] * factors[1] * ... * factors[n-1]`.
#[derive(Debug)]
pub struct FactorSequence<Item: RlstScalar> {
    dimension: usize,
    factors: Vec<ElementaryFactor<Item>>,
}

impl<Item: RlstScalar> FactorSequence<Item> {
    pub fn new(dimension: usize, factors: Vec<ElementaryFactor<Item>>) -> Result<Self, String> {
        if factors.iter().any(|factor| factor.dimension() != dimension) {
            return Err("all factors must have the sequence dimension".into());
        }
        Ok(Self { dimension, factors })
    }

    pub fn factors(&self) -> &[ElementaryFactor<Item>] {
        &self.factors
    }

    pub fn apply_left_in_place(
        &self,
        target: &mut DynArray<Item, 2>,
        mode: FactorMode,
        inverse: bool,
    ) {
        assert_eq!(target.shape()[0], self.dimension);
        // Left multiplication applies the rightmost mathematical factor first.
        // Transposition and inversion each reverse the product order.
        let forward = matches!(mode, FactorMode::Transpose | FactorMode::Adjoint) ^ inverse;
        if forward {
            for factor in &self.factors {
                factor.apply_left_in_place(target, mode, inverse);
            }
        } else {
            for factor in self.factors.iter().rev() {
                factor.apply_left_in_place(target, mode, inverse);
            }
        }
    }

    pub fn apply_right_in_place(
        &self,
        target: &mut DynArray<Item, 2>,
        mode: FactorMode,
        inverse: bool,
    ) {
        assert_eq!(target.shape()[1], self.dimension);
        // Right multiplication applies the leftmost mathematical factor first.
        let forward = !(matches!(mode, FactorMode::Transpose | FactorMode::Adjoint) ^ inverse);
        if forward {
            for factor in &self.factors {
                factor.apply_right_in_place(target, mode, inverse);
            }
        } else {
            for factor in self.factors.iter().rev() {
                factor.apply_right_in_place(target, mode, inverse);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlst::base_types::c64;

    #[test]
    fn blas_sample_updates_preserve_complex_modes_and_inverse_sign() {
        let rank = 36;
        let width = 64;
        let rows = 128;
        let update = DynArray::<c64, 2>::from_shape_and_vec([rank, width],
            (0..rank * width).map(|i| c64::new((i % 37) as f64 / 37.0, (i % 19) as f64 / 19.0)).collect());
        let factor = ElementaryFactor::new(rank + width, (rank..rank + width).collect(),
            (0..rank).collect(), update).unwrap();
        for mode in [FactorMode::NoTrans, FactorMode::Transpose, FactorMode::Adjoint, FactorMode::Conjugate] {
            let cols = factor.right_source_indices(mode).len();
            let input = DynArray::<c64, 2>::from_shape_and_vec([rows, cols],
                (0..rows * cols).map(|i| c64::new((i % 11) as f64 / 11.0, -(i as f64) / 500.0)).collect());
            for inverse in [false, true] {
                let expected = factor.right_update_gathered(&input, mode, inverse);
                let actual = factor.right_update_gathered_blas(&input, mode, inverse);
                assert_eq!(actual.indices, expected.indices);
                for (&a, &b) in actual.values.data().unwrap().iter().zip(expected.values.data().unwrap()) {
                    assert!((a - b).abs() < 2.0e-12 * b.abs().max(1.0));
                }
            }
        }
    }

    /// Run separately from correctness tests on an otherwise idle machine.
    #[test]
    #[ignore = "native update kernel timing"]
    fn benchmark_rectangular_update_kernels() {
        use rlst::{base_types::TransMode, MultInto};
        use std::{hint::black_box, time::Instant};

        macro_rules! compare {
            ($scalar:ty, $make:expr, $label:expr) => {{
                let make = $make;
                for (rows, rank, width) in [(336, 8, 32), (918, 36, 128),
                                             (918, 72, 256), (3838, 64, 256)] {
                    let input = DynArray::<$scalar, 2>::from_shape_and_vec(
                        [rows, rank], (0..rows * rank).map(make).collect(),
                    );
                    let coefficients = DynArray::<$scalar, 2>::from_shape_and_vec(
                        [rank, width], (0..rank * width).map(make).collect(),
                    );
                    let factor = ElementaryFactor::new(rank + width, (rank..rank + width).collect(),
                        (0..rank).collect(), coefficients).unwrap();
                    let loop_product = || factor.right_update_gathered(&input, FactorMode::NoTrans, false).values;
                    let gemm_product = || DynArray::<$scalar, 2>::from_shape([rows, width])
                        .mult_into(TransMode::NoTrans, TransMode::NoTrans,
                            <$scalar as num::One>::one(), input.r(), factor.update().r(),
                            <$scalar as num::Zero>::zero());
                    let reference = gemm_product();
                    let actual = loop_product();
                    let mut error = 0.0f64;
                    let mut scale = 0.0f64;
                    for (&a, &b) in actual.data().unwrap().iter().zip(reference.data().unwrap()) {
                        error += (a - b).abs().powi(2);
                        scale += b.abs().powi(2);
                    }
                    let relative = (error / scale.max(f64::MIN_POSITIVE)).sqrt();
                    assert!(relative < 1.0e-12);
                    let mut timings = [Vec::new(), Vec::new()];
                    for repetition in 0..11 {
                        for method in [repetition % 2, (repetition + 1) % 2] {
                            let started = Instant::now();
                            let result = if method == 0 { loop_product() } else { gemm_product() };
                            black_box(result);
                            timings[method].push(started.elapsed().as_secs_f64());
                        }
                    }
                    for values in &mut timings { values.sort_by(f64::total_cmp); }
                    println!("scalar={} rows={rows} rank={rank} width={width} loop_seconds={} gemm_seconds={} relative_error={relative}",
                        $label, timings[0][5], timings[1][5]);
                }
            }};
        }
        compare!(f64, |i: usize| ((i * 17 + 11) % 101) as f64 / 101.0 - 0.5, "f64");
        compare!(c64, |i: usize| c64::new(((i * 17 + 11) % 101) as f64 / 101.0 - 0.5,
            ((i * 29 + 7) % 97) as f64 / 97.0 - 0.5), "c64");
    }

    #[test]
    fn elementary_factor_snapshot_round_trip() {
        let mut update = DynArray::<f64, 2>::from_shape([2, 1]);
        update[[0, 0]] = 0.25;
        update[[1, 0]] = -0.5;
        let factor = ElementaryFactor::new(4, vec![0], vec![2, 3], update).unwrap();
        let restored = ElementaryFactor::from_snapshot(factor.snapshot()).unwrap();
        assert_eq!(restored.dimension(), factor.dimension());
        assert_eq!(restored.source_indices(), factor.source_indices());
        assert_eq!(restored.target_indices(), factor.target_indices());
        assert_eq!(
            restored.update().data().unwrap(),
            factor.update().data().unwrap()
        );
    }

    fn dense_factor<Item: RlstScalar>(
        factor: &ElementaryFactor<Item>,
        mode: FactorMode,
        inverse: bool,
    ) -> DynArray<Item, 2> {
        let n = factor.dimension();
        let mut dense = DynArray::<Item, 2>::from_shape([n, n]);
        for index in 0..n {
            dense[[index, index]] = Item::one();
        }
        let sign = if inverse { -Item::one() } else { Item::one() };
        for row in 0..factor.target_indices.len() {
            for column in 0..factor.source_indices.len() {
                let (i, j, value) = match mode {
                    FactorMode::NoTrans => (
                        factor.target_indices[row],
                        factor.source_indices[column],
                        factor.update[[row, column]],
                    ),
                    FactorMode::Conjugate => (
                        factor.target_indices[row],
                        factor.source_indices[column],
                        factor.update[[row, column]].conj(),
                    ),
                    FactorMode::Transpose => (
                        factor.source_indices[column],
                        factor.target_indices[row],
                        factor.update[[row, column]],
                    ),
                    FactorMode::Adjoint => (
                        factor.source_indices[column],
                        factor.target_indices[row],
                        factor.update[[row, column]].conj(),
                    ),
                };
                dense[[i, j]] += sign * value;
            }
        }
        dense
    }

    fn multiply<Item: RlstScalar>(
        left: &DynArray<Item, 2>,
        right: &DynArray<Item, 2>,
    ) -> DynArray<Item, 2> {
        assert_eq!(left.shape()[1], right.shape()[0]);
        let mut result = DynArray::<Item, 2>::from_shape([left.shape()[0], right.shape()[1]]);
        for i in 0..left.shape()[0] {
            for j in 0..right.shape()[1] {
                let mut value = Item::zero();
                for k in 0..left.shape()[1] {
                    value += left[[i, k]] * right[[k, j]];
                }
                result[[i, j]] = value;
            }
        }
        result
    }

    fn copy_array<Item: RlstScalar>(source: &DynArray<Item, 2>) -> DynArray<Item, 2> {
        let mut result = DynArray::<Item, 2>::from_shape(source.shape());
        for i in 0..source.shape()[0] {
            for j in 0..source.shape()[1] {
                result[[i, j]] = source[[i, j]];
            }
        }
        result
    }

    fn check<Item, Make>(make: Make, tolerance: Item::Real)
    where
        Item: RlstScalar,
        Make: Fn(f64, f64) -> Item,
    {
        let mut update = DynArray::<Item, 2>::from_shape([2, 2]);
        update[[0, 0]] = make(0.3, 0.2);
        update[[0, 1]] = make(-0.7, 0.1);
        update[[1, 0]] = make(0.4, -0.6);
        update[[1, 1]] = make(0.2, 0.5);
        let factor = ElementaryFactor::new(5, vec![0, 3], vec![1, 4], update).unwrap();

        let mut rhs = DynArray::<Item, 2>::from_shape([5, 3]);
        for i in 0..5 {
            for j in 0..3 {
                rhs[[i, j]] = make((i * 3 + j + 1) as f64 / 7.0, (i + 2 * j) as f64 / 11.0);
            }
        }
        let mut left_input = DynArray::<Item, 2>::from_shape([3, 5]);
        for i in 0..3 {
            for j in 0..5 {
                left_input[[i, j]] = make((i * 5 + j + 2) as f64 / 9.0, (2 * i + j) as f64 / 13.0);
            }
        }

        for mode in [
            FactorMode::NoTrans,
            FactorMode::Transpose,
            FactorMode::Adjoint,
            FactorMode::Conjugate,
        ] {
            for inverse in [false, true] {
                let dense = dense_factor(&factor, mode, inverse);

                let expected_left = multiply(&dense, &rhs);
                let mut actual_left = copy_array(&rhs);
                factor.apply_left_in_place(&mut actual_left, mode, inverse);
                for i in 0..actual_left.shape()[0] {
                    for j in 0..actual_left.shape()[1] {
                        assert!(
                            RlstScalar::abs(actual_left[[i, j]] - expected_left[[i, j]])
                                <= tolerance
                        );
                    }
                }

                let expected_right = multiply(&left_input, &dense);
                let mut actual_right = copy_array(&left_input);
                factor.apply_right_in_place(&mut actual_right, mode, inverse);
                for i in 0..actual_right.shape()[0] {
                    for j in 0..actual_right.shape()[1] {
                        assert!(
                            RlstScalar::abs(actual_right[[i, j]] - expected_right[[i, j]])
                                <= tolerance
                        );
                    }
                }
            }
        }

        let mut restored = copy_array(&rhs);
        factor.apply_left_in_place(&mut restored, FactorMode::Adjoint, false);
        factor.apply_left_in_place(&mut restored, FactorMode::Adjoint, true);
        for i in 0..restored.shape()[0] {
            for j in 0..restored.shape()[1] {
                assert!(RlstScalar::abs(restored[[i, j]] - rhs[[i, j]]) <= tolerance);
            }
        }
    }

    fn check_sequence<Item, Make>(make: Make, tolerance: Item::Real)
    where
        Item: RlstScalar,
        Make: Fn(f64, f64) -> Item,
    {
        let mut update_0 = DynArray::<Item, 2>::from_shape([1, 2]);
        update_0[[0, 0]] = make(0.3, 0.2);
        update_0[[0, 1]] = make(-0.4, 0.1);
        let mut update_1 = DynArray::<Item, 2>::from_shape([2, 1]);
        update_1[[0, 0]] = make(0.2, -0.5);
        update_1[[1, 0]] = make(0.6, 0.3);
        let factor_0 = ElementaryFactor::new(5, vec![0, 2], vec![1], update_0).unwrap();
        let factor_1 = ElementaryFactor::new(5, vec![1], vec![3, 4], update_1).unwrap();

        // Build the untransformed product independently as E0 E1.
        let dense_0 = dense_factor(&factor_0, FactorMode::NoTrans, false);
        let dense_1 = dense_factor(&factor_1, FactorMode::NoTrans, false);
        let product = multiply(&dense_0, &dense_1);
        let sequence = FactorSequence::new(5, vec![factor_0, factor_1]).unwrap();

        let mut rhs = DynArray::<Item, 2>::from_shape([5, 2]);
        let mut lhs = DynArray::<Item, 2>::from_shape([2, 5]);
        for i in 0..5 {
            for j in 0..2 {
                rhs[[i, j]] = make((i + 2 * j + 1) as f64 / 8.0, (2 * i + j) as f64 / 17.0);
                lhs[[j, i]] = make((2 * i + j + 2) as f64 / 10.0, (i + 3 * j) as f64 / 19.0);
            }
        }

        let expected_left = multiply(&product, &rhs);
        let mut actual_left = copy_array(&rhs);
        sequence.apply_left_in_place(&mut actual_left, FactorMode::NoTrans, false);
        let expected_right = multiply(&lhs, &product);
        let mut actual_right = copy_array(&lhs);
        sequence.apply_right_in_place(&mut actual_right, FactorMode::NoTrans, false);
        for i in 0..5 {
            for j in 0..2 {
                assert!(RlstScalar::abs(actual_left[[i, j]] - expected_left[[i, j]]) <= tolerance);
                assert!(
                    RlstScalar::abs(actual_right[[j, i]] - expected_right[[j, i]]) <= tolerance
                );
            }
        }

        for mode in [
            FactorMode::NoTrans,
            FactorMode::Transpose,
            FactorMode::Adjoint,
            FactorMode::Conjugate,
        ] {
            let mut restored = copy_array(&rhs);
            sequence.apply_left_in_place(&mut restored, mode, false);
            sequence.apply_left_in_place(&mut restored, mode, true);
            for i in 0..5 {
                for j in 0..2 {
                    assert!(RlstScalar::abs(restored[[i, j]] - rhs[[i, j]]) <= tolerance);
                }
            }
        }
    }

    #[test]
    fn real_factor_matches_dense_reference() {
        check::<f64, _>(|re, _| re, 2.0e-13);
    }

    #[test]
    fn complex_factor_matches_dense_reference() {
        check::<c64, _>(c64::new, 2.0e-13);
    }

    #[test]
    fn real_sequence_preserves_product_order() {
        check_sequence::<f64, _>(|re, _| re, 2.0e-13);
    }

    #[test]
    fn complex_sequence_preserves_product_order() {
        check_sequence::<c64, _>(c64::new, 2.0e-13);
    }

    #[test]
    fn rejects_overlapping_indices() {
        let update = DynArray::<f64, 2>::from_shape([1, 1]);
        assert!(ElementaryFactor::new(3, vec![1], vec![1], update).is_err());
    }
}
