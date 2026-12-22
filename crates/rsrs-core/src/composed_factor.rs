use crate::{
    diagonal_block::SquareBlock,
    elementary_factor::{
        commit_left_update, commit_right_update, transpose_panel_into, ElementaryFactorSnapshot, FactorMode,
        IndexedLeftUpdate, IndexedRightUpdate,
    },
};
use rlst::{
    base_types::{RlstResult, TransMode},
    dense::array::DynArray,
    Gemm, Lapack, MultInto,
};
use std::collections::HashSet;

/// An indexed elementary factor whose update is retained as `P^-1 R`.
///
/// Keeping `P` factorized avoids explicitly forming its inverse. The global
/// factor is still `I + P_target (P^-1 R) P_source^T`.
pub struct ComposedElementaryFactor<Item: Lapack> {
    dimension: usize,
    source_indices: Vec<usize>,
    target_indices: Vec<usize>,
    pivot: Option<SquareBlock<Item>>,
    rectangular: DynArray<Item, 2>,
}

impl<Item: Lapack + Gemm> ComposedElementaryFactor<Item> {
    /// Serialize the effective update rather than RLST's internal LU layout.
    /// This is numerically equivalent and makes checkpoints independent of
    /// the allocator and LAPACK factor storage.
    pub(crate) fn snapshot(&self) -> Result<ElementaryFactorSnapshot<Item>, String> {
        let solved;
        let update = if self.pivot.is_some() {
            solved = self
                .materialize_update()
                .map_err(|error| error.to_string())?;
            &solved
        } else {
            &self.rectangular
        };
        Ok(ElementaryFactorSnapshot {
            version: 1,
            dimension: self.dimension,
            source_indices: self.source_indices.clone(),
            target_indices: self.target_indices.clone(),
            rows: update.shape()[0],
            columns: update.shape()[1],
            update: update
                .data()
                .expect("owned factor updates are contiguous")
                .to_vec(),
        })
    }

    pub(crate) fn from_snapshot(snapshot: ElementaryFactorSnapshot<Item>) -> Result<Self, String> {
        if snapshot.version != 1 {
            return Err(format!(
                "unsupported composed factor version {}",
                snapshot.version
            ));
        }
        if snapshot.update.len() != snapshot.rows.saturating_mul(snapshot.columns) {
            return Err("composed factor snapshot payload has invalid length".into());
        }
        let update =
            DynArray::from_shape_and_vec([snapshot.rows, snapshot.columns], snapshot.update);
        Self::from_materialized_update(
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
        pivot: SquareBlock<Item>,
        rectangular: DynArray<Item, 2>,
    ) -> Result<Self, String> {
        if pivot.dimension() != target_indices.len() {
            return Err("pivot dimension must equal the target-index count".into());
        }
        if rectangular.shape() != [target_indices.len(), source_indices.len()] {
            return Err("rectangular block shape must be [targets, sources]".into());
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
            pivot: Some(pivot),
            rectangular,
        })
    }

    /// Store only the already-solved rectangular update. This is the
    /// historical LuHybrid representation: the temporary pivot is discarded
    /// after `pivot^-1 * rectangular` has been formed.
    pub fn from_materialized_update(
        dimension: usize,
        source_indices: Vec<usize>,
        target_indices: Vec<usize>,
        update: DynArray<Item, 2>,
    ) -> Result<Self, String> {
        if update.shape() != [target_indices.len(), source_indices.len()] {
            return Err("materialized update shape must be [targets, sources]".into());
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
            pivot: None,
            rectangular: update,
        })
    }

    fn rectangular_left(
        &self,
        input: &mut DynArray<Item, 2>,
        mode: FactorMode,
    ) -> DynArray<Item, 2> {
        let [rows, columns] = self.rectangular.shape();
        let (output_rows, inner, trans) = match mode {
            FactorMode::NoTrans => (rows, columns, TransMode::NoTrans),
            FactorMode::Transpose => (columns, rows, TransMode::Trans),
            FactorMode::Adjoint => (columns, rows, TransMode::ConjTrans),
            FactorMode::Conjugate => (rows, columns, TransMode::NoTrans),
        };
        let [input_rows, rhs] = input.shape();
        assert_eq!(input_rows, inner);
        let output = DynArray::<Item, 2>::from_shape([output_rows, rhs]);
        if output_rows == 0 || inner == 0 || rhs == 0 {
            return output;
        }
        // input is a private gathered panel consumed by this update.
        // conj(A) X = conj(A conj(X)), so no conjugated factor is needed.
        if mode == FactorMode::Conjugate {
            for value in input.data_mut().unwrap() {
                *value = value.conj();
            }
        }
        let mut output = output.mult_into(
            trans,
            TransMode::NoTrans,
            Item::one(),
            self.rectangular.r(),
            input.r(),
            Item::zero(),
        );
        if mode == FactorMode::Conjugate {
            for value in output.data_mut().unwrap() {
                *value = value.conj();
            }
        }
        output
    }

    fn left_update(
        &self,
        local: &mut DynArray<Item, 2>,
        mode: FactorMode,
    ) -> RlstResult<DynArray<Item, 2>> {
        if self.pivot.is_none() {
            return Ok(self.rectangular_left(local, mode));
        }
        let pivot = self.pivot.as_ref().expect("checked above");
        match mode {
            FactorMode::NoTrans => {
                let mut result = self.rectangular_left(local, FactorMode::NoTrans);
                pivot.apply_left_in_place(&mut result, FactorMode::NoTrans, true)?;
                Ok(result)
            }
            FactorMode::Transpose => {
                pivot.apply_left_in_place(local, FactorMode::Transpose, true)?;
                Ok(self.rectangular_left(local, FactorMode::Transpose))
            }
            FactorMode::Adjoint => {
                pivot.apply_left_in_place(local, FactorMode::Adjoint, true)?;
                Ok(self.rectangular_left(local, FactorMode::Adjoint))
            }
            FactorMode::Conjugate => {
                let mut result = self.rectangular_left(local, FactorMode::Conjugate);
                pivot.apply_left_in_place(&mut result, FactorMode::Conjugate, true)?;
                Ok(result)
            }
        }
    }

    fn source_and_destination(&self, mode: FactorMode) -> (&[usize], &[usize]) {
        match mode {
            FactorMode::NoTrans | FactorMode::Conjugate => {
                (&self.source_indices, &self.target_indices)
            }
            FactorMode::Transpose | FactorMode::Adjoint => {
                (&self.target_indices, &self.source_indices)
            }
        }
    }

    pub fn apply_left_in_place(
        &self,
        target: &mut DynArray<Item, 2>,
        mode: FactorMode,
        inverse: bool,
    ) -> RlstResult<()> {
        let update = self.indexed_left_update(target, mode, inverse)?;
        commit_left_update(target, update);
        Ok(())
    }

    pub(crate) fn indexed_left_update(
        &self,
        target: &DynArray<Item, 2>,
        mode: FactorMode,
        inverse: bool,
    ) -> RlstResult<IndexedLeftUpdate<Item>> {
        assert_eq!(target.shape()[0], self.dimension);
        let (source, destination) = self.source_and_destination(mode);
        let mut local = DynArray::<Item, 2>::from_shape([source.len(), target.shape()[1]]);
        for column in 0..target.shape()[1] {
            for (local_row, &global_row) in source.iter().enumerate() {
                local[[local_row, column]] = target[[global_row, column]];
            }
        }

        let delta = self.left_update(&mut local, mode)?;

        let mut delta = delta;
        if inverse {
            for value in delta
                .data_mut()
                .expect("composed update is contiguous")
                .iter_mut()
            {
                *value = -*value;
            }
        }
        Ok(IndexedLeftUpdate {
            indices: destination.to_vec(),
            values: delta,
        })
    }

    pub fn apply_right_in_place(
        &self,
        target: &mut DynArray<Item, 2>,
        mode: FactorMode,
        inverse: bool,
    ) -> RlstResult<()> {
        let update = self.indexed_right_update(target, mode, inverse)?;
        commit_right_update(target, update);
        Ok(())
    }

    pub(crate) fn indexed_right_update(
        &self,
        target: &DynArray<Item, 2>,
        mode: FactorMode,
        inverse: bool,
    ) -> RlstResult<IndexedRightUpdate<Item>> {
        assert_eq!(target.shape()[1], self.dimension);
        let left_mode = match mode {
            FactorMode::NoTrans => FactorMode::Transpose,
            FactorMode::Transpose => FactorMode::NoTrans,
            FactorMode::Adjoint => FactorMode::Conjugate,
            FactorMode::Conjugate => FactorMode::Adjoint,
        };
        let source = self.source_and_destination(left_mode).0;

        // Applying from the right is equivalent to applying the corresponding
        // transposed mode from the left to target^T.  Materialising target^T
        // used to copy all s*N sample entries for every local elimination.
        // Gather only the indexed rows that the left application would read,
        // then scatter only the indexed rows that it changes.  This is the
        // same local update used by historical joint RSRS and makes eliminated
        // ambient DOFs free in all subsequent sample updates.
        let rows = target.shape()[0];
        let mut gathered = DynArray::<Item, 2>::from_shape([rows, source.len()]);
        for (local, &global) in source.iter().enumerate() {
            for row in 0..rows {
                gathered[[row, local]] = target[[row, global]];
            }
        }
        self.indexed_right_update_gathered(&gathered, mode, inverse)
    }

    pub(crate) fn right_source_indices(&self, mode: FactorMode) -> &[usize] {
        let left_mode = match mode {
            FactorMode::NoTrans => FactorMode::Transpose,
            FactorMode::Transpose => FactorMode::NoTrans,
            FactorMode::Adjoint => FactorMode::Conjugate,
            FactorMode::Conjugate => FactorMode::Adjoint,
        };
        self.source_and_destination(left_mode).0
    }

    pub(crate) fn indexed_right_update_gathered(
        &self,
        gathered: &DynArray<Item, 2>,
        mode: FactorMode,
        inverse: bool,
    ) -> RlstResult<IndexedRightUpdate<Item>> {
        let left_mode = match mode {
            FactorMode::NoTrans => FactorMode::Transpose,
            FactorMode::Transpose => FactorMode::NoTrans,
            FactorMode::Adjoint => FactorMode::Conjugate,
            FactorMode::Conjugate => FactorMode::Adjoint,
        };
        let (source, destination) = self.source_and_destination(left_mode);
        assert_eq!(gathered.shape()[1], source.len());
        let rows = gathered.shape()[0];
        // A materialized factor can act on the gathered, column-major panel
        // from the right directly, including the inverse sign in GEMM.
        if self.pivot.is_none() && mode != FactorMode::Conjugate {
            let trans = match mode {
                FactorMode::NoTrans => TransMode::NoTrans,
                FactorMode::Transpose => TransMode::Trans,
                FactorMode::Adjoint => TransMode::ConjTrans,
                FactorMode::Conjugate => unreachable!(),
            };
            let mut values = DynArray::<Item, 2>::from_shape([rows, destination.len()]);
            if rows > 0 && !source.is_empty() && !destination.is_empty() {
                let alpha = if inverse { -Item::one() } else { Item::one() };
                values = values.mult_into(
                    TransMode::NoTrans,
                    trans,
                    alpha,
                    gathered.r(),
                    self.rectangular.r(),
                    Item::zero(),
                );
            }
            return Ok(IndexedRightUpdate {
                indices: destination.to_vec(),
                values,
            });
        }
        // The coupling can be much wider than the pivot. GEMM can transpose
        // the wide panel directly; only the pivot-sized RHS needs packing for GETRS.
        if let Some(pivot) = &self.pivot {
            if matches!(mode, FactorMode::Transpose | FactorMode::NoTrans) {
                let mut values = DynArray::<Item, 2>::from_shape([rows, destination.len()]);
                if rows != 0 && !source.is_empty() && !destination.is_empty() {
                    let alpha = if inverse { -Item::one() } else { Item::one() };
                    if mode == FactorMode::Transpose {
                        let mut solved = DynArray::<Item, 2>::from_shape([destination.len(), rows])
                            .mult_into(TransMode::NoTrans, TransMode::Trans, Item::one(),
                                self.rectangular.r(), gathered.r(), Item::zero());
                        pivot.apply_left_in_place(&mut solved, FactorMode::NoTrans, true)?;
                        transpose_panel_into(&solved, &mut values, inverse);
                    } else {
                        let mut solved = DynArray::<Item, 2>::from_shape([source.len(), rows]);
                        transpose_panel_into(gathered, &mut solved, false);
                        pivot.apply_left_in_place(&mut solved, FactorMode::Transpose, true)?;
                        values = values.mult_into(TransMode::Trans, TransMode::NoTrans, alpha,
                            solved.r(), self.rectangular.r(), Item::zero());
                    }
                }
                return Ok(IndexedRightUpdate { indices: destination.to_vec(), values });
            }
        }
        let mut local = DynArray::<Item, 2>::from_shape([source.len(), rows]);
        transpose_panel_into(gathered, &mut local, false);
        let delta = self.left_update(&mut local, left_mode)?;
        let mut values = DynArray::<Item, 2>::from_shape([rows, destination.len()]);
        transpose_panel_into(&delta, &mut values, inverse);
        Ok(IndexedRightUpdate {
            indices: destination.to_vec(),
            values,
        })
    }

    /// Materialize only the small effective update, primarily for diagnostics.
    pub fn materialize_update(&self) -> RlstResult<DynArray<Item, 2>> {
        let mut update = DynArray::<Item, 2>::from_shape(self.rectangular.shape());
        update.fill_from(&self.rectangular);
        if let Some(pivot) = &self.pivot {
            pivot.apply_left_in_place(&mut update, FactorMode::NoTrans, true)?;
        }
        Ok(update)
    }

    pub(crate) fn storage_bytes(&self) -> u64 {
        let rectangular =
            self.rectangular.shape()[0] * self.rectangular.shape()[1] * std::mem::size_of::<Item>();
        let indices =
            (self.source_indices.len() + self.target_indices.len()) * std::mem::size_of::<usize>();
        (rectangular + indices) as u64 + self.pivot.as_ref().map_or(0, SquareBlock::storage_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elementary_factor::ElementaryFactor;
    use rlst::{base_types::c64, RlstScalar};

    fn copy<Item: RlstScalar>(source: &DynArray<Item, 2>) -> DynArray<Item, 2> {
        let mut result = DynArray::<Item, 2>::from_shape(source.shape());
        result.fill_from(source);
        result
    }

    fn check<Item, Make>(make: Make, tolerance: Item::Real)
    where
        Item: Lapack + Gemm,
        Make: Fn(f64, f64) -> Item,
    {
        let mut pivot = DynArray::<Item, 2>::from_shape([2, 2]);
        pivot[[0, 0]] = make(2.0, 0.2);
        pivot[[0, 1]] = make(-0.4, 0.1);
        pivot[[1, 0]] = make(0.3, -0.5);
        pivot[[1, 1]] = make(1.7, 0.3);
        let mut rectangular = DynArray::<Item, 2>::from_shape([2, 2]);
        rectangular[[0, 0]] = make(0.5, 0.2);
        rectangular[[0, 1]] = make(-0.6, 0.1);
        rectangular[[1, 0]] = make(0.2, -0.7);
        rectangular[[1, 1]] = make(0.8, 0.4);
        let composed = ComposedElementaryFactor::new(
            5,
            vec![0, 3],
            vec![1, 4],
            SquareBlock::lu(&pivot).unwrap(),
            rectangular,
        )
        .unwrap();
        let update = composed.materialize_update().unwrap();
        let materialized = ComposedElementaryFactor::from_materialized_update(
            5,
            vec![0, 3],
            vec![1, 4],
            copy(&update),
        )
        .unwrap();
        let explicit = ElementaryFactor::new(5, vec![0, 3], vec![1, 4], update).unwrap();

        let mut left = DynArray::<Item, 2>::from_shape([5, 3]);
        let mut right = DynArray::<Item, 2>::from_shape([3, 5]);
        for i in 0..5 {
            for j in 0..3 {
                left[[i, j]] = make((i + 2 * j + 1) as f64 / 8.0, (2 * i + j) as f64 / 13.0);
                right[[j, i]] = make((2 * i + j + 2) as f64 / 9.0, (i + 3 * j) as f64 / 17.0);
            }
        }
        for mode in [
            FactorMode::NoTrans,
            FactorMode::Transpose,
            FactorMode::Adjoint,
            FactorMode::Conjugate,
        ] {
            for inverse in [false, true] {
                let mut expected_left = copy(&left);
                explicit.apply_left_in_place(&mut expected_left, mode, inverse);
                let mut actual_left = copy(&left);
                composed
                    .apply_left_in_place(&mut actual_left, mode, inverse)
                    .unwrap();
                let mut materialized_left = copy(&left);
                materialized
                    .apply_left_in_place(&mut materialized_left, mode, inverse)
                    .unwrap();
                for i in 0..5 {
                    for j in 0..3 {
                        assert!(
                            RlstScalar::abs(actual_left[[i, j]] - expected_left[[i, j]])
                                <= tolerance
                        );
                        assert!(
                            RlstScalar::abs(materialized_left[[i, j]] - expected_left[[i, j]])
                                <= tolerance
                        );
                    }
                }

                let mut expected_right = copy(&right);
                explicit.apply_right_in_place(&mut expected_right, mode, inverse);
                let mut actual_right = copy(&right);
                composed
                    .apply_right_in_place(&mut actual_right, mode, inverse)
                    .unwrap();
                let mut materialized_right = copy(&right);
                materialized
                    .apply_right_in_place(&mut materialized_right, mode, inverse)
                    .unwrap();
                for i in 0..3 {
                    for j in 0..5 {
                        assert!(
                            RlstScalar::abs(actual_right[[i, j]] - expected_right[[i, j]])
                                <= tolerance
                        );
                        assert!(
                            RlstScalar::abs(materialized_right[[i, j]] - expected_right[[i, j]])
                                <= tolerance
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn materialized_composed_snapshot_round_trip() {
        let mut pivot = DynArray::<f64, 2>::from_shape([2, 2]);
        pivot[[0, 0]] = 2.0;
        pivot[[0, 1]] = 0.25;
        pivot[[1, 0]] = -0.5;
        pivot[[1, 1]] = 1.5;
        let mut rectangular = DynArray::<f64, 2>::from_shape([2, 1]);
        rectangular[[0, 0]] = 0.4;
        rectangular[[1, 0]] = -0.2;
        let factor = ComposedElementaryFactor::new(
            4,
            vec![0],
            vec![2, 3],
            SquareBlock::lu(&pivot).unwrap(),
            rectangular,
        )
        .unwrap();
        let restored = ComposedElementaryFactor::from_snapshot(factor.snapshot().unwrap()).unwrap();
        let original = factor.materialize_update().unwrap();
        let recovered = restored.materialize_update().unwrap();
        assert_eq!(original.data().unwrap(), recovered.data().unwrap());
    }

    #[test]
    fn real_composed_factor_matches_materialized_update() {
        check::<f64, _>(|real, _| real, 3.0e-12);
    }

    #[test]
    fn complex_composed_factor_matches_materialized_update() {
        check::<c64, _>(c64::new, 4.0e-12);
    }
}
