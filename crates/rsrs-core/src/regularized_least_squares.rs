use num::{Float, One, Zero};
use rlst::{
    base_types::{RlstResult, TransMode, UpLo},
    dense::{
        array::DynArray,
        linalg::lapack::{
            cholesky::CholeskyDecomposition, interpolative_decomposition::MatrixId,
            lu::LuDecomposition,
        },
    },
    Gemm, HermitianRankK, MultIntoResize, SingularValueDecomposition,
};
use serde::{Deserialize, Serialize};

/// Solver for the regularized normal equations used in block extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegularizedLeastSquaresMethod {
    /// Historical `LuLstSq`: pivoted LU applied to the normal equations.
    Lu,
    Cholesky,
    /// Direct pseudoinverse of the original rectangular matrix. This does not
    /// square its condition number and uses `regularization.relative` as the
    /// relative singular-value cutoff.
    Svd,
}

/// Interpretation of the relative regularization parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegularizationMode {
    /// Add no diagonal regularization. This is an intentional user choice;
    /// factorization may fail when the normal matrix is singular.
    None,
    /// Scaled regularization: `relative * scale`, with an `eps * n * scale` floor.
    Scaled,
    /// Historical scaling: `max(eps, relative^2) * scale`.
    Historical,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Regularization<Real> {
    pub mode: RegularizationMode,
    /// Scale relative to the largest diagonal entry of `A^H A`.
    /// In historical mode this is the old least-squares tolerance and is
    /// squared before it is applied.
    pub relative: Real,
    /// Absolute lower bound supplied by the user.
    pub absolute_floor: Real,
}

impl<Real: Zero> Regularization<Real> {
    pub fn none() -> Self {
        Self {
            mode: RegularizationMode::None,
            relative: Real::zero(),
            absolute_floor: Real::zero(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegularizedLeastSquaresReport<Real> {
    pub requested_relative: Real,
    pub requested_absolute_floor: Real,
    pub numerical_floor: Real,
    pub effective_regularization: Real,
    pub normal_diagonal_scale: Real,
}

/// Reusable temporary storage for the normal-equation least-squares path.
///
/// Keeping one instance per Rayon worker mirrors historical RSRS and avoids
/// repeatedly allocating the two largest dense work arrays for every box.
pub struct RegularizedLeastSquaresWorkspace<Item: MatrixId + Gemm> {
    normal: DynArray<Item, 2>,
    projected_rhs: DynArray<Item, 2>,
    product: DynArray<Item, 2>,
    /// Reusable gathered panels owned by the same Rayon worker as the
    /// least-squares workspace. Sampled ID and near extraction need two
    /// gathered inputs concurrently, then no longer need either once the
    /// solve/projection has completed.
    panel_a: DynArray<Item, 2>,
    panel_b: DynArray<Item, 2>,
    /// Candidate panel handed between sampled ID calls. Unlike the two local
    /// extraction panels, this is checked out for the complete ID and returned
    /// immediately after the decomposition has retained its permutation and
    /// interpolation matrix.
    candidate: DynArray<Item, 2>,
    pub(crate) last_nullification_seconds: f64,
    pub(crate) last_id_seconds: f64,
    pub(crate) last_block_extraction_seconds: f64,
    last_report: Option<RegularizedLeastSquaresReport<Item::Real>>,
}

impl<Item: MatrixId + Gemm> Default for RegularizedLeastSquaresWorkspace<Item> {
    fn default() -> Self {
        Self {
            normal: DynArray::from_shape([0, 0]),
            projected_rhs: DynArray::from_shape([0, 0]),
            product: DynArray::from_shape([0, 0]),
            panel_a: DynArray::from_shape([0, 0]),
            panel_b: DynArray::from_shape([0, 0]),
            candidate: DynArray::from_shape([0, 0]),
            last_nullification_seconds: 0.0,
            last_id_seconds: 0.0,
            last_block_extraction_seconds: 0.0,
            last_report: None,
        }
    }
}

impl<Item: MatrixId + Gemm> RegularizedLeastSquaresWorkspace<Item> {
    fn take_resized_panel(storage: &mut DynArray<Item, 2>, shape: [usize; 2]) -> DynArray<Item, 2> {
        let mut panel = std::mem::replace(storage, DynArray::from_shape([0, 0]));
        panel.resize_in_place(shape);
        panel
    }

    /// Check out the first gathered-panel buffer. It must be returned with
    /// [`Self::recycle_panel_a`] after the operation using it has completed.
    pub(crate) fn take_panel_a(&mut self, shape: [usize; 2]) -> DynArray<Item, 2> {
        Self::take_resized_panel(&mut self.panel_a, shape)
    }

    pub(crate) fn recycle_panel_a(&mut self, panel: DynArray<Item, 2>) {
        self.panel_a = panel;
    }

    /// Check out the second gathered-panel buffer. Keeping two buffers avoids
    /// an allocation for both A and B in each local least-squares problem.
    pub(crate) fn take_panel_b(&mut self, shape: [usize; 2]) -> DynArray<Item, 2> {
        Self::take_resized_panel(&mut self.panel_b, shape)
    }

    pub(crate) fn recycle_panel_b(&mut self, panel: DynArray<Item, 2>) {
        self.panel_b = panel;
    }

    pub(crate) fn take_candidate(&mut self, shape: [usize; 2]) -> DynArray<Item, 2> {
        Self::take_resized_panel(&mut self.candidate, shape)
    }

    pub(crate) fn recycle_candidate(&mut self, candidate: DynArray<Item, 2>) {
        self.candidate = candidate;
    }

    /// Compute `left * right` into worker-local reusable storage.
    pub fn product(
        &mut self,
        left: &DynArray<Item, 2>,
        right: &DynArray<Item, 2>,
    ) -> &DynArray<Item, 2> {
        self.product = std::mem::replace(&mut self.product, DynArray::from_shape([0, 0]))
            .mult_into_resize(
                TransMode::NoTrans,
                TransMode::NoTrans,
                Item::one(),
                left.r(),
                right.r(),
                Item::zero(),
            );
        &self.product
    }
}

/// Solve `(A^H A + lambda I) X = A^H B`.
///
/// `lambda` follows the selected policy. In particular, [`RegularizationMode::None`]
/// leaves the normal equations completely unregularized.
pub fn solve_regularized_least_squares<Item>(
    a: &DynArray<Item, 2>,
    rhs: &DynArray<Item, 2>,
    regularization: Regularization<Item::Real>,
    method: RegularizedLeastSquaresMethod,
) -> RlstResult<(DynArray<Item, 2>, RegularizedLeastSquaresReport<Item::Real>)>
where
    Item: MatrixId + Gemm + HermitianRankK,
    Item::Real: Into<Item>,
{
    solve_regularized_least_squares_with_workspace(
        a,
        rhs,
        regularization,
        method,
        &mut RegularizedLeastSquaresWorkspace::default(),
    )
}

/// Workspace-reusing variant of [`solve_regularized_least_squares`].
pub fn solve_regularized_least_squares_with_workspace<Item>(
    a: &DynArray<Item, 2>,
    rhs: &DynArray<Item, 2>,
    regularization: Regularization<Item::Real>,
    method: RegularizedLeastSquaresMethod,
    workspace: &mut RegularizedLeastSquaresWorkspace<Item>,
) -> RlstResult<(DynArray<Item, 2>, RegularizedLeastSquaresReport<Item::Real>)>
where
    Item: MatrixId + Gemm + HermitianRankK,
    Item::Real: Into<Item>,
{
    solve_regularized_least_squares_into_workspace(a, rhs, regularization, method, workspace)?;
    Ok((
        DynArray::new_from(&workspace.projected_rhs),
        workspace
            .last_report
            .expect("a successful least-squares solve stores a report"),
    ))
}

/// Apply the regularized least-squares projection
/// `rhs <- rhs - A (A^H A + lambda I)^{-1} A^H rhs` in place.
///
/// Unlike the coefficient-returning interface, this path retains the solved
/// coefficients in worker-local storage and accumulates directly into the RHS.
pub fn project_regularized_least_squares_with_workspace<Item>(
    a: &DynArray<Item, 2>,
    rhs: &mut DynArray<Item, 2>,
    regularization: Regularization<Item::Real>,
    method: RegularizedLeastSquaresMethod,
    workspace: &mut RegularizedLeastSquaresWorkspace<Item>,
) -> RlstResult<RegularizedLeastSquaresReport<Item::Real>>
where
    Item: MatrixId + Gemm + HermitianRankK,
    Item::Real: Into<Item>,
{
    solve_regularized_least_squares_into_workspace(a, rhs, regularization, method, workspace)?;
    subtract_projection(a, &workspace.projected_rhs, rhs, 0);
    Ok(workspace
        .last_report
        .expect("a successful least-squares projection stores a report"))
}

/// Apply the same projection as
/// [`project_regularized_least_squares_with_workspace`] to a contiguous row
/// range of a column-major owned matrix. This lets nonsymmetric sampled ID
/// nullify the Y and Z halves of its final concatenated candidate directly,
/// without materializing either half as an independent dense array.
#[allow(clippy::too_many_arguments)]
pub(crate) fn project_regularized_least_squares_row_block_with_workspace<Item>(
    a: &DynArray<Item, 2>,
    rhs: &mut DynArray<Item, 2>,
    first_row: usize,
    rows: usize,
    regularization: Regularization<Item::Real>,
    method: RegularizedLeastSquaresMethod,
    workspace: &mut RegularizedLeastSquaresWorkspace<Item>,
) -> RlstResult<RegularizedLeastSquaresReport<Item::Real>>
where
    Item: MatrixId + Gemm + HermitianRankK,
    Item::Real: Into<Item>,
{
    assert_eq!(a.shape()[0], rows, "A and RHS row counts must agree");
    assert!(first_row.saturating_add(rows) <= rhs.shape()[0]);

    // The pseudoinverse interface currently consumes an owned RHS. Keep the
    // uncommon SVD projection correct while LU/Cholesky use the allocation-
    // free strided path below.
    if method == RegularizedLeastSquaresMethod::Svd {
        let mut block = workspace.take_panel_b([rows, rhs.shape()[1]]);
        for column in 0..rhs.shape()[1] {
            for row in 0..rows {
                block[[row, column]] = rhs[[first_row + row, column]];
            }
        }
        let result = project_regularized_least_squares_with_workspace(
            a,
            &mut block,
            regularization,
            method,
            workspace,
        );
        if result.is_ok() {
            for column in 0..rhs.shape()[1] {
                for row in 0..rows {
                    rhs[[first_row + row, column]] = block[[row, column]];
                }
            }
        }
        workspace.recycle_panel_b(block);
        return result;
    }

    let columns = a.shape()[1];
    let rhs_columns = rhs.shape()[1];
    workspace
        .projected_rhs
        .resize_in_place([columns, rhs_columns]);
    let [a_row_stride, a_leading_dimension] = a.stride();
    let [rhs_row_stride, rhs_leading_dimension] = rhs.stride();
    let [out_row_stride, out_leading_dimension] = workspace.projected_rhs.stride();
    assert_eq!([a_row_stride, rhs_row_stride, out_row_stride], [1; 3]);
    let rhs_span = if rhs_columns == 0 {
        0
    } else {
        (rhs_columns - 1) * rhs_leading_dimension + rows
    };
    Item::gemm(
        TransMode::ConjTrans,
        TransMode::NoTrans,
        columns,
        rhs_columns,
        rows,
        Item::one(),
        a.data().expect("owned arrays have contiguous storage"),
        a_row_stride,
        a_leading_dimension,
        &rhs.data().expect("owned arrays have contiguous storage")[first_row..first_row + rhs_span],
        rhs_row_stride,
        rhs_leading_dimension,
        Item::zero(),
        workspace
            .projected_rhs
            .data_mut()
            .expect("owned arrays have contiguous storage"),
        out_row_stride,
        out_leading_dimension,
    );
    solve_normal_equations_with_projected_rhs(a, regularization, method, workspace)?;
    subtract_projection(a, &workspace.projected_rhs, rhs, first_row);
    Ok(workspace
        .last_report
        .expect("a successful least-squares projection stores a report"))
}

/// Accumulate the residual in the SIMD BLAS kernel. A row window retains the
/// parent RHS leading dimension between columns.
fn subtract_projection<Item: MatrixId + Gemm>(
    a: &DynArray<Item, 2>,
    coefficients: &DynArray<Item, 2>,
    rhs: &mut DynArray<Item, 2>,
    first_row: usize,
) {
    let [rows, inner] = a.shape();
    let cols = rhs.shape()[1];
    assert_eq!(coefficients.shape(), [inner, cols]);
    assert!(first_row <= rhs.shape()[0] && rows <= rhs.shape()[0] - first_row);
    if rows == 0 || cols == 0 || inner == 0 {
        return;
    }
    let [sa, lda] = a.stride();
    let [sb, ldb] = coefficients.stride();
    let [sc, ldc] = rhs.stride();
    assert_eq!([sa, sb, sc], [1; 3]);
    let span = (cols - 1) * ldc + rows;
    Item::gemm(
        TransMode::NoTrans, TransMode::NoTrans, rows, cols, inner, -Item::one(),
        a.data().unwrap(), sa, lda, coefficients.data().unwrap(), sb, ldb,
        Item::one(), &mut rhs.data_mut().unwrap()[first_row..first_row + span], sc, ldc,
    );
}

fn solve_regularized_least_squares_into_workspace<Item>(
    a: &DynArray<Item, 2>,
    rhs: &DynArray<Item, 2>,
    regularization: Regularization<Item::Real>,
    method: RegularizedLeastSquaresMethod,
    workspace: &mut RegularizedLeastSquaresWorkspace<Item>,
) -> RlstResult<()>
where
    Item: MatrixId + Gemm + HermitianRankK,
    Item::Real: Into<Item>,
{
    let [rows, columns] = a.shape();
    assert_eq!(rhs.shape()[0], rows, "A and RHS row counts must agree");

    // The direct SVD path acts on A itself. Building A^H A and A^H rhs first
    // would square the work and allocate a normal matrix that is never used.
    if method == RegularizedLeastSquaresMethod::Svd {
        let diagonal_scale = maximum_column_squared_norm(a);
        let (numerical_floor, effective) =
            regularization_values(diagonal_scale, columns, regularization);
        let tolerance = regularization.relative.max(Item::Real::epsilon());
        workspace.projected_rhs = a.pseudo_inverse(None, Some(tolerance))?.apply(rhs);
        workspace.last_report = Some(RegularizedLeastSquaresReport {
            requested_relative: regularization.relative,
            requested_absolute_floor: regularization.absolute_floor,
            numerical_floor,
            effective_regularization: effective,
            normal_diagonal_scale: diagonal_scale,
        });
        return Ok(());
    }

    workspace.projected_rhs =
        std::mem::replace(&mut workspace.projected_rhs, DynArray::from_shape([0, 0]))
            .mult_into_resize(
                TransMode::ConjTrans,
                TransMode::NoTrans,
                Item::one(),
                a.r(),
                rhs.r(),
                Item::zero(),
            );
    solve_normal_equations_with_projected_rhs(a, regularization, method, workspace)
}

fn solve_normal_equations_with_projected_rhs<Item>(
    a: &DynArray<Item, 2>,
    regularization: Regularization<Item::Real>,
    method: RegularizedLeastSquaresMethod,
    workspace: &mut RegularizedLeastSquaresWorkspace<Item>,
) -> RlstResult<()>
where
    Item: MatrixId + Gemm + HermitianRankK,
    Item::Real: Into<Item>,
{
    let [rows, columns] = a.shape();
    debug_assert_ne!(method, RegularizedLeastSquaresMethod::Svd);
    workspace.normal.resize_in_place([columns, columns]);
    // Preserve an experimental ablation for matched-layout benchmarks.
    // Read once per process; production calls do not repeatedly query the environment.
    static CHOLESKY_GRAM: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    let (lower, _discard) = if method == RegularizedLeastSquaresMethod::Cholesky {
        *CHOLESKY_GRAM.get_or_init(|| match std::env::var("RSRS_EXPERIMENT_CHOLESKY_GRAM").as_deref() {
            Ok("upper-preserve") => (false, false),
            Ok("lower-preserve") => (true, false),
            Ok("lower-discard") | Err(_) => (true, true),
            Ok(other) => panic!("invalid Cholesky Gram layout: {other}"),
        })
    } else { (false, false) };
    // Cholesky consumes only the lower triangle, matching faer's native
    // column-major factorisation. Its opposite triangle is dead workspace.
    // Keep the established upper-triangle Gram path for LU.
    // The published RLST pin provides the triangle-preserving rank-k API.
    // Keep the same selected Gram triangle; the opposite triangle is unused
    // by Cholesky. The discard-only experimental entry point is not published.
    Item::hermitian_rank_k(
        if lower { UpLo::Lower } else { UpLo::Upper },
        TransMode::ConjTrans,
        columns,
        rows,
        Item::Real::one(),
        a.data().expect("owned arrays have contiguous storage"),
        rows,
        Item::Real::zero(),
        workspace
            .normal
            .data_mut()
            .expect("owned arrays have contiguous storage"),
        columns,
    );
    let normal = &mut workspace.normal;

    let mut diagonal_scale = Item::Real::zero();
    for index in 0..columns {
        diagonal_scale = diagonal_scale.max(normal[[index, index]].abs());
    }
    // The scaled policy deliberately clamps the scale to one so that tiny
    // matrices still receive a useful numerical floor.  Historical LuLstSq
    // did not: every positive diagonal scale was used verbatim, with one only
    // as the fallback for an exactly zero normal matrix.
    let (numerical_floor, effective) =
        regularization_values(diagonal_scale, columns, regularization);
    for index in 0..columns {
        normal[[index, index]] = normal[[index, index]].add_real(effective);
    }

    match method {
        RegularizedLeastSquaresMethod::Lu => {
            // HERK/SYRK only forms the requested triangle. Pivoted LU reads
            // the complete matrix, so mirror the upper triangle once.
            mirror_normal_triangle(normal);
            let owned = std::mem::replace(normal, DynArray::from_shape([0, 0]));
            let factors = LuDecomposition::from_owned(owned)?;
            factors.solve_in_place(TransMode::NoTrans, &mut workspace.projected_rhs)?;
            let (packed, _) = factors.into_parts();
            workspace.normal = packed;
        }
        RegularizedLeastSquaresMethod::Cholesky => {
            let owned = std::mem::replace(normal, DynArray::from_shape([0, 0]));
            let factors = CholeskyDecomposition::from_owned_packed(owned,
                if lower { UpLo::Lower } else { UpLo::Upper })?;
            factors.solve_in_place(&mut workspace.projected_rhs)?;
            workspace.normal = factors.into_factor();
        }
        RegularizedLeastSquaresMethod::Svd => unreachable!("SVD returned before normal equations"),
    }
    workspace.last_report = Some(RegularizedLeastSquaresReport {
        requested_relative: regularization.relative,
        requested_absolute_floor: regularization.absolute_floor,
        numerical_floor,
        effective_regularization: effective,
        normal_diagonal_scale: diagonal_scale,
    });
    Ok(())
}

/// Fill the lower triangle for GETRF. Blocking keeps the source and
/// destination cache lines close together during the conjugate transpose.
fn mirror_normal_triangle<Item: rlst::RlstScalar>(normal: &mut DynArray<Item, 2>) {
    let n = normal.shape()[0];
    let stride = normal.stride()[1];
    let data = normal.data_mut().unwrap();
    const TILE: usize = 32;
    for first_col in (0..n).step_by(TILE) {
        let end_col = (first_col + TILE).min(n);
        for first_row in (first_col..n).step_by(TILE) {
            let end_row = (first_row + TILE).min(n);
            for col in first_col..end_col {
                for row in first_row.max(col + 1)..end_row {
                    data[col * stride + row] = data[row * stride + col].conj();
                }
            }
        }
    }
}

fn maximum_column_squared_norm<Item>(a: &DynArray<Item, 2>) -> Item::Real
where
    Item: MatrixId + Gemm,
{
    let [rows, columns] = a.shape();
    let mut maximum = Item::Real::zero();
    for column in 0..columns {
        let mut squared_norm = Item::Real::zero();
        for row in 0..rows {
            let magnitude = a[[row, column]].abs();
            squared_norm += magnitude * magnitude;
        }
        maximum = maximum.max(squared_norm);
    }
    maximum
}

fn regularization_values<Real: Float>(
    diagonal_scale: Real,
    columns: usize,
    regularization: Regularization<Real>,
) -> (Real, Real) {
    let scaled_scale = diagonal_scale.max(Real::one());
    let historical_scale = if diagonal_scale > Real::zero() {
        diagonal_scale
    } else {
        Real::one()
    };
    match regularization.mode {
        RegularizationMode::None => (Real::zero(), Real::zero()),
        RegularizationMode::Scaled => {
            let requested = regularization.relative * diagonal_scale;
            let floor = Real::epsilon() * Real::from(columns.max(1)).unwrap() * scaled_scale;
            (
                floor,
                requested.max(regularization.absolute_floor).max(floor),
            )
        }
        RegularizationMode::Historical => {
            let requested =
                regularization.relative.abs() * regularization.relative.abs() * historical_scale;
            let floor = Real::epsilon() * historical_scale;
            (
                floor,
                requested.max(regularization.absolute_floor).max(floor),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlst::{base_types::c64, dot_blas, DynArray};

    fn check_real(method: RegularizedLeastSquaresMethod) {
        let mut a = DynArray::<f64, 2>::from_shape([8, 3]);
        for row in 0..8 {
            let point = (row + 1) as f64 / 8.0;
            a[[row, 0]] = 1.0;
            a[[row, 1]] = point;
            a[[row, 2]] = point * point;
        }
        let mut expected = DynArray::<f64, 2>::from_shape([3, 2]);
        expected[[0, 0]] = 1.0;
        expected[[1, 0]] = -2.0;
        expected[[2, 0]] = 0.5;
        expected[[0, 1]] = -0.25;
        expected[[1, 1]] = 0.75;
        expected[[2, 1]] = 1.5;
        let rhs = dot_blas!(a.r(), expected.r());
        let (actual, report) = solve_regularized_least_squares(
            &a,
            &rhs,
            Regularization {
                mode: RegularizationMode::Scaled,
                relative: 1.0e-14,
                absolute_floor: 0.0,
            },
            method,
        )
        .unwrap();
        rlst::assert_array_relative_eq!(actual, expected, 2.0e-10);
        assert!(report.effective_regularization > 0.0);
    }

    fn check_complex(method: RegularizedLeastSquaresMethod) {
        let mut a = DynArray::<c64, 2>::from_shape([8, 3]);
        for row in 0..8 {
            let point = c64::new((row + 1) as f64 / 8.0, ((row * 2 + 1) % 5) as f64 / 20.0);
            a[[row, 0]] = c64::new(1.0, 0.0);
            a[[row, 1]] = point;
            a[[row, 2]] = point * point;
        }
        let mut expected = DynArray::<c64, 2>::from_shape([3, 2]);
        expected[[0, 0]] = c64::new(1.0, -0.5);
        expected[[1, 0]] = c64::new(-2.0, 0.25);
        expected[[2, 0]] = c64::new(0.5, 1.0);
        expected[[0, 1]] = c64::new(-0.25, 0.2);
        expected[[1, 1]] = c64::new(0.75, -1.0);
        expected[[2, 1]] = c64::new(1.5, 0.4);
        let rhs = dot_blas!(a.r(), expected.r());
        let (actual, report) = solve_regularized_least_squares(
            &a,
            &rhs,
            Regularization {
                mode: RegularizationMode::Scaled,
                relative: 1.0e-14,
                absolute_floor: 0.0,
            },
            method,
        )
        .unwrap();
        rlst::assert_array_relative_eq!(actual, expected, 2.0e-10);
        assert!(report.effective_regularization > 0.0);
    }

    #[test]
    fn cholesky_real_and_complex() {
        check_real(RegularizedLeastSquaresMethod::Cholesky);
        check_complex(RegularizedLeastSquaresMethod::Cholesky);
    }

    #[test]
    fn lu_real_and_complex() {
        check_real(RegularizedLeastSquaresMethod::Lu);
        check_complex(RegularizedLeastSquaresMethod::Lu);
    }

    #[test]
    fn zero_regularization_is_preserved() {
        let mut a = DynArray::<f64, 2>::from_shape([3, 2]);
        a[[0, 0]] = 1.0;
        a[[1, 1]] = 1.0;
        a[[2, 0]] = 1.0;
        a[[2, 1]] = 1.0;
        let rhs = DynArray::<f64, 2>::new_from(&a);
        let (_, report) = solve_regularized_least_squares(
            &a,
            &rhs,
            Regularization::none(),
            RegularizedLeastSquaresMethod::Lu,
        )
        .unwrap();
        assert_eq!(report.effective_regularization, 0.0);
        assert_eq!(report.numerical_floor, 0.0);
    }

    #[test]
    fn historical_regularization_does_not_clamp_a_positive_scale_to_one() {
        let mut a = DynArray::<f64, 2>::from_shape([2, 2]);
        a[[0, 0]] = 0.1;
        a[[1, 1]] = 0.1;
        let rhs = DynArray::<f64, 2>::new_from(&a);
        let (_, report) = solve_regularized_least_squares(
            &a,
            &rhs,
            Regularization {
                mode: RegularizationMode::Historical,
                relative: 0.1,
                absolute_floor: 0.0,
            },
            RegularizedLeastSquaresMethod::Lu,
        )
        .unwrap();
        assert!((report.normal_diagonal_scale - 0.01).abs() < 1.0e-15);
        assert!((report.effective_regularization - 1.0e-4).abs() < 1.0e-15);
    }

    #[test]
    fn svd_real_and_complex() {
        check_real(RegularizedLeastSquaresMethod::Svd);
        check_complex(RegularizedLeastSquaresMethod::Svd);
    }

    #[test]
    fn fused_projection_matches_explicit_projection_for_every_solver() {
        let mut a = DynArray::<c64, 2>::from_shape([12, 4]);
        let mut rhs = DynArray::<c64, 2>::from_shape([12, 3]);
        a.fill_from_seed_normally_distributed(31);
        rhs.fill_from_seed_normally_distributed(32);
        let regularization = Regularization {
            mode: RegularizationMode::Scaled,
            relative: 1.0e-10,
            absolute_floor: 0.0,
        };

        for method in [
            RegularizedLeastSquaresMethod::Lu,
            RegularizedLeastSquaresMethod::Cholesky,
            RegularizedLeastSquaresMethod::Svd,
        ] {
            let (coefficients, expected_report) =
                solve_regularized_least_squares(&a, &rhs, regularization, method).unwrap();
            let projected = dot_blas!(a.r(), coefficients.r());
            let mut expected = DynArray::new_from(&rhs);
            for column in 0..expected.shape()[1] {
                for row in 0..expected.shape()[0] {
                    expected[[row, column]] -= projected[[row, column]];
                }
            }

            let mut actual = DynArray::new_from(&rhs);
            let actual_report = project_regularized_least_squares_with_workspace(
                &a,
                &mut actual,
                regularization,
                method,
                &mut RegularizedLeastSquaresWorkspace::default(),
            )
            .unwrap();
            rlst::assert_array_relative_eq!(actual, expected, 2.0e-10);
            assert_eq!(actual_report, expected_report);
        }
    }

    #[test]
    fn row_block_projection_matches_owned_projection_for_every_solver() {
        let mut a = DynArray::<c64, 2>::from_shape([12, 4]);
        let mut rhs = DynArray::<c64, 2>::from_shape([12, 3]);
        a.fill_from_seed_normally_distributed(41);
        rhs.fill_from_seed_normally_distributed(42);
        let regularization = Regularization {
            mode: RegularizationMode::Scaled,
            relative: 1.0e-10,
            absolute_floor: 0.0,
        };

        for method in [
            RegularizedLeastSquaresMethod::Lu,
            RegularizedLeastSquaresMethod::Cholesky,
            RegularizedLeastSquaresMethod::Svd,
        ] {
            let mut expected = DynArray::new_from(&rhs);
            let expected_report = project_regularized_least_squares_with_workspace(
                &a,
                &mut expected,
                regularization,
                method,
                &mut RegularizedLeastSquaresWorkspace::default(),
            )
            .unwrap();

            let first_row = 5;
            let mut combined = DynArray::<c64, 2>::from_shape([24, 3]);
            combined.fill_from_seed_normally_distributed(43);
            for column in 0..rhs.shape()[1] {
                for row in 0..rhs.shape()[0] {
                    combined[[first_row + row, column]] = rhs[[row, column]];
                }
            }
            let actual_report = project_regularized_least_squares_row_block_with_workspace(
                &a,
                &mut combined,
                first_row,
                rhs.shape()[0],
                regularization,
                method,
                &mut RegularizedLeastSquaresWorkspace::default(),
            )
            .unwrap();
            for column in 0..rhs.shape()[1] {
                for row in 0..rhs.shape()[0] {
                    assert!(
                        (combined[[first_row + row, column]] - expected[[row, column]]).norm()
                            <= 2.0e-10
                    );
                }
            }
            assert_eq!(actual_report, expected_report);
        }
    }

    #[test]
    fn gathered_panel_storage_is_reused_by_a_worker() {
        let mut workspace = RegularizedLeastSquaresWorkspace::<f64>::default();
        let first = workspace.take_panel_a([32, 12]);
        let first_pointer = first
            .data()
            .expect("an owned panel has contiguous storage")
            .as_ptr();
        workspace.recycle_panel_a(first);

        // A smaller subsequent panel fits in the existing allocation. RLST's
        // resize-in-place delegates to Vec::resize, which retains capacity.
        let second = workspace.take_panel_a([16, 8]);
        let second_pointer = second
            .data()
            .expect("an owned panel has contiguous storage")
            .as_ptr();
        assert_eq!(first_pointer, second_pointer);
        workspace.recycle_panel_a(second);

        // The two checkout slots are independent because extraction needs A
        // and B to coexist during a least-squares solve.
        let a = workspace.take_panel_a([8, 4]);
        let b = workspace.take_panel_b([8, 3]);
        assert_ne!(
            a.data().expect("panel A is contiguous").as_ptr(),
            b.data().expect("panel B is contiguous").as_ptr()
        );
    }
}

#[cfg(all(test, feature = "faer-parallel"))]
mod backend_comparison {
    use super::*;
    use rlst::RlstScalar;
    use rlst::{base_types::{c32, c64}, dense::backend::{
        DenseBackend, DenseBackendPolicy, with_dense_backend_policy,
    }};
    use std::{hint::black_box, num::NonZeroUsize, time::Instant};

    fn value(index: usize) -> f64 {
        let mut bits = (index as u64).wrapping_add(0x9e3779b97f4a7c15);
        bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((bits ^ (bits >> 31)) >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    }

    #[test]
    #[ignore = "isolated least-squares backend timing"]
    fn compare_nullification_and_extraction_backends() {
        macro_rules! compare {
            ($scalar:ty, $make:expr, $label:expr, $allowed:expr) => {{
                let make = $make;
                for (rows, columns, rhs_columns) in [(336, 40, 32), (918, 73, 64), (1663, 128, 64)] {
                    let a = DynArray::<$scalar, 2>::from_shape_and_vec([rows, columns],
                        (0..rows * columns).map(|i| make(value(i), value(i + 92171))).collect());
                    let rhs = DynArray::<$scalar, 2>::from_shape_and_vec([rows, rhs_columns],
                        (0..rows * rhs_columns).map(|i| make(value(i + 31871), value(i + 61169))).collect());
                    for method in [RegularizedLeastSquaresMethod::Lu,
                                   RegularizedLeastSquaresMethod::Cholesky,
                                   RegularizedLeastSquaresMethod::Svd] {
                        for tolerance in [1.0e-16, 1.0e-4] {
                            let regularization = Regularization {
                                mode: RegularizationMode::Historical,
                                relative: <$scalar as RlstScalar>::real(tolerance),
                                absolute_floor: <$scalar as RlstScalar>::real(0.0),
                            };
                            let policies = [DenseBackendPolicy::uniform(DenseBackend::Lapack),
                                            DenseBackendPolicy::uniform(DenseBackend::Faer)];
                            let mut solve_work = [RegularizedLeastSquaresWorkspace::default(),
                                                  RegularizedLeastSquaresWorkspace::default()];
                            let mut project_work = [RegularizedLeastSquaresWorkspace::default(),
                                                    RegularizedLeastSquaresWorkspace::default()];
                            let mut solved = Vec::new();
                            let mut projected = Vec::new();
                            let mut effective = Vec::new();
                            for (backend, policy) in policies.iter().enumerate() {
                                let (x, report) = with_dense_backend_policy(*policy, ||
                                    solve_regularized_least_squares_with_workspace(
                                        &a, &rhs, regularization, method, &mut solve_work[backend])).unwrap();
                                let mut residual = DynArray::new_from(&rhs);
                                with_dense_backend_policy(*policy, ||
                                    project_regularized_least_squares_with_workspace(
                                        &a, &mut residual, regularization, method, &mut project_work[backend])).unwrap();
                                solved.push(x);
                                projected.push(residual);
                                effective.push(report.effective_regularization);
                            }
                            let difference = |left: &DynArray<$scalar, 2>, right: &DynArray<$scalar, 2>| {
                                let mut error = 0.0f64;
                                let mut scale = 0.0f64;
                                for (&x, &y) in left.data().unwrap().iter().zip(right.data().unwrap()) {
                                    error += (RlstScalar::abs(x-y) as f64).powi(2);
                                    scale += (RlstScalar::abs(y) as f64).powi(2);
                                }
                                (error / scale.max(f64::MIN_POSITIVE)).sqrt()
                            };
                            let coefficient_difference = difference(&solved[1], &solved[0]);
                            let projection_difference = difference(&projected[1], &projected[0]);
                            assert!(coefficient_difference < $allowed, "coefficient difference {coefficient_difference}");
                            assert!(projection_difference < $allowed, "projection difference {projection_difference}");
                            let mut solve_times = [Vec::new(), Vec::new()];
                            let mut project_times = [Vec::new(), Vec::new()];
                            for repeat in 0..7 {
                                for backend in [repeat % 2, (repeat + 1) % 2] {
                                    let started = Instant::now();
                                    let result = with_dense_backend_policy(policies[backend], ||
                                        solve_regularized_least_squares_with_workspace(
                                            &a, &rhs, regularization, method, &mut solve_work[backend])).unwrap();
                                    black_box(result);
                                    solve_times[backend].push(started.elapsed().as_secs_f64());
                                    let mut residual = DynArray::new_from(&rhs);
                                    let started = Instant::now();
                                    let report = with_dense_backend_policy(policies[backend], ||
                                        project_regularized_least_squares_with_workspace(
                                            &a, &mut residual, regularization, method, &mut project_work[backend])).unwrap();
                                    black_box(report);
                                    black_box(residual);
                                    project_times[backend].push(started.elapsed().as_secs_f64());
                                }
                            }
                            for times in solve_times.iter_mut().chain(project_times.iter_mut()) {
                                times.sort_by(f64::total_cmp);
                            }
                            println!("lstsq scalar={} method={method:?} rows={rows} columns={columns} rhs={rhs_columns} tolerance={tolerance} lapack_solve={} faer_solve={} lapack_projection={} faer_projection={} coefficient_difference={coefficient_difference} projection_difference={projection_difference} lapack_regularization={} faer_regularization={}",
                                $label, solve_times[0][3], solve_times[1][3], project_times[0][3],
                                project_times[1][3], effective[0], effective[1]);
                        }
                    }
                }
            }};
        }
        rlst::threading::with_faer_threads(NonZeroUsize::new(1).unwrap(), || {
            compare!(f64, |re: f64, _im: f64| re, "f64", 1.0e-10);
            compare!(c64, |re: f64, im: f64| c64::new(re, im), "c64", 1.0e-10);
            compare!(f32, |re: f64, _im: f64| re as f32, "f32", 2.0e-4);
            compare!(c32, |re: f64, im: f64| c32::new(re as f32, im as f32), "c32", 2.0e-4);
        });
    }
}
