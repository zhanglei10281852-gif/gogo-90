package matrix

import (
	"math"
	"testing"
)

func mustFromRows(t *testing.T, rows [][]float64) *Matrix {
	t.Helper()
	m, err := FromRows(rows)
	if err != nil {
		t.Fatalf("FromRows: %v", err)
	}
	return m
}

func TestNewRefusesANonPositiveShape(t *testing.T) {
	for _, shape := range [][2]int{{0, 1}, {1, 0}, {-1, 3}} {
		if _, err := New(shape[0], shape[1]); err == nil {
			t.Errorf("shape %dx%d must be refused", shape[0], shape[1])
		}
	}
	m, err := New(2, 3)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if m.Rows() != 2 || m.Cols() != 3 || m.Square() {
		t.Fatalf("shape = %dx%d", m.Rows(), m.Cols())
	}
	if m.At(1, 2) != 0 {
		t.Error("a new matrix starts at zero")
	}
}

func TestFromRowsRefusesRaggedAndNonFiniteInput(t *testing.T) {
	if _, err := FromRows(nil); err == nil {
		t.Error("a matrix needs at least one row")
	}
	if _, err := FromRows([][]float64{{}}); err == nil {
		t.Error("a matrix needs at least one column")
	}
	if _, err := FromRows([][]float64{{1, 2}, {3}}); err == nil {
		t.Error("a ragged matrix must be refused")
	}
	if _, err := FromRows([][]float64{{1, math.NaN()}}); err == nil {
		t.Error("a matrix holding NaN must be refused")
	}
}

func TestFromRowsCopiesTheCallerRows(t *testing.T) {
	rows := [][]float64{{1, 2}, {3, 4}}
	m := mustFromRows(t, rows)
	rows[0][0] = 99
	if m.At(0, 0) != 1 {
		t.Fatalf("FromRows kept a reference to the caller data: entry is %v", m.At(0, 0))
	}
}

func TestIdentityAndTranspose(t *testing.T) {
	identity, err := Identity(3)
	if err != nil {
		t.Fatalf("Identity: %v", err)
	}
	for row := 0; row < 3; row++ {
		for col := 0; col < 3; col++ {
			want := 0.0
			if row == col {
				want = 1
			}
			if identity.At(row, col) != want {
				t.Fatalf("identity[%d][%d] = %v, want %v", row, col, identity.At(row, col), want)
			}
		}
	}
	m := mustFromRows(t, [][]float64{{1, 2, 3}, {4, 5, 6}})
	transposed := m.Transpose()
	if transposed.Rows() != 3 || transposed.Cols() != 2 {
		t.Fatalf("transpose shape = %dx%d", transposed.Rows(), transposed.Cols())
	}
	if transposed.At(2, 1) != 6 {
		t.Errorf("transpose[2][1] = %v, want 6", transposed.At(2, 1))
	}
	back := transposed.Transpose()
	for row := 0; row < 2; row++ {
		for col := 0; col < 3; col++ {
			if back.At(row, col) != m.At(row, col) {
				t.Fatalf("transposing twice changed [%d][%d]", row, col)
			}
		}
	}
}

func TestCloneIsIndependent(t *testing.T) {
	m := mustFromRows(t, [][]float64{{1, 2}, {3, 4}})
	clone := m.Clone()
	clone.Set(0, 0, 99)
	if m.At(0, 0) != 1 {
		t.Fatalf("the clone shares storage with the original")
	}
	row := m.Row(0)
	row[0] = 42
	if m.At(0, 0) != 1 {
		t.Fatalf("Row returned a view rather than a copy")
	}
}

func TestMulAndApply(t *testing.T) {
	a := mustFromRows(t, [][]float64{{1, 2}, {3, 4}})
	b := mustFromRows(t, [][]float64{{0, 1}, {1, 0}})
	product, err := a.Mul(b)
	if err != nil {
		t.Fatalf("Mul: %v", err)
	}
	if product.At(0, 0) != 2 || product.At(0, 1) != 1 || product.At(1, 0) != 4 || product.At(1, 1) != 3 {
		t.Fatalf("product = %v", product.data)
	}
	wide := mustFromRows(t, [][]float64{{1, 2, 3}})
	if _, err := wide.Mul(a); err == nil {
		t.Error("multiplying mismatched shapes must be refused")
	}
	applied, err := a.Apply([]float64{1, 1})
	if err != nil {
		t.Fatalf("Apply: %v", err)
	}
	if applied[0] != 3 || applied[1] != 7 {
		t.Fatalf("Apply = %v, want [3 7]", applied)
	}
	if _, err := a.Apply([]float64{1}); err == nil {
		t.Error("applying to a vector of the wrong length must be refused")
	}
}

func TestNorms(t *testing.T) {
	m := mustFromRows(t, [][]float64{{3, 0}, {0, 4}})
	if got := m.NormFrobenius(); math.Abs(got-5) > 1e-12 {
		t.Errorf("Frobenius norm = %v, want 5", got)
	}
	m = mustFromRows(t, [][]float64{{1, -2}, {3, 4}})
	if got := m.NormInf(); got != 7 {
		t.Errorf("infinity norm = %v, want 7", got)
	}
}

func TestSymmetricAndDiagonallyDominant(t *testing.T) {
	symmetric := mustFromRows(t, [][]float64{{4, -1}, {-1, 4}})
	if !symmetric.Symmetric(1e-12) {
		t.Error("this matrix is symmetric")
	}
	if !symmetric.DiagonallyDominant() {
		t.Error("this matrix is diagonally dominant")
	}
	skewed := mustFromRows(t, [][]float64{{4, -1}, {-1.5, 4}})
	if skewed.Symmetric(1e-12) {
		t.Error("this matrix is not symmetric")
	}
	if !skewed.Symmetric(0.5) {
		t.Error("a loose tolerance accepts a near-symmetric matrix")
	}
	weak := mustFromRows(t, [][]float64{{1, -1}, {-1, 1}})
	if weak.DiagonallyDominant() {
		t.Error("an equality on the diagonal is not dominance")
	}
	oblong := mustFromRows(t, [][]float64{{1, 2, 3}})
	if oblong.Symmetric(1e-12) || oblong.DiagonallyDominant() {
		t.Error("a non-square matrix is neither symmetric nor dominant")
	}
}

func TestDecomposeRefusesANonSquareMatrix(t *testing.T) {
	if _, err := Decompose(mustFromRows(t, [][]float64{{1, 2, 3}})); err == nil {
		t.Error("LU needs a square matrix")
	}
}

func TestSolveMatchesTheKnownSolution(t *testing.T) {
	// The classical example: the solution is [2, 3, -1].
	a := mustFromRows(t, [][]float64{{2, 1, -1}, {-3, -1, 2}, {-2, 1, 2}})
	lu, err := Decompose(a)
	if err != nil {
		t.Fatalf("Decompose: %v", err)
	}
	solution, err := lu.Solve([]float64{8, -11, -3})
	if err != nil {
		t.Fatalf("Solve: %v", err)
	}
	want := []float64{2, 3, -1}
	for index := range want {
		if math.Abs(solution[index]-want[index]) > 1e-12 {
			t.Fatalf("solution = %v, want %v", solution, want)
		}
	}
}

func TestSolveNeedsPivotingToSucceed(t *testing.T) {
	// The first pivot is zero, so a factorisation without a row swap divides by it.
	a := mustFromRows(t, [][]float64{{0, 1}, {1, 0}})
	lu, err := Decompose(a)
	if err != nil {
		t.Fatalf("Decompose: %v", err)
	}
	if lu.Singular() {
		t.Fatal("a permutation matrix is not singular")
	}
	solution, err := lu.Solve([]float64{2, 3})
	if err != nil {
		t.Fatalf("Solve: %v", err)
	}
	if math.Abs(solution[0]-3) > 1e-12 || math.Abs(solution[1]-2) > 1e-12 {
		t.Fatalf("solution = %v, want [3 2]", solution)
	}
}

func TestSolveLeavesTheRightHandSideAlone(t *testing.T) {
	a := mustFromRows(t, [][]float64{{2, 1}, {1, 3}})
	lu, err := Decompose(a)
	if err != nil {
		t.Fatalf("Decompose: %v", err)
	}
	rhs := []float64{5, 10}
	if _, err := lu.Solve(rhs); err != nil {
		t.Fatalf("Solve: %v", err)
	}
	if rhs[0] != 5 || rhs[1] != 10 {
		t.Fatalf("Solve modified the right hand side: %v", rhs)
	}
}

func TestSolveRefusesBadRightHandSides(t *testing.T) {
	lu, err := Decompose(mustFromRows(t, [][]float64{{2, 1}, {1, 3}}))
	if err != nil {
		t.Fatalf("Decompose: %v", err)
	}
	if _, err := lu.Solve([]float64{1}); err == nil {
		t.Error("a right hand side of the wrong length must be refused")
	}
	if _, err := lu.Solve([]float64{1, math.Inf(1)}); err == nil {
		t.Error("a right hand side holding infinity must be refused")
	}
}

func TestSingularMatrixIsReportedRatherThanSolved(t *testing.T) {
	a := mustFromRows(t, [][]float64{{1, 2}, {2, 4}})
	lu, err := Decompose(a)
	if err != nil {
		t.Fatalf("Decompose: %v", err)
	}
	if !lu.Singular() {
		t.Fatal("a matrix with dependent rows is singular")
	}
	if lu.Determinant() != 0 {
		t.Errorf("determinant = %v, want 0", lu.Determinant())
	}
	if !math.IsInf(lu.Condition, 1) {
		t.Errorf("pivot ratio = %v, want infinity", lu.Condition)
	}
	if _, err := lu.Solve([]float64{1, 2}); err == nil {
		t.Error("a singular system must not be solved")
	}
}

func TestDeterminantCarriesThePermutationSign(t *testing.T) {
	// One row swap, so the determinant of this permutation is -1.
	lu, err := Decompose(mustFromRows(t, [][]float64{{0, 1}, {1, 0}}))
	if err != nil {
		t.Fatalf("Decompose: %v", err)
	}
	if math.Abs(lu.Determinant()+1) > 1e-12 {
		t.Fatalf("determinant = %v, want -1", lu.Determinant())
	}
	lu, err = Decompose(mustFromRows(t, [][]float64{{2, 0, 0}, {0, 3, 0}, {0, 0, 4}}))
	if err != nil {
		t.Fatalf("Decompose: %v", err)
	}
	if math.Abs(lu.Determinant()-24) > 1e-12 {
		t.Fatalf("determinant = %v, want 24", lu.Determinant())
	}
}

func TestInverseMultipliesBackToTheIdentity(t *testing.T) {
	a := mustFromRows(t, [][]float64{{4, 7}, {2, 6}})
	lu, err := Decompose(a)
	if err != nil {
		t.Fatalf("Decompose: %v", err)
	}
	inverse, err := lu.Inverse()
	if err != nil {
		t.Fatalf("Inverse: %v", err)
	}
	product, err := a.Mul(inverse)
	if err != nil {
		t.Fatalf("Mul: %v", err)
	}
	for row := 0; row < 2; row++ {
		for col := 0; col < 2; col++ {
			want := 0.0
			if row == col {
				want = 1
			}
			if math.Abs(product.At(row, col)-want) > 1e-12 {
				t.Fatalf("A*A^-1 [%d][%d] = %v, want %v", row, col, product.At(row, col), want)
			}
		}
	}
}

func TestResidualReportsTheShortfall(t *testing.T) {
	a := mustFromRows(t, [][]float64{{2, 0}, {0, 4}})
	residual, err := Residual(a, []float64{1, 1}, []float64{2, 4})
	if err != nil {
		t.Fatalf("Residual: %v", err)
	}
	if residual[0] != 0 || residual[1] != 0 {
		t.Fatalf("residual = %v, want zeros", residual)
	}
	residual, err = Residual(a, []float64{1, 1}, []float64{0, 0})
	if err != nil {
		t.Fatalf("Residual: %v", err)
	}
	if residual[0] != 2 || residual[1] != 4 {
		t.Fatalf("residual = %v, want [2 4]", residual)
	}
	if _, err := Residual(a, []float64{1, 1}, []float64{0}); err == nil {
		t.Error("a right hand side of the wrong length must be refused")
	}
}
