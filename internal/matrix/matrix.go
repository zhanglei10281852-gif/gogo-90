// Package matrix holds a dense real matrix and its direct factorisations.
//
// The only factorisation here is LU with partial pivoting, because it is the one
// that answers every question this toolkit asks of a dense matrix: solve a
// system, take a determinant, estimate how badly conditioned the problem is. The
// pivot search is unconditional rather than a fallback for tiny pivots, since a
// pivot that is merely small, not zero, is exactly the case that quietly ruins a
// solution.
package matrix

import (
	"fmt"
	"math"

	"Numerion/internal/scalar"
)

// Matrix is a dense row-major real matrix.
type Matrix struct {
	rows int
	cols int
	data []float64
}

// New returns a zero matrix of the given shape.
func New(rows, cols int) (*Matrix, error) {
	if rows <= 0 || cols <= 0 {
		return nil, fmt.Errorf("matrix shape must be positive, got %dx%d", rows, cols)
	}
	return &Matrix{rows: rows, cols: cols, data: make([]float64, rows*cols)}, nil
}

// FromRows builds a matrix from a ragged-checked slice of rows. The input rows
// are copied, so the caller keeps ownership of its own data.
func FromRows(rows [][]float64) (*Matrix, error) {
	if len(rows) == 0 {
		return nil, fmt.Errorf("matrix needs at least one row")
	}
	width := len(rows[0])
	if width == 0 {
		return nil, fmt.Errorf("matrix needs at least one column")
	}
	for index, row := range rows {
		if len(row) != width {
			return nil, fmt.Errorf("row %d has %d entries, want %d", index, len(row), width)
		}
		if !scalar.AllFinite(row) {
			return nil, fmt.Errorf("row %d carries a value that is not finite", index)
		}
	}
	out := &Matrix{rows: len(rows), cols: width, data: make([]float64, len(rows)*width)}
	for index, row := range rows {
		copy(out.data[index*width:(index+1)*width], row)
	}
	return out, nil
}

// Identity returns the n by n identity matrix.
func Identity(n int) (*Matrix, error) {
	out, err := New(n, n)
	if err != nil {
		return nil, err
	}
	for index := 0; index < n; index++ {
		out.data[index*n+index] = 1
	}
	return out, nil
}

// Rows and Cols report the shape.
func (m *Matrix) Rows() int { return m.rows }

// Cols reports the number of columns.
func (m *Matrix) Cols() int { return m.cols }

// Square reports whether the matrix has as many rows as columns.
func (m *Matrix) Square() bool { return m.rows == m.cols }

// At returns one entry.
func (m *Matrix) At(row, col int) float64 { return m.data[row*m.cols+col] }

// Set writes one entry.
func (m *Matrix) Set(row, col int, value float64) { m.data[row*m.cols+col] = value }

// Clone returns an independent copy.
func (m *Matrix) Clone() *Matrix {
	return &Matrix{rows: m.rows, cols: m.cols, data: append([]float64(nil), m.data...)}
}

// Row returns a copy of one row.
func (m *Matrix) Row(row int) []float64 {
	return append([]float64(nil), m.data[row*m.cols:(row+1)*m.cols]...)
}

// Transpose returns the transpose.
func (m *Matrix) Transpose() *Matrix {
	out := &Matrix{rows: m.cols, cols: m.rows, data: make([]float64, m.rows*m.cols)}
	for row := 0; row < m.rows; row++ {
		for col := 0; col < m.cols; col++ {
			out.data[col*out.cols+row] = m.data[row*m.cols+col]
		}
	}
	return out
}

// Mul returns the matrix product.
func (m *Matrix) Mul(other *Matrix) (*Matrix, error) {
	if m.cols != other.rows {
		return nil, fmt.Errorf("cannot multiply %dx%d by %dx%d", m.rows, m.cols, other.rows, other.cols)
	}
	out, err := New(m.rows, other.cols)
	if err != nil {
		return nil, err
	}
	terms := make([]float64, m.cols)
	for row := 0; row < m.rows; row++ {
		for col := 0; col < other.cols; col++ {
			for index := 0; index < m.cols; index++ {
				terms[index] = m.data[row*m.cols+index] * other.data[index*other.cols+col]
			}
			out.data[row*out.cols+col] = scalar.Sum(terms)
		}
	}
	return out, nil
}

// Apply returns the product of the matrix with a vector.
func (m *Matrix) Apply(vector []float64) ([]float64, error) {
	if len(vector) != m.cols {
		return nil, fmt.Errorf("cannot apply %dx%d to a vector of length %d", m.rows, m.cols, len(vector))
	}
	out := make([]float64, m.rows)
	terms := make([]float64, m.cols)
	for row := 0; row < m.rows; row++ {
		for col := 0; col < m.cols; col++ {
			terms[col] = m.data[row*m.cols+col] * vector[col]
		}
		out[row] = scalar.Sum(terms)
	}
	return out, nil
}

// NormFrobenius is the Frobenius norm.
func (m *Matrix) NormFrobenius() float64 { return scalar.Norm2(m.data) }

// NormInf is the maximum absolute row sum.
func (m *Matrix) NormInf() float64 {
	largest := 0.0
	for row := 0; row < m.rows; row++ {
		total := 0.0
		for col := 0; col < m.cols; col++ {
			total += math.Abs(m.data[row*m.cols+col])
		}
		if total > largest {
			largest = total
		}
	}
	return largest
}

// Symmetric reports whether the matrix equals its transpose to a tolerance.
func (m *Matrix) Symmetric(tolerance float64) bool {
	if !m.Square() {
		return false
	}
	for row := 0; row < m.rows; row++ {
		for col := row + 1; col < m.cols; col++ {
			if !scalar.Close(m.At(row, col), m.At(col, row), tolerance) {
				return false
			}
		}
	}
	return true
}

// DiagonallyDominant reports whether every diagonal entry exceeds the sum of the
// magnitudes of the rest of its row, which is the condition under which the
// stationary iterative methods in linsolve are guaranteed to converge.
func (m *Matrix) DiagonallyDominant() bool {
	if !m.Square() {
		return false
	}
	for row := 0; row < m.rows; row++ {
		diagonal := math.Abs(m.At(row, row))
		rest := 0.0
		for col := 0; col < m.cols; col++ {
			if col == row {
				continue
			}
			rest += math.Abs(m.At(row, col))
		}
		if diagonal <= rest {
			return false
		}
	}
	return true
}

// LU is an LU factorisation with partial pivoting.
type LU struct {
	n         int
	factors   *Matrix
	pivots    []int
	swaps     int
	singular  bool
	smallest  float64
	largest   float64
	Condition float64
}

// Decompose factorises a square matrix. The input is cloned first: a caller that
// hands over a matrix it still needs must not get it overwritten in place.
func Decompose(a *Matrix) (*LU, error) {
	if !a.Square() {
		return nil, fmt.Errorf("LU needs a square matrix, got %dx%d", a.rows, a.cols)
	}
	n := a.rows
	factors := a.Clone()
	pivots := make([]int, n)
	for index := range pivots {
		pivots[index] = index
	}
	out := &LU{n: n, factors: factors, pivots: pivots, smallest: math.Inf(1), largest: 0}
	for column := 0; column < n; column++ {
		best := column
		bestMagnitude := math.Abs(factors.At(column, column))
		for row := column + 1; row < n; row++ {
			if magnitude := math.Abs(factors.At(row, column)); magnitude > bestMagnitude {
				best = row
				bestMagnitude = magnitude
			}
		}
		if bestMagnitude == 0 {
			out.singular = true
			out.smallest = 0
			continue
		}
		if best != column {
			factors.swapRows(best, column)
			pivots[best], pivots[column] = pivots[column], pivots[best]
			out.swaps++
		}
		pivot := factors.At(column, column)
		magnitude := math.Abs(pivot)
		if magnitude < out.smallest {
			out.smallest = magnitude
		}
		if magnitude > out.largest {
			out.largest = magnitude
		}
		for row := column + 1; row < n; row++ {
			factor := factors.At(row, column) / pivot
			factors.Set(row, column, factor)
			for col := column + 1; col < n; col++ {
				factors.Set(row, col, factors.At(row, col)-factor*factors.At(column, col))
			}
		}
	}
	if out.singular || out.smallest == 0 {
		out.Condition = math.Inf(1)
	} else {
		out.Condition = out.largest / out.smallest
	}
	return out, nil
}

// swapRows exchanges two rows in place.
func (m *Matrix) swapRows(left, right int) {
	if left == right {
		return
	}
	for col := 0; col < m.cols; col++ {
		a := m.data[left*m.cols+col]
		m.data[left*m.cols+col] = m.data[right*m.cols+col]
		m.data[right*m.cols+col] = a
	}
}

// Singular reports whether the factorisation hit a zero pivot.
func (l *LU) Singular() bool { return l.singular }

// Determinant is the product of the pivots with the sign of the permutation.
func (l *LU) Determinant() float64 {
	if l.singular {
		return 0
	}
	product := 1.0
	for index := 0; index < l.n; index++ {
		product *= l.factors.At(index, index)
	}
	if l.swaps%2 == 1 {
		return -product
	}
	return product
}

// Solve applies the factorisation to one right hand side and returns a new
// vector. The right hand side is read only.
func (l *LU) Solve(rhs []float64) ([]float64, error) {
	if l.singular {
		return nil, fmt.Errorf("matrix is singular to working precision")
	}
	if len(rhs) != l.n {
		return nil, fmt.Errorf("right hand side has length %d, want %d", len(rhs), l.n)
	}
	if !scalar.AllFinite(rhs) {
		return nil, fmt.Errorf("right hand side carries a value that is not finite")
	}
	permuted := make([]float64, l.n)
	for index := 0; index < l.n; index++ {
		permuted[index] = rhs[l.pivots[index]]
	}
	// Forward substitution against the unit lower triangle.
	for row := 1; row < l.n; row++ {
		total := permuted[row]
		for col := 0; col < row; col++ {
			total -= l.factors.At(row, col) * permuted[col]
		}
		permuted[row] = total
	}
	// Back substitution against the upper triangle.
	for row := l.n - 1; row >= 0; row-- {
		total := permuted[row]
		for col := row + 1; col < l.n; col++ {
			total -= l.factors.At(row, col) * permuted[col]
		}
		permuted[row] = total / l.factors.At(row, row)
	}
	return permuted, nil
}

// Inverse returns the inverse by solving against every unit vector.
func (l *LU) Inverse() (*Matrix, error) {
	out, err := New(l.n, l.n)
	if err != nil {
		return nil, err
	}
	unit := make([]float64, l.n)
	for column := 0; column < l.n; column++ {
		for index := range unit {
			unit[index] = 0
		}
		unit[column] = 1
		solution, err := l.Solve(unit)
		if err != nil {
			return nil, err
		}
		for row := 0; row < l.n; row++ {
			out.Set(row, column, solution[row])
		}
	}
	return out, nil
}

// Residual returns a*x-b for a reported solution, which is the only honest way to
// say how good the answer is.
func Residual(a *Matrix, x, b []float64) ([]float64, error) {
	product, err := a.Apply(x)
	if err != nil {
		return nil, err
	}
	if len(b) != len(product) {
		return nil, fmt.Errorf("right hand side has length %d, want %d", len(b), len(product))
	}
	out := make([]float64, len(product))
	for index := range product {
		out[index] = product[index] - b[index]
	}
	return out, nil
}
