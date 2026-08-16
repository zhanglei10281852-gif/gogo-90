// Package linsolve holds the iterative solvers for linear systems.
//
// Every solver here reports the same three things: the iterate it stopped at, how
// many iterations it took, and whether it actually converged. The third one is
// not decoration. An iterative method that runs out of iterations still has a
// vector to hand back, and a caller that cannot tell that vector apart from a
// converged solution will publish it.
package linsolve

import (
	"fmt"
	"math"

	"Numerion/internal/matrix"
	"Numerion/internal/scalar"
)

// Method names one iterative scheme.
type Method string

// The available methods.
const (
	MethodCG          Method = "cg"
	MethodJacobi      Method = "jacobi"
	MethodGaussSeidel Method = "gauss-seidel"
)

// Methods returns every supported method in report order.
func Methods() []Method { return []Method{MethodCG, MethodGaussSeidel, MethodJacobi} }

// ParseMethod resolves a method name.
func ParseMethod(raw string) (Method, error) {
	for _, candidate := range Methods() {
		if string(candidate) == raw {
			return candidate, nil
		}
	}
	return "", fmt.Errorf("unsupported iterative method %q", raw)
}

// Options controls one solve.
type Options struct {
	Tolerance     float64
	MaxIterations int
}

// Defaults returns the default options.
func Defaults() Options { return Options{Tolerance: 1e-10, MaxIterations: 1000} }

// Validate range checks the options.
func (o Options) Validate() error {
	if !(o.Tolerance > 0) || !scalar.Finite(o.Tolerance) {
		return fmt.Errorf("tolerance must be a positive real number, got %v", o.Tolerance)
	}
	if o.MaxIterations < 1 {
		return fmt.Errorf("max iterations must be at least 1, got %d", o.MaxIterations)
	}
	return nil
}

// Result is the outcome of one iterative solve.
type Result struct {
	Method       Method    `json:"method"`
	Solution     []float64 `json:"solution"`
	Iterations   int       `json:"iterations"`
	Converged    bool      `json:"converged"`
	ResidualNorm float64   `json:"residual_norm"`
	Tolerance    float64   `json:"tolerance"`
	History      []float64 `json:"residual_history"`
	Explanation  string    `json:"explanation"`
}

// ErrNotConverged reports that a solver reached its iteration limit.
type ErrNotConverged struct {
	Method       Method
	Iterations   int
	ResidualNorm float64
	Tolerance    float64
}

// Error renders the failure.
func (e *ErrNotConverged) Error() string {
	return fmt.Sprintf("%s did not converge in %d iteration(s): residual norm %g against tolerance %g",
		e.Method, e.Iterations, e.ResidualNorm, e.Tolerance)
}

// Solve dispatches to one method. A solver that reaches its iteration limit
// returns both its last iterate and an ErrNotConverged, so a caller that wants
// the vector can still have it while a caller that only checks the error cannot
// mistake it for a converged answer.
func Solve(method Method, a *matrix.Matrix, b []float64, options Options) (Result, error) {
	if err := options.Validate(); err != nil {
		return Result{}, err
	}
	if !a.Square() {
		return Result{}, fmt.Errorf("iterative solvers need a square matrix, got %dx%d", a.Rows(), a.Cols())
	}
	if len(b) != a.Rows() {
		return Result{}, fmt.Errorf("right hand side has length %d, want %d", len(b), a.Rows())
	}
	if !scalar.AllFinite(b) {
		return Result{}, fmt.Errorf("right hand side carries a value that is not finite")
	}
	var result Result
	var err error
	switch method {
	case MethodCG:
		result, err = conjugateGradient(a, b, options)
	case MethodJacobi:
		result, err = stationary(a, b, options, false)
	case MethodGaussSeidel:
		result, err = stationary(a, b, options, true)
	default:
		return Result{}, fmt.Errorf("unsupported iterative method %q", method)
	}
	if err != nil {
		return result, err
	}
	result.finalise()
	if !result.Converged {
		return result, &ErrNotConverged{
			Method:       result.Method,
			Iterations:   result.Iterations,
			ResidualNorm: result.ResidualNorm,
			Tolerance:    result.Tolerance,
		}
	}
	return result, nil
}

// finalise writes the explanation for a completed solve.
func (r *Result) finalise() {
	if r.Converged {
		r.Explanation = fmt.Sprintf("%s converged in %d iteration(s) to residual norm %g",
			r.Method, r.Iterations, r.ResidualNorm)
		return
	}
	r.Explanation = fmt.Sprintf("%s stopped at iteration %d with residual norm %g, above the tolerance %g",
		r.Method, r.Iterations, r.ResidualNorm, r.Tolerance)
}

// conjugateGradient solves a symmetric positive definite system.
func conjugateGradient(a *matrix.Matrix, b []float64, options Options) (Result, error) {
	if !a.Symmetric(1e-9) {
		return Result{}, fmt.Errorf("the conjugate gradient method needs a symmetric matrix")
	}
	n := a.Rows()
	result := Result{Method: MethodCG, Tolerance: options.Tolerance}
	x := make([]float64, n)
	residual := append([]float64(nil), b...)
	direction := append([]float64(nil), residual...)
	residualNorm := scalar.Norm2(residual)
	target := options.Tolerance * math.Max(1, scalar.Norm2(b))
	result.History = append(result.History, residualNorm)
	if residualNorm <= target {
		result.Solution = x
		result.Converged = true
		result.ResidualNorm = residualNorm
		return result, nil
	}
	rr, err := scalar.Dot(residual, residual)
	if err != nil {
		return Result{}, err
	}
	for iteration := 1; iteration <= options.MaxIterations; iteration++ {
		applied, err := a.Apply(direction)
		if err != nil {
			return Result{}, err
		}
		denominator, err := scalar.Dot(direction, applied)
		if err != nil {
			return Result{}, err
		}
		if denominator <= 0 {
			return Result{}, fmt.Errorf("the matrix is not positive definite: direction curvature %g", denominator)
		}
		step := rr / denominator
		for index := range x {
			x[index] += step * direction[index]
			residual[index] -= step * applied[index]
		}
		next, err := scalar.Dot(residual, residual)
		if err != nil {
			return Result{}, err
		}
		residualNorm = math.Sqrt(next)
		result.History = append(result.History, residualNorm)
		result.Iterations = iteration
		if residualNorm <= target {
			result.Solution = x
			result.Converged = true
			result.ResidualNorm = residualNorm
			return result, nil
		}
		beta := next / rr
		for index := range direction {
			direction[index] = residual[index] + beta*direction[index]
		}
		rr = next
	}
	result.Solution = x
	result.Converged = false
	result.ResidualNorm = residualNorm
	return result, nil
}

// stationary runs Jacobi or Gauss-Seidel. The two differ only in whether an
// update is visible to the rest of the same sweep.
func stationary(a *matrix.Matrix, b []float64, options Options, inPlace bool) (Result, error) {
	n := a.Rows()
	method := MethodJacobi
	if inPlace {
		method = MethodGaussSeidel
	}
	for index := 0; index < n; index++ {
		if a.At(index, index) == 0 {
			return Result{}, fmt.Errorf("row %d has a zero diagonal entry, which no stationary method can divide by", index)
		}
	}
	result := Result{Method: method, Tolerance: options.Tolerance}
	x := make([]float64, n)
	next := make([]float64, n)
	target := options.Tolerance * math.Max(1, scalar.Norm2(b))
	residual, err := matrix.Residual(a, x, b)
	if err != nil {
		return Result{}, err
	}
	residualNorm := scalar.Norm2(residual)
	result.History = append(result.History, residualNorm)
	if residualNorm <= target {
		result.Solution = x
		result.Converged = true
		result.ResidualNorm = residualNorm
		return result, nil
	}
	for iteration := 1; iteration <= options.MaxIterations; iteration++ {
		source := x
		if inPlace {
			source = next
			copy(next, x)
		}
		for row := 0; row < n; row++ {
			total := b[row]
			for col := 0; col < n; col++ {
				if col == row {
					continue
				}
				total -= a.At(row, col) * source[col]
			}
			next[row] = total / a.At(row, row)
		}
		copy(x, next)
		if !scalar.AllFinite(x) {
			return Result{}, fmt.Errorf("%s diverged at iteration %d", method, iteration)
		}
		residual, err = matrix.Residual(a, x, b)
		if err != nil {
			return Result{}, err
		}
		residualNorm = scalar.Norm2(residual)
		result.History = append(result.History, residualNorm)
		result.Iterations = iteration
		if residualNorm <= target {
			result.Solution = append([]float64(nil), x...)
			result.Converged = true
			result.ResidualNorm = residualNorm
			return result, nil
		}
	}
	result.Solution = append([]float64(nil), x...)
	result.Converged = false
	result.ResidualNorm = residualNorm
	return result, nil
}
