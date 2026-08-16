package linsolve

import (
	"errors"
	"math"
	"testing"

	"Numerion/internal/matrix"
)

func mustMatrix(t *testing.T, rows [][]float64) *matrix.Matrix {
	t.Helper()
	m, err := matrix.FromRows(rows)
	if err != nil {
		t.Fatalf("FromRows: %v", err)
	}
	return m
}

// spd is a symmetric positive definite tridiagonal matrix whose solution for the
// right hand side below is the vector of all fives.
func spd(t *testing.T) (*matrix.Matrix, []float64, []float64) {
	t.Helper()
	a := mustMatrix(t, [][]float64{
		{4, -1, 0, 0},
		{-1, 4, -1, 0},
		{0, -1, 4, -1},
		{0, 0, -1, 4},
	})
	return a, []float64{15, 10, 10, 15}, []float64{5, 5, 5, 5}
}

func TestParseMethod(t *testing.T) {
	for _, name := range []string{"cg", "jacobi", "gauss-seidel"} {
		if _, err := ParseMethod(name); err != nil {
			t.Errorf("ParseMethod(%q): %v", name, err)
		}
	}
	if _, err := ParseMethod("sor"); err == nil {
		t.Error("an unsupported method must be refused")
	}
	if len(Methods()) != 3 {
		t.Errorf("Methods returned %d entries, want 3", len(Methods()))
	}
}

func TestOptionsValidation(t *testing.T) {
	if err := Defaults().Validate(); err != nil {
		t.Fatalf("the defaults must be valid: %v", err)
	}
	bad := []Options{
		{Tolerance: 0, MaxIterations: 10},
		{Tolerance: -1, MaxIterations: 10},
		{Tolerance: math.NaN(), MaxIterations: 10},
		{Tolerance: 1e-8, MaxIterations: 0},
	}
	for _, options := range bad {
		if err := options.Validate(); err == nil {
			t.Errorf("options %+v must be refused", options)
		}
	}
}

func TestEveryMethodSolvesTheSymmetricSystem(t *testing.T) {
	a, b, want := spd(t)
	for _, method := range Methods() {
		options := Defaults()
		options.MaxIterations = 5000
		result, err := Solve(method, a, b, options)
		if err != nil {
			t.Fatalf("%s: %v", method, err)
		}
		if !result.Converged {
			t.Fatalf("%s did not converge: %s", method, result.Explanation)
		}
		for index := range want {
			if math.Abs(result.Solution[index]-want[index]) > 1e-7 {
				t.Fatalf("%s solution = %v, want %v", method, result.Solution, want)
			}
		}
		// The stopping test is scaled by the norm of the right hand side, so the
		// accepted residual is the tolerance times that scale.
		target := options.Tolerance * math.Max(1, scalarNorm(b))
		if result.ResidualNorm > target {
			t.Errorf("%s residual norm = %v, above the scaled target %v",
				method, result.ResidualNorm, target)
		}
		if len(result.History) != result.Iterations+1 {
			t.Errorf("%s history has %d entries for %d iteration(s)",
				method, len(result.History), result.Iterations)
		}
		if result.Explanation == "" {
			t.Errorf("%s produced no explanation", method)
		}
	}
}

func TestConjugateGradientFinishesWithinTheDimension(t *testing.T) {
	a, b, _ := spd(t)
	result, err := Solve(MethodCG, a, b, Defaults())
	if err != nil {
		t.Fatalf("Solve: %v", err)
	}
	if result.Iterations > a.Rows() {
		t.Fatalf("the conjugate gradient method took %d iterations on a %d dimensional system",
			result.Iterations, a.Rows())
	}
}

func TestGaussSeidelBeatsJacobiOnIterationCount(t *testing.T) {
	a, b, _ := spd(t)
	options := Defaults()
	options.MaxIterations = 5000
	jacobi, err := Solve(MethodJacobi, a, b, options)
	if err != nil {
		t.Fatalf("jacobi: %v", err)
	}
	seidel, err := Solve(MethodGaussSeidel, a, b, options)
	if err != nil {
		t.Fatalf("gauss-seidel: %v", err)
	}
	if seidel.Iterations >= jacobi.Iterations {
		t.Fatalf("gauss-seidel took %d iterations against jacobi's %d; the in-place update should be faster",
			seidel.Iterations, jacobi.Iterations)
	}
}

func TestAlreadySolvedSystemNeedsNoIterations(t *testing.T) {
	a := mustMatrix(t, [][]float64{{2, 0}, {0, 2}})
	for _, method := range Methods() {
		result, err := Solve(method, a, []float64{0, 0}, Defaults())
		if err != nil {
			t.Fatalf("%s: %v", method, err)
		}
		if !result.Converged || result.Iterations != 0 {
			t.Fatalf("%s took %d iteration(s) on a zero right hand side", method, result.Iterations)
		}
	}
}

func TestReachingTheIterationLimitIsReportedAsAnError(t *testing.T) {
	a, b, _ := spd(t)
	options := Defaults()
	options.MaxIterations = 1
	options.Tolerance = 1e-14
	result, err := Solve(MethodJacobi, a, b, options)
	if err == nil {
		t.Fatal("a solver that ran out of iterations must report it")
	}
	var notConverged *ErrNotConverged
	if !errors.As(err, &notConverged) {
		t.Fatalf("error is %T, want *ErrNotConverged", err)
	}
	if notConverged.Iterations != 1 || notConverged.Method != MethodJacobi {
		t.Errorf("error carries %+v", notConverged)
	}
	if result.Converged {
		t.Error("the reported result must not claim convergence")
	}
	if len(result.Solution) != len(b) {
		t.Errorf("the last iterate must still be returned, got %v", result.Solution)
	}
	if result.Explanation == "" {
		t.Error("a non-converged result must explain itself")
	}
	if notConverged.Error() == "" {
		t.Error("the error must render")
	}
}

func TestSolveRefusesMalformedInput(t *testing.T) {
	a, b, _ := spd(t)
	if _, err := Solve(MethodCG, a, b, Options{Tolerance: 0, MaxIterations: 10}); err == nil {
		t.Error("invalid options must be refused")
	}
	oblong := mustMatrix(t, [][]float64{{1, 2, 3}})
	if _, err := Solve(MethodCG, oblong, []float64{1}, Defaults()); err == nil {
		t.Error("a non-square matrix must be refused")
	}
	if _, err := Solve(MethodCG, a, []float64{1}, Defaults()); err == nil {
		t.Error("a right hand side of the wrong length must be refused")
	}
	if _, err := Solve(MethodCG, a, []float64{1, 2, 3, math.NaN()}, Defaults()); err == nil {
		t.Error("a right hand side holding NaN must be refused")
	}
	if _, err := Solve(Method("sor"), a, b, Defaults()); err == nil {
		t.Error("an unsupported method must be refused")
	}
}

func TestResidualHistoryIsMonotoneForTheSymmetricSystem(t *testing.T) {
	a, b, _ := spd(t)
	options := Defaults()
	options.MaxIterations = 5000
	result, err := Solve(MethodGaussSeidel, a, b, options)
	if err != nil {
		t.Fatalf("Solve: %v", err)
	}
	for index := 1; index < len(result.History); index++ {
		if result.History[index] > result.History[index-1] {
			t.Fatalf("residual grew from %v to %v at step %d",
				result.History[index-1], result.History[index], index)
		}
	}
}

func TestIterativeSolutionSatisfiesTheSystem(t *testing.T) {
	a, b, _ := spd(t)
	options := Defaults()
	options.MaxIterations = 5000
	result, err := Solve(MethodCG, a, b, options)
	if err != nil {
		t.Fatalf("Solve: %v", err)
	}
	residual, err := matrix.Residual(a, result.Solution, b)
	if err != nil {
		t.Fatalf("Residual: %v", err)
	}
	for index, value := range residual {
		if math.Abs(value) > 1e-8 {
			t.Fatalf("residual component %d is %v", index, value)
		}
	}
}

// scalarNorm is the Euclidean norm, restated in the test so the expectation does
// not depend on the package under test.
func scalarNorm(values []float64) float64 {
	total := 0.0
	for _, value := range values {
		total += value * value
	}
	return math.Sqrt(total)
}
