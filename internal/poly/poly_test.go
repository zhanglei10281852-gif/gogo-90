package poly

import (
	"math"
	"testing"
)

func mustNew(t *testing.T, coefficients []float64) *Polynomial {
	t.Helper()
	p, err := New(coefficients)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return p
}

func TestNewRefusesEmptyAndNonFiniteCoefficients(t *testing.T) {
	if _, err := New(nil); err == nil {
		t.Error("a polynomial needs at least one coefficient")
	}
	if _, err := New([]float64{1, math.NaN()}); err == nil {
		t.Error("a coefficient that is not finite must be refused")
	}
}

func TestNewCopiesAndTrimsTrailingZeros(t *testing.T) {
	coefficients := []float64{1, 2, 0, 0}
	p := mustNew(t, coefficients)
	if p.Degree() != 1 {
		t.Fatalf("degree = %d, want 1", p.Degree())
	}
	coefficients[0] = 99
	if p.Eval(0) != 1 {
		t.Fatalf("New kept a reference to the caller slice: p(0) = %v", p.Eval(0))
	}
	returned := p.Coefficients()
	returned[0] = 42
	if p.Eval(0) != 1 {
		t.Fatalf("Coefficients returned a view rather than a copy")
	}
	zero := mustNew(t, []float64{0, 0, 0})
	if zero.Degree() != 0 {
		t.Fatalf("the zero polynomial has degree %d, want 0", zero.Degree())
	}
}

func TestNilPolynomialHasNoDegree(t *testing.T) {
	var p *Polynomial
	if p.Degree() != -1 {
		t.Fatalf("a nil polynomial has degree %d, want -1", p.Degree())
	}
	if p.Coefficients() != nil {
		t.Error("a nil polynomial has no coefficients")
	}
}

func TestEvalUsesHornerCorrectly(t *testing.T) {
	// 1 + 2x + 3x^2 evaluated at 2 is 1 + 4 + 12 = 17.
	p := mustNew(t, []float64{1, 2, 3})
	if got := p.Eval(2); got != 17 {
		t.Fatalf("p(2) = %v, want 17", got)
	}
	if got := p.Eval(0); got != 1 {
		t.Fatalf("p(0) = %v, want 1", got)
	}
	if got := p.Leading(); got != 3 {
		t.Fatalf("leading coefficient = %v, want 3", got)
	}
}

func TestDerivativeAndAntiderivative(t *testing.T) {
	p := mustNew(t, []float64{5, 3, 0, 4}) // 5 + 3x + 4x^3
	derivative := p.Derivative()
	if derivative.Degree() != 2 {
		t.Fatalf("derivative degree = %d, want 2", derivative.Degree())
	}
	// 3 + 12x^2 at x=2 is 51.
	if got := derivative.Eval(2); got != 51 {
		t.Fatalf("p'(2) = %v, want 51", got)
	}
	constant := mustNew(t, []float64{7})
	if got := constant.Derivative().Eval(3); got != 0 {
		t.Fatalf("the derivative of a constant is zero, got %v", got)
	}
	antiderivative := p.Antiderivative()
	if antiderivative.Eval(0) != 0 {
		t.Errorf("the antiderivative must have no constant term, got %v", antiderivative.Eval(0))
	}
	if got := antiderivative.Derivative(); got.Eval(2) != p.Eval(2) {
		t.Errorf("differentiating the antiderivative gave %v, want %v", got.Eval(2), p.Eval(2))
	}
}

func TestIntegrateIsExact(t *testing.T) {
	// The integral of x^2 from 0 to 3 is 9.
	p := mustNew(t, []float64{0, 0, 1})
	if got := p.Integrate(0, 3); math.Abs(got-9) > 1e-12 {
		t.Fatalf("integral = %v, want 9", got)
	}
	// An odd function integrates to zero over a symmetric interval.
	odd := mustNew(t, []float64{0, 0, 0, 1})
	if got := odd.Integrate(-2, 2); math.Abs(got) > 1e-12 {
		t.Fatalf("integral = %v, want 0", got)
	}
	// Reversing the interval reverses the sign.
	if got := p.Integrate(3, 0); math.Abs(got+9) > 1e-12 {
		t.Fatalf("reversed integral = %v, want -9", got)
	}
}

func TestAddAndScale(t *testing.T) {
	left := mustNew(t, []float64{1, 2})
	right := mustNew(t, []float64{0, 0, 3})
	sum := left.Add(right)
	if sum.Degree() != 2 {
		t.Fatalf("sum degree = %d, want 2", sum.Degree())
	}
	if got := sum.Eval(1); got != 6 {
		t.Fatalf("sum(1) = %v, want 6", got)
	}
	scaled := left.Scale(-2)
	if got := scaled.Eval(1); got != -6 {
		t.Fatalf("scaled(1) = %v, want -6", got)
	}
	if got := left.Eval(1); got != 3 {
		t.Fatalf("Add or Scale modified the receiver: left(1) = %v", got)
	}
}

func TestDeflateRemovesALinearFactor(t *testing.T) {
	// (x-2)(x+3) = x^2 + x - 6.
	p := mustNew(t, []float64{-6, 1, 1})
	quotient := p.Deflate(2)
	if quotient.Degree() != 1 {
		t.Fatalf("quotient degree = %d, want 1", quotient.Degree())
	}
	// The quotient should be x + 3.
	if got := quotient.Eval(0); math.Abs(got-3) > 1e-12 {
		t.Fatalf("quotient(0) = %v, want 3", got)
	}
	if got := quotient.Eval(1); math.Abs(got-4) > 1e-12 {
		t.Fatalf("quotient(1) = %v, want 4", got)
	}
	constant := mustNew(t, []float64{5})
	if constant.Deflate(1) != nil {
		t.Error("deflating a constant leaves nothing")
	}
	linear := mustNew(t, []float64{-2, 1})
	reduced := linear.Deflate(2)
	if reduced == nil || reduced.Degree() != 0 {
		t.Fatalf("deflating a linear factor gives a constant, got %v", reduced)
	}
}

func TestStringRendersHighestDegreeFirst(t *testing.T) {
	if got := mustNew(t, []float64{6, -7, 0, 1}).String(); got != "1.000000x^3 - 7.000000x + 6.000000" {
		t.Fatalf("String = %q", got)
	}
	if got := mustNew(t, []float64{0}).String(); got != "0" {
		t.Fatalf("the zero polynomial renders as %q", got)
	}
	if got := mustNew(t, []float64{-1, -1}).String(); got != "-1.000000x - 1.000000" {
		t.Fatalf("String = %q", got)
	}
}

func TestNewtonRefinesASingleRoot(t *testing.T) {
	// x^2 - 2 has a root at the square root of two.
	p := mustNew(t, []float64{-2, 0, 1})
	options := DefaultRootOptions()
	options.Guess = 1
	report, err := Newton(p, options)
	if err != nil {
		t.Fatalf("Newton: %v", err)
	}
	if !report.Converged {
		t.Fatalf("Newton did not converge: %s", report.Explanation)
	}
	if math.Abs(report.Value-math.Sqrt2) > 1e-12 {
		t.Fatalf("root = %v, want %v", report.Value, math.Sqrt2)
	}
	if report.Residual > 1e-12 {
		t.Errorf("residual = %v", report.Residual)
	}
	if report.Explanation == "" {
		t.Error("a root report must explain itself")
	}
}

func TestNewtonRefusesConstantsAndBadOptions(t *testing.T) {
	if _, err := Newton(mustNew(t, []float64{3}), DefaultRootOptions()); err == nil {
		t.Error("a constant has no root to refine")
	}
	p := mustNew(t, []float64{-2, 0, 1})
	if _, err := Newton(p, RootOptions{Tolerance: 0, MaxIterations: 10}); err == nil {
		t.Error("a non-positive tolerance must be refused")
	}
	if _, err := Newton(p, RootOptions{Tolerance: 1e-9, MaxIterations: 0}); err == nil {
		t.Error("a zero iteration budget must be refused")
	}
}

func TestNewtonReportsFailureRatherThanGuessing(t *testing.T) {
	// x^2 + 1 has no real root, so the iteration must stop and say so.
	p := mustNew(t, []float64{1, 0, 1})
	options := DefaultRootOptions()
	options.MaxIterations = 20
	options.Guess = 1
	report, err := Newton(p, options)
	if err != nil {
		t.Fatalf("Newton: %v", err)
	}
	if report.Converged {
		t.Fatalf("x^2+1 has no real root, yet %v was accepted", report.Value)
	}
	if report.Iterations != 20 {
		t.Errorf("iterations = %d, want the whole budget", report.Iterations)
	}
}

func TestRealRootsFindsEveryRootOnce(t *testing.T) {
	// x^3 - 7x + 6 has roots 1, 2 and -3.
	p := mustNew(t, []float64{6, -7, 0, 1})
	reports, err := RealRoots(p, DefaultRootOptions())
	if err != nil {
		t.Fatalf("RealRoots: %v", err)
	}
	if len(reports) != 3 {
		t.Fatalf("found %d roots, want 3: %+v", len(reports), reports)
	}
	found := map[float64]bool{}
	for _, item := range reports {
		if !item.Converged {
			t.Errorf("root %v is reported as not converged", item.Value)
		}
		if item.Residual > 1e-8 {
			t.Errorf("root %v has residual %v against the original polynomial", item.Value, item.Residual)
		}
		for _, want := range []float64{1, 2, -3} {
			if math.Abs(item.Value-want) < 1e-8 {
				if found[want] {
					t.Errorf("root %v was reported twice", want)
				}
				found[want] = true
			}
		}
	}
	if len(found) != 3 {
		t.Fatalf("located roots %v, want 1, 2 and -3", reports)
	}
}

func TestRealRootsHandlesARepeatedRoot(t *testing.T) {
	// (x-2)^2 (x+1) = x^3 - 3x^2 + 4.
	p := mustNew(t, []float64{4, 0, -3, 1})
	reports, err := RealRoots(p, DefaultRootOptions())
	if err != nil {
		t.Fatalf("RealRoots: %v", err)
	}
	if len(reports) == 0 {
		t.Fatal("a cubic with real roots must yield at least one")
	}
	for _, item := range reports {
		if math.Abs(p.Eval(item.Value)) > 1e-6 {
			t.Errorf("reported root %v does not satisfy the polynomial: p = %v",
				item.Value, p.Eval(item.Value))
		}
	}
}

func TestRealRootsRefusesConstantsAndReportsFailure(t *testing.T) {
	if _, err := RealRoots(mustNew(t, []float64{3}), DefaultRootOptions()); err == nil {
		t.Error("a constant has no roots")
	}
	options := DefaultRootOptions()
	options.MaxIterations = 5
	if _, err := RealRoots(mustNew(t, []float64{1, 0, 1}), options); err == nil {
		t.Error("a polynomial with no real root must be reported as such")
	}
}

func TestLagrangeInterpolatesItsOwnNodes(t *testing.T) {
	xs := []float64{-1, 0, 2, 3}
	ys := []float64{5, 1, 11, 34}
	p, err := Lagrange(xs, ys)
	if err != nil {
		t.Fatalf("Lagrange: %v", err)
	}
	for index := range xs {
		if got := p.Eval(xs[index]); math.Abs(got-ys[index]) > 1e-9 {
			t.Fatalf("interpolant at %v is %v, want %v", xs[index], got, ys[index])
		}
	}
	if p.Degree() > len(xs)-1 {
		t.Errorf("interpolant degree = %d, want at most %d", p.Degree(), len(xs)-1)
	}
}

func TestLagrangeReproducesAPolynomialExactly(t *testing.T) {
	source := mustNew(t, []float64{1, -3, 2}) // 2x^2 - 3x + 1
	xs := []float64{-2, 0, 1}
	ys := make([]float64, len(xs))
	for index, x := range xs {
		ys[index] = source.Eval(x)
	}
	p, err := Lagrange(xs, ys)
	if err != nil {
		t.Fatalf("Lagrange: %v", err)
	}
	for _, x := range []float64{-5, -1, 0.5, 4} {
		if got := p.Eval(x); math.Abs(got-source.Eval(x)) > 1e-9 {
			t.Fatalf("interpolant at %v is %v, want %v", x, got, source.Eval(x))
		}
	}
}

func TestLagrangeRefusesBadNodes(t *testing.T) {
	if _, err := Lagrange([]float64{1, 2}, []float64{1}); err == nil {
		t.Error("mismatched lengths must be refused")
	}
	if _, err := Lagrange(nil, nil); err == nil {
		t.Error("an empty node set must be refused")
	}
	if _, err := Lagrange([]float64{1, 1}, []float64{1, 2}); err == nil {
		t.Error("a repeated abscissa must be refused")
	}
	if _, err := Lagrange([]float64{1, math.Inf(1)}, []float64{1, 2}); err == nil {
		t.Error("a node that is not finite must be refused")
	}
}
