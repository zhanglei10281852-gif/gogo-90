// Package poly holds real polynomials in the monomial basis.
//
// Coefficients are stored lowest degree first, which makes Horner evaluation a
// backward loop and keeps the index equal to the exponent everywhere in the
// package. Roots are found by Newton iteration followed by synthetic division, so
// each root is removed before the next is sought and a double root does not get
// reported twice.
package poly

import (
	"fmt"
	"math"

	"Numerion/internal/scalar"
)

// Polynomial is a real polynomial, coefficients lowest degree first.
type Polynomial struct {
	coefficients []float64
}

// New builds a polynomial from coefficients given lowest degree first. The input
// is copied and trailing zeros are dropped so the degree is honest.
func New(coefficients []float64) (*Polynomial, error) {
	if len(coefficients) == 0 {
		return nil, fmt.Errorf("a polynomial needs at least one coefficient")
	}
	if !scalar.AllFinite(coefficients) {
		return nil, fmt.Errorf("a polynomial coefficient is not finite")
	}
	trimmed := append([]float64(nil), coefficients...)
	for len(trimmed) > 1 && trimmed[len(trimmed)-1] == 0 {
		trimmed = trimmed[:len(trimmed)-1]
	}
	return &Polynomial{coefficients: trimmed}, nil
}

// Coefficients returns a copy of the coefficients, lowest degree first.
func (p *Polynomial) Coefficients() []float64 {
	if p == nil {
		return nil
	}
	return append([]float64(nil), p.coefficients...)
}

// Degree is the degree of the polynomial. A nil polynomial has degree -1, which
// is what lets a deflation loop stop without a special case at the call site.
func (p *Polynomial) Degree() int {
	if p == nil || len(p.coefficients) == 0 {
		return -1
	}
	return len(p.coefficients) - 1
}

// Leading is the coefficient of the highest power.
func (p *Polynomial) Leading() float64 {
	if p.Degree() < 0 {
		return 0
	}
	return p.coefficients[len(p.coefficients)-1]
}

// Eval evaluates the polynomial by Horner's rule.
func (p *Polynomial) Eval(x float64) float64 {
	if p.Degree() < 0 {
		return 0
	}
	total := p.coefficients[len(p.coefficients)-1]
	for index := len(p.coefficients) - 2; index >= 0; index-- {
		total = total*x + p.coefficients[index]
	}
	return total
}

// Derivative returns the derivative.
func (p *Polynomial) Derivative() *Polynomial {
	if p.Degree() < 1 {
		zero, _ := New([]float64{0})
		return zero
	}
	out := make([]float64, len(p.coefficients)-1)
	for index := 1; index < len(p.coefficients); index++ {
		out[index-1] = p.coefficients[index] * float64(index)
	}
	derivative, _ := New(out)
	return derivative
}

// Antiderivative returns the antiderivative with zero constant term.
func (p *Polynomial) Antiderivative() *Polynomial {
	out := make([]float64, len(p.coefficients)+1)
	for index, coefficient := range p.coefficients {
		out[index+1] = coefficient / float64(index+1)
	}
	antiderivative, _ := New(out)
	return antiderivative
}

// Integrate returns the exact definite integral over the interval, which is what
// the quadrature rules in package quad are checked against.
func (p *Polynomial) Integrate(low, high float64) float64 {
	antiderivative := p.Antiderivative()
	return antiderivative.Eval(high) - antiderivative.Eval(low)
}

// Add returns the sum of two polynomials.
func (p *Polynomial) Add(other *Polynomial) *Polynomial {
	length := len(p.coefficients)
	if len(other.coefficients) > length {
		length = len(other.coefficients)
	}
	out := make([]float64, length)
	for index := range out {
		if index < len(p.coefficients) {
			out[index] += p.coefficients[index]
		}
		if index < len(other.coefficients) {
			out[index] += other.coefficients[index]
		}
	}
	sum, _ := New(out)
	return sum
}

// Scale returns the polynomial multiplied by a constant.
func (p *Polynomial) Scale(factor float64) *Polynomial {
	out := make([]float64, len(p.coefficients))
	for index, coefficient := range p.coefficients {
		out[index] = coefficient * factor
	}
	scaled, _ := New(out)
	return scaled
}

// Deflate divides the polynomial by the linear factor x-root using synthetic
// division and returns the quotient, discarding the remainder. A degree one
// polynomial deflates to a constant, and a constant deflates to nothing at all,
// which is reported as a nil quotient.
func (p *Polynomial) Deflate(root float64) *Polynomial {
	if p.Degree() < 1 {
		return nil
	}
	quotient := make([]float64, len(p.coefficients)-1)
	carry := p.coefficients[len(p.coefficients)-1]
	for index := len(p.coefficients) - 2; index >= 1; index-- {
		quotient[index] = carry
		carry = p.coefficients[index] + carry*root
	}
	quotient[0] = carry
	out, err := New(quotient)
	if err != nil {
		return nil
	}
	return out
}

// String renders the polynomial for reports, highest degree first.
func (p *Polynomial) String() string {
	if p.Degree() < 0 {
		return "0"
	}
	if p.Degree() == 0 && p.coefficients[0] == 0 {
		return "0"
	}
	out := ""
	for index := len(p.coefficients) - 1; index >= 0; index-- {
		coefficient := p.coefficients[index]
		if coefficient == 0 && len(p.coefficients) > 1 {
			continue
		}
		term := scalar.Format(math.Abs(coefficient), 6)
		switch index {
		case 0:
		case 1:
			term += "x"
		default:
			term += fmt.Sprintf("x^%d", index)
		}
		switch {
		case out == "" && coefficient < 0:
			out = "-" + term
		case out == "":
			out = term
		case coefficient < 0:
			out += " - " + term
		default:
			out += " + " + term
		}
	}
	if out == "" {
		return "0"
	}
	return out
}

// RootReport is one located real root.
type RootReport struct {
	Value       float64 `json:"value"`
	Iterations  int     `json:"iterations"`
	Residual    float64 `json:"residual"`
	Converged   bool    `json:"converged"`
	Explanation string  `json:"explanation"`
}

// RootOptions controls the search.
type RootOptions struct {
	Tolerance     float64
	MaxIterations int
	Guess         float64
}

// DefaultRootOptions returns the default search options.
func DefaultRootOptions() RootOptions {
	return RootOptions{Tolerance: 1e-12, MaxIterations: 200, Guess: 0}
}

// Newton refines a single root from a starting guess.
func Newton(p *Polynomial, options RootOptions) (RootReport, error) {
	if p.Degree() < 1 {
		return RootReport{}, fmt.Errorf("a constant polynomial has no root to refine")
	}
	if !(options.Tolerance > 0) {
		return RootReport{}, fmt.Errorf("tolerance must be positive, got %v", options.Tolerance)
	}
	if options.MaxIterations < 1 {
		return RootReport{}, fmt.Errorf("max iterations must be at least 1, got %d", options.MaxIterations)
	}
	derivative := p.Derivative()
	x := options.Guess
	report := RootReport{Value: x}
	for iteration := 1; iteration <= options.MaxIterations; iteration++ {
		value := p.Eval(x)
		slope := derivative.Eval(x)
		if slope == 0 {
			// A stationary point is not a place from which Newton can step, so the
			// guess is nudged rather than divided by zero.
			x += options.Tolerance * 10
			continue
		}
		step := value / slope
		x -= step
		report.Iterations = iteration
		report.Value = x
		report.Residual = math.Abs(p.Eval(x))
		if math.Abs(step) <= options.Tolerance*math.Max(1, math.Abs(x)) {
			report.Converged = true
			break
		}
		if !scalar.Finite(x) {
			return RootReport{}, fmt.Errorf("Newton iteration diverged from guess %v", options.Guess)
		}
	}
	if report.Converged {
		report.Explanation = fmt.Sprintf("root %s found in %d iteration(s), residual %s",
			scalar.Format(report.Value, 9), report.Iterations, scalar.Format(report.Residual, 12))
	} else {
		report.Explanation = fmt.Sprintf("no root within tolerance after %d iteration(s), last residual %s",
			report.Iterations, scalar.Format(report.Residual, 12))
	}
	return report, nil
}

// RealRoots locates the real roots by repeated Newton refinement and deflation.
// Each accepted root is divided out before the next search, so a repeated root is
// reported once per multiplicity and never more.
func RealRoots(p *Polynomial, options RootOptions) ([]RootReport, error) {
	if p.Degree() < 1 {
		return nil, fmt.Errorf("a constant polynomial has no roots")
	}
	out := []RootReport{}
	working := p
	guesses := []float64{options.Guess, 1, -1, 2, -2, 0.5, -0.5, 10, -10}
	for working.Degree() >= 1 {
		found := false
		for _, guess := range guesses {
			attempt := options
			attempt.Guess = guess
			report, err := Newton(working, attempt)
			if err != nil {
				return nil, err
			}
			if !report.Converged {
				continue
			}
			// The residual is measured against the original polynomial, because a
			// deflated quotient can accept a value the original does not.
			report.Residual = math.Abs(p.Eval(report.Value))
			out = append(out, report)
			working = working.Deflate(report.Value)
			found = true
			break
		}
		if !found {
			break
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("no real root found from any starting guess")
	}
	return out, nil
}

// Lagrange builds the interpolating polynomial through distinct sample points.
func Lagrange(xs, ys []float64) (*Polynomial, error) {
	if len(xs) != len(ys) {
		return nil, fmt.Errorf("interpolation needs matching lengths, got %d and %d", len(xs), len(ys))
	}
	if len(xs) == 0 {
		return nil, fmt.Errorf("interpolation needs at least one point")
	}
	if !scalar.AllFinite(xs) || !scalar.AllFinite(ys) {
		return nil, fmt.Errorf("interpolation data carries a value that is not finite")
	}
	for i := range xs {
		for j := i + 1; j < len(xs); j++ {
			if xs[i] == xs[j] {
				return nil, fmt.Errorf("interpolation nodes %d and %d share the abscissa %v", i, j, xs[i])
			}
		}
	}
	total, _ := New([]float64{0})
	for i := range xs {
		basis, _ := New([]float64{1})
		denominator := 1.0
		for j := range xs {
			if i == j {
				continue
			}
			basis = basis.multiplyLinear(-xs[j])
			denominator *= xs[i] - xs[j]
		}
		total = total.Add(basis.Scale(ys[i] / denominator))
	}
	return total, nil
}

// multiplyLinear multiplies by x+constant.
func (p *Polynomial) multiplyLinear(constant float64) *Polynomial {
	out := make([]float64, len(p.coefficients)+1)
	for index, coefficient := range p.coefficients {
		out[index+1] += coefficient
		out[index] += coefficient * constant
	}
	product, _ := New(out)
	return product
}
