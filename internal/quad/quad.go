// Package quad holds the quadrature rules.
//
// Four rules are offered because they fail differently. The trapezoid and Simpson
// rules on a uniform grid are cheap and predictable; Gauss-Legendre is exact for
// polynomials up to degree 2n-1 and so is the right answer for the polynomial
// integrands this toolkit uses most; adaptive Simpson is the only one that spends
// its effort where the integrand actually needs it. Every rule reports how many
// times it evaluated the integrand, because that is the number a caller trades
// against accuracy.
package quad

import (
	"fmt"
	"math"

	"Numerion/internal/scalar"
)

// Rule names one quadrature rule.
type Rule string

// The available rules.
const (
	RuleTrapezoid       Rule = "trapezoid"
	RuleSimpson         Rule = "simpson"
	RuleGaussLegendre   Rule = "gauss-legendre"
	RuleAdaptiveSimpson Rule = "adaptive-simpson"
)

// Rules returns every supported rule in report order.
func Rules() []Rule {
	return []Rule{RuleAdaptiveSimpson, RuleGaussLegendre, RuleSimpson, RuleTrapezoid}
}

// ParseRule resolves a rule name.
func ParseRule(raw string) (Rule, error) {
	for _, candidate := range Rules() {
		if string(candidate) == raw {
			return candidate, nil
		}
	}
	return "", fmt.Errorf("unsupported quadrature rule %q", raw)
}

// Options controls one quadrature.
type Options struct {
	Panels    int
	Nodes     int
	Tolerance float64
	MaxDepth  int
}

// Defaults returns the default options.
func Defaults() Options {
	return Options{Panels: 100, Nodes: 5, Tolerance: 1e-10, MaxDepth: 40}
}

// Result is the outcome of one quadrature.
type Result struct {
	Rule        Rule    `json:"rule"`
	Value       float64 `json:"value"`
	Low         float64 `json:"low"`
	High        float64 `json:"high"`
	Evaluations int     `json:"evaluations"`
	Panels      int     `json:"panels,omitempty"`
	Nodes       int     `json:"nodes,omitempty"`
	Depth       int     `json:"max_depth_reached,omitempty"`
	Estimate    float64 `json:"error_estimate,omitempty"`
	Converged   bool    `json:"converged"`
	Explanation string  `json:"explanation"`
}

// Integrand is a real function of one variable.
type Integrand func(float64) float64

// counted wraps an integrand so evaluations can be reported.
type counted struct {
	fn    Integrand
	calls int
}

func (c *counted) eval(x float64) float64 {
	c.calls++
	return c.fn(x)
}

// Integrate applies one rule over the interval.
func Integrate(rule Rule, fn Integrand, low, high float64, options Options) (Result, error) {
	if fn == nil {
		return Result{}, fmt.Errorf("quadrature needs an integrand")
	}
	if !scalar.Finite(low) || !scalar.Finite(high) {
		return Result{}, fmt.Errorf("the interval bounds must be finite, got %v and %v", low, high)
	}
	if high < low {
		return Result{}, fmt.Errorf("the interval must be increasing, got %v to %v", low, high)
	}
	wrapped := &counted{fn: fn}
	result := Result{Rule: rule, Low: low, High: high, Converged: true}
	switch rule {
	case RuleTrapezoid:
		if options.Panels < 1 {
			return Result{}, fmt.Errorf("the trapezoid rule needs at least 1 panel, got %d", options.Panels)
		}
		result.Value = trapezoid(wrapped, low, high, options.Panels)
		result.Panels = options.Panels
	case RuleSimpson:
		if options.Panels < 2 || options.Panels%2 != 0 {
			return Result{}, fmt.Errorf("Simpson's rule needs an even panel count of at least 2, got %d", options.Panels)
		}
		result.Value = simpson(wrapped, low, high, options.Panels)
		result.Panels = options.Panels
	case RuleGaussLegendre:
		nodes, weights, err := legendre(options.Nodes)
		if err != nil {
			return Result{}, err
		}
		result.Value = gauss(wrapped, low, high, nodes, weights)
		result.Nodes = options.Nodes
	case RuleAdaptiveSimpson:
		if !(options.Tolerance > 0) {
			return Result{}, fmt.Errorf("adaptive quadrature needs a positive tolerance, got %v", options.Tolerance)
		}
		if options.MaxDepth < 1 {
			return Result{}, fmt.Errorf("adaptive quadrature needs a positive depth limit, got %d", options.MaxDepth)
		}
		state := &adaptive{f: wrapped, tolerance: options.Tolerance, limit: options.MaxDepth, converged: true}
		result.Value = state.integrate(low, high, wrapped.eval(low), wrapped.eval((low+high)/2), wrapped.eval(high), 1)
		result.Depth = state.deepest
		result.Estimate = state.estimate
		result.Converged = state.converged
	default:
		return Result{}, fmt.Errorf("unsupported quadrature rule %q", rule)
	}
	result.Evaluations = wrapped.calls
	if !scalar.Finite(result.Value) {
		return result, fmt.Errorf("%s produced a value that is not finite", rule)
	}
	result.finalise()
	return result, nil
}

// finalise writes the explanation.
func (r *Result) finalise() {
	if r.Converged {
		r.Explanation = fmt.Sprintf("%s over [%s, %s] gives %s from %d evaluation(s)",
			r.Rule, scalar.Format(r.Low, 6), scalar.Format(r.High, 6),
			scalar.Format(r.Value, 12), r.Evaluations)
		return
	}
	r.Explanation = fmt.Sprintf("%s hit its depth limit over [%s, %s]; %s is reported with error estimate %s",
		r.Rule, scalar.Format(r.Low, 6), scalar.Format(r.High, 6),
		scalar.Format(r.Value, 12), scalar.Format(r.Estimate, 12))
}

// trapezoid applies the composite trapezoid rule.
func trapezoid(f *counted, low, high float64, panels int) float64 {
	if high == low {
		return 0
	}
	step := (high - low) / float64(panels)
	terms := make([]float64, 0, panels+1)
	terms = append(terms, f.eval(low)/2)
	for index := 1; index < panels; index++ {
		terms = append(terms, f.eval(low+step*float64(index)))
	}
	terms = append(terms, f.eval(high)/2)
	return step * scalar.Sum(terms)
}

// simpson applies the composite Simpson rule over an even number of panels.
func simpson(f *counted, low, high float64, panels int) float64 {
	if high == low {
		return 0
	}
	step := (high - low) / float64(panels)
	terms := make([]float64, 0, panels+1)
	terms = append(terms, f.eval(low))
	for index := 1; index < panels; index++ {
		weight := 2.0
		if index%2 == 1 {
			weight = 4.0
		}
		terms = append(terms, weight*f.eval(low+step*float64(index)))
	}
	terms = append(terms, f.eval(high))
	return step / 3 * scalar.Sum(terms)
}

// gauss applies a Gauss-Legendre rule mapped onto the interval.
func gauss(f *counted, low, high float64, nodes, weights []float64) float64 {
	if high == low {
		return 0
	}
	half := (high - low) / 2
	middle := (high + low) / 2
	terms := make([]float64, 0, len(nodes))
	for index := range nodes {
		terms = append(terms, weights[index]*f.eval(middle+half*nodes[index]))
	}
	return half * scalar.Sum(terms)
}

// legendre returns the nodes and weights of a Gauss-Legendre rule on [-1, 1].
// The tables are written out rather than computed, because a rule whose nodes are
// themselves the output of a root finder is a rule whose accuracy depends on that
// root finder.
func legendre(count int) ([]float64, []float64, error) {
	switch count {
	case 1:
		return []float64{0}, []float64{2}, nil
	case 2:
		a := 1 / math.Sqrt(3)
		return []float64{-a, a}, []float64{1, 1}, nil
	case 3:
		a := math.Sqrt(3.0 / 5.0)
		return []float64{-a, 0, a}, []float64{5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0}, nil
	case 4:
		a := math.Sqrt((3 - 2*math.Sqrt(6.0/5.0)) / 7)
		b := math.Sqrt((3 + 2*math.Sqrt(6.0/5.0)) / 7)
		wa := (18 + math.Sqrt(30)) / 36
		wb := (18 - math.Sqrt(30)) / 36
		return []float64{-b, -a, a, b}, []float64{wb, wa, wa, wb}, nil
	case 5:
		a := math.Sqrt(5-2*math.Sqrt(10.0/7.0)) / 3
		b := math.Sqrt(5+2*math.Sqrt(10.0/7.0)) / 3
		wa := (322 + 13*math.Sqrt(70)) / 900
		wb := (322 - 13*math.Sqrt(70)) / 900
		return []float64{-b, -a, 0, a, b}, []float64{wb, wa, 128.0 / 225.0, wa, wb}, nil
	default:
		return nil, nil, fmt.Errorf("Gauss-Legendre is tabulated for 1 to 5 nodes, got %d", count)
	}
}

// adaptive carries the state of one adaptive Simpson run.
type adaptive struct {
	f         *counted
	tolerance float64
	limit     int
	deepest   int
	estimate  float64
	converged bool
}

// integrate refines one panel. The whole-panel Simpson estimate is compared with
// the two-half estimate; the difference divided by fifteen is the Richardson error
// estimate for the finer value, and each half inherits half the tolerance so the
// error budget adds up to the one the caller asked for.
func (a *adaptive) integrate(low, high, fLow, fMiddle, fHigh float64, depth int) float64 {
	if depth > a.deepest {
		a.deepest = depth
	}
	middle := (low + high) / 2
	quarterLeft := (low + middle) / 2
	quarterRight := (middle + high) / 2
	fLeft := a.f.eval(quarterLeft)
	fRight := a.f.eval(quarterRight)
	whole := (high - low) / 6 * (fLow + 4*fMiddle + fHigh)
	halves := (high - low) / 12 * (fLow + 4*fLeft + 2*fMiddle + 4*fRight + fHigh)
	difference := math.Abs(halves - whole)
	if difference/15 <= a.tolerance {
		a.estimate += difference / 15
		return halves + (halves-whole)/15
	}
	if depth >= a.limit {
		a.converged = false
		a.estimate += difference / 15
		return halves + (halves-whole)/15
	}
	left := a.subdivide(low, middle, fLow, fLeft, fMiddle, depth+1)
	right := a.subdivide(middle, high, fMiddle, fRight, fHigh, depth+1)
	return left + right
}

// subdivide recurses into one half with half the error budget.
func (a *adaptive) subdivide(low, high, fLow, fMiddle, fHigh float64, depth int) float64 {
	previous := a.tolerance
	a.tolerance = previous / 2
	value := a.integrate(low, high, fLow, fMiddle, fHigh, depth)
	a.tolerance = previous
	return value
}
