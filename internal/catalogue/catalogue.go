// Package catalogue holds the closed set of named integrands and named initial
// value problems.
//
// Numerion does not parse expressions. A toolkit that evaluates a string handed
// to it on the command line has to answer questions about precedence, locale and
// injection that have nothing to do with numerics, so the functions it can
// integrate are a fixed table with a documented exact answer where one exists.
package catalogue

import (
	"fmt"
	"math"
	"sort"
	"strings"
)

// Integrand is one named function of a single variable.
type Integrand struct {
	Name        string
	Description string
	Fn          func(float64) float64
	// Exact returns the exact definite integral over [low, high] when one is known
	// in closed form, which is what makes a quadrature rule checkable.
	Exact func(low, high float64) (float64, bool)
}

// integrands is the closed table of named functions.
var integrands = map[string]Integrand{
	"sin": {
		Name:        "sin",
		Description: "sin(x)",
		Fn:          math.Sin,
		Exact: func(low, high float64) (float64, bool) {
			return math.Cos(low) - math.Cos(high), true
		},
	},
	"cos": {
		Name:        "cos",
		Description: "cos(x)",
		Fn:          math.Cos,
		Exact: func(low, high float64) (float64, bool) {
			return math.Sin(high) - math.Sin(low), true
		},
	},
	"exp": {
		Name:        "exp",
		Description: "exp(x)",
		Fn:          math.Exp,
		Exact: func(low, high float64) (float64, bool) {
			return math.Exp(high) - math.Exp(low), true
		},
	},
	"gauss": {
		Name:        "gauss",
		Description: "exp(-x^2)",
		Fn:          func(x float64) float64 { return math.Exp(-x * x) },
		Exact:       func(float64, float64) (float64, bool) { return 0, false },
	},
	"runge": {
		Name:        "runge",
		Description: "1/(1+25x^2), the Runge function",
		Fn:          func(x float64) float64 { return 1 / (1 + 25*x*x) },
		Exact: func(low, high float64) (float64, bool) {
			return (math.Atan(5*high) - math.Atan(5*low)) / 5, true
		},
	},
	"peak": {
		Name:        "peak",
		Description: "1/(1e-4+x^2), a narrow peak at the origin",
		Fn:          func(x float64) float64 { return 1 / (1e-4 + x*x) },
		Exact: func(low, high float64) (float64, bool) {
			a := 1e-2
			return (math.Atan(high/a) - math.Atan(low/a)) / a, true
		},
	},
}

// Integrands returns every named function in name order.
func Integrands() []string {
	names := make([]string, 0, len(integrands))
	for name := range integrands {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

// LookupIntegrand resolves a named function.
func LookupIntegrand(name string) (Integrand, error) {
	item, ok := integrands[name]
	if !ok {
		return Integrand{}, fmt.Errorf("unknown integrand %q; the catalogue holds %s",
			name, strings.Join(Integrands(), ", "))
	}
	return item, nil
}

// System is one named initial value problem.
type System struct {
	Name        string
	Description string
	Dimension   int
	Field       func(t float64, y []float64, out []float64)
	// Exact returns the closed form solution at t when one is known.
	Exact func(t float64, y0 []float64) ([]float64, bool)
}

// systems is the closed table of named initial value problems.
var systems = map[string]System{
	"decay": {
		Name:        "decay",
		Description: "y' = -y",
		Dimension:   1,
		Field: func(_ float64, y []float64, out []float64) {
			out[0] = -y[0]
		},
		Exact: func(t float64, y0 []float64) ([]float64, bool) {
			return []float64{y0[0] * math.Exp(-t)}, true
		},
	},
	"harmonic": {
		Name:        "harmonic",
		Description: "y'' = -y, written as a first order pair",
		Dimension:   2,
		Field: func(_ float64, y []float64, out []float64) {
			out[0] = y[1]
			out[1] = -y[0]
		},
		Exact: func(t float64, y0 []float64) ([]float64, bool) {
			return []float64{
				y0[0]*math.Cos(t) + y0[1]*math.Sin(t),
				-y0[0]*math.Sin(t) + y0[1]*math.Cos(t),
			}, true
		},
	},
	"logistic": {
		Name:        "logistic",
		Description: "y' = y(1-y)",
		Dimension:   1,
		Field: func(_ float64, y []float64, out []float64) {
			out[0] = y[0] * (1 - y[0])
		},
		Exact: func(t float64, y0 []float64) ([]float64, bool) {
			if y0[0] == 0 {
				return []float64{0}, true
			}
			ratio := (1 - y0[0]) / y0[0]
			return []float64{1 / (1 + ratio*math.Exp(-t))}, true
		},
	},
	"stiff": {
		Name:        "stiff",
		Description: "y' = -50(y - cos t), which forces an adaptive step to shrink at the start",
		Dimension:   1,
		Field: func(t float64, y []float64, out []float64) {
			out[0] = -50 * (y[0] - math.Cos(t))
		},
		Exact: func(float64, []float64) ([]float64, bool) { return nil, false },
	},
}

// Systems returns every named system in name order.
func Systems() []string {
	names := make([]string, 0, len(systems))
	for name := range systems {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

// LookupSystem resolves a named initial value problem.
func LookupSystem(name string) (System, error) {
	item, ok := systems[name]
	if !ok {
		return System{}, fmt.Errorf("unknown system %q; the catalogue holds %s",
			name, strings.Join(Systems(), ", "))
	}
	return item, nil
}
