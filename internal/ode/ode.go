// Package ode integrates initial value problems.
//
// Two integrators are offered. RK4 takes a fixed step and is the reference: given
// the same problem and the same step it produces the same trajectory every time.
// The Cash-Karp embedded pair takes an adaptive step, and the interesting part of
// an adaptive method is not the formula but the bookkeeping around a rejected
// step: a step whose error estimate is too large must leave both the time and the
// state exactly where they were before it was attempted.
package ode

import (
	"fmt"
	"math"
	"sort"

	"Numerion/internal/scalar"
)

// Method names one integrator.
type Method string

// The available integrators.
const (
	MethodRK4      Method = "rk4"
	MethodCashKarp Method = "cash-karp"
)

// Methods returns every supported integrator in report order.
func Methods() []Method { return []Method{MethodCashKarp, MethodRK4} }

// ParseMethod resolves an integrator name.
func ParseMethod(raw string) (Method, error) {
	for _, candidate := range Methods() {
		if string(candidate) == raw {
			return candidate, nil
		}
	}
	return "", fmt.Errorf("unsupported integrator %q", raw)
}

// Field is the right hand side of an initial value problem: given a time and a
// state it writes the derivative into out.
type Field func(t float64, y []float64, out []float64)

// Options controls one integration.
type Options struct {
	Step        float64
	Tolerance   float64
	MinStep     float64
	MaxSteps    int
	SampleEvery int
}

// Defaults returns the default options.
func Defaults() Options {
	return Options{Step: 0.05, Tolerance: 1e-8, MinStep: 1e-12, MaxSteps: 100000, SampleEvery: 1}
}

// Validate range checks the options.
func (o Options) Validate() error {
	if !(o.Step > 0) || !scalar.Finite(o.Step) {
		return fmt.Errorf("the step must be a positive real number, got %v", o.Step)
	}
	if !(o.Tolerance > 0) || !scalar.Finite(o.Tolerance) {
		return fmt.Errorf("the tolerance must be a positive real number, got %v", o.Tolerance)
	}
	if !(o.MinStep > 0) || o.MinStep > o.Step {
		return fmt.Errorf("the minimum step must be positive and no larger than the initial step")
	}
	if o.MaxSteps < 1 {
		return fmt.Errorf("the step budget must be at least 1, got %d", o.MaxSteps)
	}
	if o.SampleEvery < 1 {
		return fmt.Errorf("the sample interval must be at least 1, got %d", o.SampleEvery)
	}
	return nil
}

// Sample is one recorded point of a trajectory.
type Sample struct {
	T float64   `json:"t"`
	Y []float64 `json:"y"`
}

// Result is the outcome of one integration.
type Result struct {
	Method       Method    `json:"method"`
	Samples      []Sample  `json:"samples"`
	Final        []float64 `json:"final"`
	FinalT       float64   `json:"final_t"`
	Steps        int       `json:"accepted_steps"`
	Rejected     int       `json:"rejected_steps"`
	Evaluations  int       `json:"evaluations"`
	SmallestStep float64   `json:"smallest_step"`
	LargestStep  float64   `json:"largest_step"`
	Completed    bool      `json:"completed"`
	Explanation  string    `json:"explanation"`
}

// Integrate advances the problem from t0 to t1.
func Integrate(method Method, field Field, t0, t1 float64, y0 []float64, options Options) (Result, error) {
	if field == nil {
		return Result{}, fmt.Errorf("integration needs a right hand side")
	}
	if err := options.Validate(); err != nil {
		return Result{}, err
	}
	if len(y0) == 0 {
		return Result{}, fmt.Errorf("integration needs at least one state variable")
	}
	if !scalar.AllFinite(y0) {
		return Result{}, fmt.Errorf("the initial state carries a value that is not finite")
	}
	if !scalar.Finite(t0) || !scalar.Finite(t1) {
		return Result{}, fmt.Errorf("the time span must be finite, got %v to %v", t0, t1)
	}
	if t1 < t0 {
		return Result{}, fmt.Errorf("the time span must be increasing, got %v to %v", t0, t1)
	}
	switch method {
	case MethodRK4:
		return fixed(field, t0, t1, y0, options)
	case MethodCashKarp:
		return cashKarp(field, t0, t1, y0, options)
	default:
		return Result{}, fmt.Errorf("unsupported integrator %q", method)
	}
}

// finalise writes the explanation.
func (r *Result) finalise() {
	if r.Completed {
		r.Explanation = fmt.Sprintf("%s reached t=%s in %d accepted step(s) with %d rejection(s) and %d evaluation(s)",
			r.Method, scalar.Format(r.FinalT, 9), r.Steps, r.Rejected, r.Evaluations)
		return
	}
	r.Explanation = fmt.Sprintf("%s stopped at t=%s after %d accepted step(s) without reaching the end of the span",
		r.Method, scalar.Format(r.FinalT, 9), r.Steps)
}

// counter wraps a field so evaluations can be reported.
type counter struct {
	field Field
	calls int
}

func (c *counter) eval(t float64, y, out []float64) {
	c.calls++
	c.field(t, y, out)
}

// fixed runs classical fourth order Runge-Kutta at a constant step.
func fixed(field Field, t0, t1 float64, y0 []float64, options Options) (Result, error) {
	wrapped := &counter{field: field}
	n := len(y0)
	y := append([]float64(nil), y0...)
	result := Result{Method: MethodRK4, SmallestStep: options.Step, LargestStep: options.Step}
	result.Samples = append(result.Samples, Sample{T: t0, Y: append([]float64(nil), y...)})
	k1 := make([]float64, n)
	k2 := make([]float64, n)
	k3 := make([]float64, n)
	k4 := make([]float64, n)
	stage := make([]float64, n)
	t := t0
	for step := 1; step <= options.MaxSteps; step++ {
		h := options.Step
		if t+h > t1 {
			h = t1 - t
		}
		if h <= 0 {
			break
		}
		wrapped.eval(t, y, k1)
		for index := 0; index < n; index++ {
			stage[index] = y[index] + h/2*k1[index]
		}
		wrapped.eval(t+h/2, stage, k2)
		for index := 0; index < n; index++ {
			stage[index] = y[index] + h/2*k2[index]
		}
		wrapped.eval(t+h/2, stage, k3)
		for index := 0; index < n; index++ {
			stage[index] = y[index] + h*k3[index]
		}
		wrapped.eval(t+h, stage, k4)
		for index := 0; index < n; index++ {
			y[index] += h / 6 * (k1[index] + 2*k2[index] + 2*k3[index] + k4[index])
		}
		t += h
		result.Steps = step
		if !scalar.AllFinite(y) {
			return result, fmt.Errorf("the solution diverged at t=%v", t)
		}
		if step%options.SampleEvery == 0 || scalar.CloseDefault(t, t1) {
			result.Samples = append(result.Samples, Sample{T: t, Y: append([]float64(nil), y...)})
		}
		if scalar.Close(t, t1, 1e-14) {
			break
		}
	}
	result.FinalT = t
	result.Final = append([]float64(nil), y...)
	result.Evaluations = wrapped.calls
	result.Completed = scalar.Close(t, t1, 1e-9)
	if last := len(result.Samples) - 1; last >= 0 && result.Samples[last].T != t {
		result.Samples = append(result.Samples, Sample{T: t, Y: append([]float64(nil), y...)})
	}
	result.finalise()
	return result, nil
}

// cashKarp coefficients.
var (
	ckA = [6]float64{0, 1.0 / 5.0, 3.0 / 10.0, 3.0 / 5.0, 1, 7.0 / 8.0}
	ckB = [6][5]float64{
		{},
		{1.0 / 5.0},
		{3.0 / 40.0, 9.0 / 40.0},
		{3.0 / 10.0, -9.0 / 10.0, 6.0 / 5.0},
		{-11.0 / 54.0, 5.0 / 2.0, -70.0 / 27.0, 35.0 / 27.0},
		{1631.0 / 55296.0, 175.0 / 512.0, 575.0 / 13824.0, 44275.0 / 110592.0, 253.0 / 4096.0},
	}
	ckC5 = [6]float64{37.0 / 378.0, 0, 250.0 / 621.0, 125.0 / 594.0, 0, 512.0 / 1771.0}
	ckC4 = [6]float64{2825.0 / 27648.0, 0, 18575.0 / 48384.0, 13525.0 / 55296.0, 277.0 / 14336.0, 1.0 / 4.0}
)

// cashKarp runs the embedded fourth and fifth order pair with step control.
func cashKarp(field Field, t0, t1 float64, y0 []float64, options Options) (Result, error) {
	wrapped := &counter{field: field}
	n := len(y0)
	y := append([]float64(nil), y0...)
	candidate := make([]float64, n)
	stage := make([]float64, n)
	k := make([][]float64, 6)
	for index := range k {
		k[index] = make([]float64, n)
	}
	result := Result{Method: MethodCashKarp, SmallestStep: math.Inf(1)}
	result.Samples = append(result.Samples, Sample{T: t0, Y: append([]float64(nil), y...)})
	t := t0
	h := options.Step
	accepted := 0
	for attempt := 1; attempt <= options.MaxSteps; attempt++ {
		if scalar.Close(t, t1, 1e-14) || t >= t1 {
			break
		}
		if t+h > t1 {
			h = t1 - t
		}
		if h < options.MinStep {
			h = options.MinStep
		}
		for index := 0; index < 6; index++ {
			copy(stage, y)
			for previous := 0; previous < index; previous++ {
				factor := ckB[index][previous]
				if factor == 0 {
					continue
				}
				for component := 0; component < n; component++ {
					stage[component] += h * factor * k[previous][component]
				}
			}
			wrapped.eval(t+ckA[index]*h, stage, k[index])
		}
		errorNorm := 0.0
		for component := 0; component < n; component++ {
			fifth := 0.0
			fourth := 0.0
			for index := 0; index < 6; index++ {
				fifth += ckC5[index] * k[index][component]
				fourth += ckC4[index] * k[index][component]
			}
			candidate[component] = y[component] + h*fifth
			difference := math.Abs(h * (fifth - fourth))
			scale := options.Tolerance * (1 + math.Abs(y[component]))
			if ratio := difference / scale; ratio > errorNorm {
				errorNorm = ratio
			}
		}
		if !scalar.AllFinite(candidate) {
			return result, fmt.Errorf("the solution diverged at t=%v", t)
		}
		if errorNorm > 1 && h > options.MinStep {
			// The step is rejected: neither the time nor the state may move, and only
			// the step size is reduced before the next attempt.
			result.Rejected++
			h = math.Max(options.MinStep, h*math.Max(0.2, 0.9*math.Pow(1/errorNorm, 0.25)))
			continue
		}
		copy(y, candidate)
		t += h
		accepted++
		result.Steps = accepted
		if h < result.SmallestStep {
			result.SmallestStep = h
		}
		if h > result.LargestStep {
			result.LargestStep = h
		}
		if accepted%options.SampleEvery == 0 {
			result.Samples = append(result.Samples, Sample{T: t, Y: append([]float64(nil), y...)})
		}
		growth := 5.0
		if errorNorm > 0 {
			growth = math.Min(5.0, 0.9*math.Pow(1/errorNorm, 0.2))
		}
		if growth < 0.2 {
			growth = 0.2
		}
		h *= growth
	}
	result.FinalT = t
	result.Final = append([]float64(nil), y...)
	result.Evaluations = wrapped.calls
	result.Completed = scalar.Close(t, t1, 1e-9)
	if !scalar.Finite(result.SmallestStep) {
		result.SmallestStep = 0
	}
	if last := len(result.Samples) - 1; last >= 0 && result.Samples[last].T != t {
		result.Samples = append(result.Samples, Sample{T: t, Y: append([]float64(nil), y...)})
	}
	sort.SliceStable(result.Samples, func(a, b int) bool { return result.Samples[a].T < result.Samples[b].T })
	result.finalise()
	return result, nil
}

// LinearField returns the field of the constant coefficient system y' = A y.
func LinearField(rows [][]float64) (Field, error) {
	if len(rows) == 0 {
		return nil, fmt.Errorf("a linear system needs at least one row")
	}
	n := len(rows)
	flat := make([]float64, 0, n*n)
	for index, row := range rows {
		if len(row) != n {
			return nil, fmt.Errorf("row %d has %d entries, want %d for a square system", index, len(row), n)
		}
		if !scalar.AllFinite(row) {
			return nil, fmt.Errorf("row %d carries a value that is not finite", index)
		}
		flat = append(flat, row...)
	}
	return func(_ float64, y []float64, out []float64) {
		for row := 0; row < n; row++ {
			total := 0.0
			for col := 0; col < n; col++ {
				total += flat[row*n+col] * y[col]
			}
			out[row] = total
		}
	}, nil
}
