package ode

import (
	"math"
	"testing"
)

// decay is y' = -y, whose solution from y(0)=1 is exp(-t).
func decay(_ float64, y []float64, out []float64) { out[0] = -y[0] }

// harmonic is the pair y0' = y1, y1' = -y0.
func harmonic(_ float64, y []float64, out []float64) {
	out[0] = y[1]
	out[1] = -y[0]
}

func TestParseMethod(t *testing.T) {
	for _, name := range []string{"rk4", "cash-karp"} {
		if _, err := ParseMethod(name); err != nil {
			t.Errorf("ParseMethod(%q): %v", name, err)
		}
	}
	if _, err := ParseMethod("euler"); err == nil {
		t.Error("an unsupported integrator must be refused")
	}
	if len(Methods()) != 2 {
		t.Errorf("Methods returned %d entries, want 2", len(Methods()))
	}
}

func TestOptionsValidation(t *testing.T) {
	if err := Defaults().Validate(); err != nil {
		t.Fatalf("the defaults must be valid: %v", err)
	}
	base := Defaults()
	cases := map[string]Options{}
	bad := base
	bad.Step = 0
	cases["zero step"] = bad
	bad = base
	bad.Step = math.NaN()
	cases["step is NaN"] = bad
	bad = base
	bad.Tolerance = 0
	cases["zero tolerance"] = bad
	bad = base
	bad.MinStep = base.Step * 10
	cases["minimum step above the initial step"] = bad
	bad = base
	bad.MaxSteps = 0
	cases["no step budget"] = bad
	bad = base
	bad.SampleEvery = 0
	cases["no sample interval"] = bad
	for name, options := range cases {
		if err := options.Validate(); err == nil {
			t.Errorf("%s must be refused", name)
		}
	}
}

func TestIntegrateRefusesMalformedProblems(t *testing.T) {
	if _, err := Integrate(MethodRK4, nil, 0, 1, []float64{1}, Defaults()); err == nil {
		t.Error("integration without a right hand side must be refused")
	}
	if _, err := Integrate(MethodRK4, decay, 0, 1, nil, Defaults()); err == nil {
		t.Error("an empty initial state must be refused")
	}
	if _, err := Integrate(MethodRK4, decay, 0, 1, []float64{math.NaN()}, Defaults()); err == nil {
		t.Error("an initial state holding NaN must be refused")
	}
	if _, err := Integrate(MethodRK4, decay, 1, 0, []float64{1}, Defaults()); err == nil {
		t.Error("a decreasing time span must be refused")
	}
	if _, err := Integrate(MethodRK4, decay, 0, math.Inf(1), []float64{1}, Defaults()); err == nil {
		t.Error("an infinite time span must be refused")
	}
	if _, err := Integrate(Method("euler"), decay, 0, 1, []float64{1}, Defaults()); err == nil {
		t.Error("an unsupported integrator must be refused")
	}
	options := Defaults()
	options.Step = 0
	if _, err := Integrate(MethodRK4, decay, 0, 1, []float64{1}, options); err == nil {
		t.Error("invalid options must be refused")
	}
}

func TestRK4MatchesTheExactDecay(t *testing.T) {
	options := Defaults()
	options.Step = 0.01
	result, err := Integrate(MethodRK4, decay, 0, 1, []float64{1}, options)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	if !result.Completed {
		t.Fatalf("the run did not reach the end of the span: %s", result.Explanation)
	}
	want := math.Exp(-1)
	if math.Abs(result.Final[0]-want) > 1e-9 {
		t.Fatalf("y(1) = %v, want %v", result.Final[0], want)
	}
	if math.Abs(result.FinalT-1) > 1e-12 {
		t.Errorf("final t = %v, want 1", result.FinalT)
	}
	if result.Evaluations != 4*result.Steps {
		t.Errorf("evaluations = %d for %d steps; RK4 takes four per step",
			result.Evaluations, result.Steps)
	}
	if result.Rejected != 0 {
		t.Errorf("a fixed step method rejects nothing, got %d", result.Rejected)
	}
}

func TestRK4ConvergesAtFourthOrder(t *testing.T) {
	options := Defaults()
	options.Step = 0.1
	coarse, err := Integrate(MethodRK4, decay, 0, 1, []float64{1}, options)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	options.Step = 0.05
	fine, err := Integrate(MethodRK4, decay, 0, 1, []float64{1}, options)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	want := math.Exp(-1)
	ratio := math.Abs(coarse.Final[0]-want) / math.Abs(fine.Final[0]-want)
	if ratio < 12 || ratio > 20 {
		t.Fatalf("halving the step changed the error by a factor of %v, want about 16", ratio)
	}
}

func TestRK4PreservesTheHarmonicAmplitude(t *testing.T) {
	options := Defaults()
	options.Step = 0.01
	period := 2 * math.Pi
	result, err := Integrate(MethodRK4, harmonic, 0, period, []float64{1, 0}, options)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	if math.Abs(result.Final[0]-1) > 1e-8 || math.Abs(result.Final[1]) > 1e-8 {
		t.Fatalf("after one period the state is %v, want [1 0]", result.Final)
	}
}

func TestCashKarpMatchesTheExactDecay(t *testing.T) {
	options := Defaults()
	options.Tolerance = 1e-10
	result, err := Integrate(MethodCashKarp, decay, 0, 1, []float64{1}, options)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	if !result.Completed {
		t.Fatalf("the run did not reach the end of the span: %s", result.Explanation)
	}
	want := math.Exp(-1)
	if math.Abs(result.Final[0]-want) > 1e-8 {
		t.Fatalf("y(1) = %v, want %v", result.Final[0], want)
	}
	if math.Abs(result.FinalT-1) > 1e-12 {
		t.Errorf("final t = %v, want 1", result.FinalT)
	}
	if result.Evaluations != 6*(result.Steps+result.Rejected) {
		t.Errorf("evaluations = %d for %d accepted and %d rejected step(s); the pair takes six per attempt",
			result.Evaluations, result.Steps, result.Rejected)
	}
}

func TestCashKarpKeepsTheHarmonicOnItsCircle(t *testing.T) {
	options := Defaults()
	options.Tolerance = 1e-10
	period := 2 * math.Pi
	result, err := Integrate(MethodCashKarp, harmonic, 0, period, []float64{1, 0}, options)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	if !result.Completed {
		t.Fatalf("the run did not complete: %s", result.Explanation)
	}
	for _, sample := range result.Samples {
		radius := math.Hypot(sample.Y[0], sample.Y[1])
		if math.Abs(radius-1) > 1e-6 {
			t.Fatalf("at t=%v the radius is %v, want 1", sample.T, radius)
		}
	}
	if math.Abs(result.Final[0]-1) > 1e-6 {
		t.Errorf("after one period y0 = %v, want 1", result.Final[0])
	}
}

func TestCashKarpSpendsFewerEvaluationsThanRK4AtTheSameAccuracy(t *testing.T) {
	options := Defaults()
	options.Tolerance = 1e-9
	adaptive, err := Integrate(MethodCashKarp, decay, 0, 5, []float64{1}, options)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	fixedOptions := Defaults()
	fixedOptions.Step = 0.001
	classical, err := Integrate(MethodRK4, decay, 0, 5, []float64{1}, fixedOptions)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	want := math.Exp(-5)
	if math.Abs(adaptive.Final[0]-want) > 1e-8 {
		t.Fatalf("the adaptive run is not accurate enough for the comparison: %v", adaptive.Final[0])
	}
	if math.Abs(classical.Final[0]-want) > 1e-8 {
		t.Fatalf("the fixed step run is not accurate enough for the comparison: %v", classical.Final[0])
	}
	if adaptive.Evaluations >= classical.Evaluations {
		t.Fatalf("the adaptive run took %d evaluations against the fixed step run's %d",
			adaptive.Evaluations, classical.Evaluations)
	}
}

func TestCashKarpStepRangeIsReported(t *testing.T) {
	options := Defaults()
	options.Tolerance = 1e-8
	result, err := Integrate(MethodCashKarp, decay, 0, 5, []float64{1}, options)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	if result.SmallestStep <= 0 || result.LargestStep < result.SmallestStep {
		t.Fatalf("step range = %v to %v", result.SmallestStep, result.LargestStep)
	}
	if result.LargestStep <= options.Step {
		t.Errorf("the controller should have grown the step past %v, largest was %v",
			options.Step, result.LargestStep)
	}
}

func TestSamplesStartAtTheInitialStateAndEndAtTheFinalOne(t *testing.T) {
	for _, method := range Methods() {
		options := Defaults()
		options.Step = 0.1
		options.SampleEvery = 3
		result, err := Integrate(method, decay, 0, 1, []float64{1}, options)
		if err != nil {
			t.Fatalf("%s: %v", method, err)
		}
		if len(result.Samples) < 2 {
			t.Fatalf("%s recorded %d sample(s)", method, len(result.Samples))
		}
		first := result.Samples[0]
		if first.T != 0 || first.Y[0] != 1 {
			t.Errorf("%s first sample = %+v, want the initial state", method, first)
		}
		last := result.Samples[len(result.Samples)-1]
		if math.Abs(last.T-result.FinalT) > 1e-12 {
			t.Errorf("%s last sample is at t=%v but the run ended at %v", method, last.T, result.FinalT)
		}
		for index := 1; index < len(result.Samples); index++ {
			if result.Samples[index].T < result.Samples[index-1].T {
				t.Fatalf("%s samples are out of order at index %d", method, index)
			}
		}
	}
}

func TestRunningOutOfStepsIsReportedRatherThanHidden(t *testing.T) {
	options := Defaults()
	options.Step = 0.001
	options.MaxSteps = 5
	result, err := Integrate(MethodRK4, decay, 0, 1, []float64{1}, options)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	if result.Completed {
		t.Fatal("five steps of one thousandth cannot cover a unit span")
	}
	if result.FinalT >= 1 {
		t.Errorf("final t = %v, want well short of 1", result.FinalT)
	}
	if result.Explanation == "" {
		t.Error("an incomplete run must explain itself")
	}
}

func TestIntegrationIsDeterministic(t *testing.T) {
	for _, method := range Methods() {
		options := Defaults()
		options.Step = 0.01
		first, err := Integrate(method, harmonic, 0, 2, []float64{1, 0}, options)
		if err != nil {
			t.Fatalf("%s: %v", method, err)
		}
		second, err := Integrate(method, harmonic, 0, 2, []float64{1, 0}, options)
		if err != nil {
			t.Fatalf("%s: %v", method, err)
		}
		if first.Steps != second.Steps || first.Evaluations != second.Evaluations {
			t.Fatalf("%s took different work on two runs", method)
		}
		for index := range first.Final {
			if first.Final[index] != second.Final[index] {
				t.Fatalf("%s produced different final states on two runs", method)
			}
		}
	}
}

func TestIntegrateDoesNotModifyTheInitialState(t *testing.T) {
	for _, method := range Methods() {
		y0 := []float64{1, 0}
		if _, err := Integrate(method, harmonic, 0, 1, y0, Defaults()); err != nil {
			t.Fatalf("%s: %v", method, err)
		}
		if y0[0] != 1 || y0[1] != 0 {
			t.Fatalf("%s modified the initial state: %v", method, y0)
		}
	}
}

func TestLinearFieldAppliesTheMatrix(t *testing.T) {
	field, err := LinearField([][]float64{{0, 1}, {-1, 0}})
	if err != nil {
		t.Fatalf("LinearField: %v", err)
	}
	out := make([]float64, 2)
	field(0, []float64{2, 3}, out)
	if out[0] != 3 || out[1] != -2 {
		t.Fatalf("field = %v, want [3 -2]", out)
	}
	// A rotation carries the initial state a quarter turn in a quarter period.
	result, err := Integrate(MethodCashKarp, field, 0, math.Pi/2, []float64{1, 0}, Defaults())
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	if math.Abs(result.Final[0]) > 1e-6 || math.Abs(result.Final[1]+1) > 1e-6 {
		t.Fatalf("after a quarter turn the state is %v, want about [0 -1]", result.Final)
	}
}

func TestLinearFieldRefusesMalformedMatrices(t *testing.T) {
	if _, err := LinearField(nil); err == nil {
		t.Error("an empty system must be refused")
	}
	if _, err := LinearField([][]float64{{1, 2}}); err == nil {
		t.Error("a non-square system must be refused")
	}
	if _, err := LinearField([][]float64{{1, math.NaN()}, {0, 1}}); err == nil {
		t.Error("a matrix holding NaN must be refused")
	}
}

func TestDivergenceIsReported(t *testing.T) {
	blow := func(_ float64, y []float64, out []float64) { out[0] = y[0] * y[0] * 1e100 }
	options := Defaults()
	options.Step = 1
	if _, err := Integrate(MethodRK4, blow, 0, 10, []float64{1e100}, options); err == nil {
		t.Error("a solution that leaves the reals must be reported")
	}
}
