package ode

import (
	"math"
	"testing"
)

// stiff is y' = -50(y - cos t). Its fast initial transient forces the step
// controller to reject a few attempts before it settles, which is exactly the path
// this file covers.
func stiff(t float64, y []float64, out []float64) {
	out[0] = -50 * (y[0] - math.Cos(t))
}

// TestCashKarpRecoversFromARejectedStep covers the rejection path of the step
// controller. A rejected attempt has to be followed by a smaller step, so the run
// makes progress instead of retrying the same failure until its budget is gone.
func TestCashKarpRecoversFromARejectedStep(t *testing.T) {
	options := Defaults()
	options.Step = 0.05
	options.Tolerance = 1e-8
	options.MaxSteps = 100000
	result, err := Integrate(MethodCashKarp, stiff, 0, 2, []float64{0}, options)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	if result.Rejected == 0 {
		t.Skip("this problem no longer exercises the rejection path")
	}
	if !result.Completed {
		t.Fatalf("the run stopped at t=%v after %d accepted and %d rejected step(s): %s",
			result.FinalT, result.Steps, result.Rejected, result.Explanation)
	}
	if math.Abs(result.FinalT-2) > 1e-9 {
		t.Fatalf("final t = %v, want 2", result.FinalT)
	}
	// Rejections are the exception, not the rule: a controller that halves the step
	// after a failure needs only a handful of them.
	if result.Rejected > result.Steps {
		t.Errorf("%d rejected step(s) against %d accepted; the controller is not settling",
			result.Rejected, result.Steps)
	}
	if result.SmallestStep >= options.Step {
		t.Errorf("smallest step = %v; a rejection must shrink the step below the initial %v",
			result.SmallestStep, options.Step)
	}
}

// TestCashKarpRejectionShrinksTheStep states the controller rule directly: after a
// rejected attempt the next attempt must be strictly smaller. It is checked here
// through the reported step range on a run that is forced to reject by starting
// from a step far too large for the problem.
func TestCashKarpRejectionShrinksTheStep(t *testing.T) {
	options := Defaults()
	options.Step = 0.5
	options.Tolerance = 1e-10
	options.MaxSteps = 100000
	result, err := Integrate(MethodCashKarp, stiff, 0, 1, []float64{0}, options)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	if !result.Completed {
		t.Fatalf("the run stopped at t=%v after %d accepted and %d rejected step(s): %s",
			result.FinalT, result.Steps, result.Rejected, result.Explanation)
	}
	if result.LargestStep > options.Step {
		t.Errorf("largest step = %v, above the initial %v", result.LargestStep, options.Step)
	}
	if result.SmallestStep >= options.Step {
		t.Errorf("smallest step = %v; the controller never shrank the step", result.SmallestStep)
	}
}

// TestCashKarpMeetsItsToleranceOnTheStiffProblem closes the loop: the point of
// rejecting a step is to keep the answer accurate, so the adaptive run has to agree
// with a fine fixed step reference.
func TestCashKarpMeetsItsToleranceOnTheStiffProblem(t *testing.T) {
	options := Defaults()
	options.Step = 0.05
	options.Tolerance = 1e-9
	options.MaxSteps = 200000
	adaptive, err := Integrate(MethodCashKarp, stiff, 0, 2, []float64{0}, options)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	if !adaptive.Completed {
		t.Fatalf("the adaptive run stopped at t=%v: %s", adaptive.FinalT, adaptive.Explanation)
	}
	reference := Defaults()
	reference.Step = 1e-5
	reference.MaxSteps = 1000000
	fixedRun, err := Integrate(MethodRK4, stiff, 0, 2, []float64{0}, reference)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	if !fixedRun.Completed {
		t.Fatalf("the reference run stopped at t=%v", fixedRun.FinalT)
	}
	if math.Abs(adaptive.Final[0]-fixedRun.Final[0]) > 1e-6 {
		t.Fatalf("the adaptive run gives %v against the reference %v",
			adaptive.Final[0], fixedRun.Final[0])
	}
}

// TestCashKarpDoesNotSpendItsWholeBudgetOnRejections is the plainest statement of
// the failure mode: a controller that does not reduce the step after a rejection
// burns every attempt it is given and never reaches the end of the span.
func TestCashKarpDoesNotSpendItsWholeBudgetOnRejections(t *testing.T) {
	options := Defaults()
	options.Step = 0.05
	options.Tolerance = 1e-8
	options.MaxSteps = 500
	result, err := Integrate(MethodCashKarp, stiff, 0, 2, []float64{0}, options)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	if result.Steps+result.Rejected >= options.MaxSteps {
		t.Fatalf("the run used all %d attempts (%d accepted, %d rejected) and reached only t=%v",
			options.MaxSteps, result.Steps, result.Rejected, result.FinalT)
	}
	if !result.Completed {
		t.Fatalf("the run did not complete: %s", result.Explanation)
	}
}
