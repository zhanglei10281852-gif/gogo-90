package quad

import (
	"math"
	"testing"
)

// cubic is 3x^2 - 2x + 1, whose integral over [0, 2] is 8 - 4 + 2 = 6.
func cubic(x float64) float64 { return 3*x*x - 2*x + 1 }

// quintic is x^5, whose integral over [0, 1] is one sixth.
func quintic(x float64) float64 { return math.Pow(x, 5) }

func TestParseRule(t *testing.T) {
	for _, name := range []string{"trapezoid", "simpson", "gauss-legendre", "adaptive-simpson"} {
		if _, err := ParseRule(name); err != nil {
			t.Errorf("ParseRule(%q): %v", name, err)
		}
	}
	if _, err := ParseRule("romberg"); err == nil {
		t.Error("an unsupported rule must be refused")
	}
	if len(Rules()) != 4 {
		t.Errorf("Rules returned %d entries, want 4", len(Rules()))
	}
}

func TestIntegrateRefusesMalformedRequests(t *testing.T) {
	if _, err := Integrate(RuleSimpson, nil, 0, 1, Defaults()); err == nil {
		t.Error("quadrature without an integrand must be refused")
	}
	if _, err := Integrate(RuleSimpson, cubic, math.Inf(-1), 1, Defaults()); err == nil {
		t.Error("an infinite bound must be refused")
	}
	if _, err := Integrate(RuleSimpson, cubic, 2, 1, Defaults()); err == nil {
		t.Error("a decreasing interval must be refused")
	}
	if _, err := Integrate(Rule("romberg"), cubic, 0, 1, Defaults()); err == nil {
		t.Error("an unsupported rule must be refused")
	}
}

func TestTrapezoidNeedsAtLeastOnePanel(t *testing.T) {
	options := Defaults()
	options.Panels = 0
	if _, err := Integrate(RuleTrapezoid, cubic, 0, 2, options); err == nil {
		t.Error("the trapezoid rule needs at least one panel")
	}
}

func TestSimpsonNeedsAnEvenPanelCount(t *testing.T) {
	options := Defaults()
	options.Panels = 5
	if _, err := Integrate(RuleSimpson, cubic, 0, 2, options); err == nil {
		t.Error("Simpson's rule needs an even panel count")
	}
	options.Panels = 1
	if _, err := Integrate(RuleSimpson, cubic, 0, 2, options); err == nil {
		t.Error("one panel cannot carry Simpson's rule")
	}
}

func TestSimpsonIsExactForACubic(t *testing.T) {
	options := Defaults()
	options.Panels = 2
	result, err := Integrate(RuleSimpson, cubic, 0, 2, options)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	if math.Abs(result.Value-6) > 1e-12 {
		t.Fatalf("Simpson on a quadratic gave %v, want 6", result.Value)
	}
	if result.Evaluations != 3 {
		t.Errorf("evaluations = %d, want 3 for two panels", result.Evaluations)
	}
	if result.Panels != 2 {
		t.Errorf("panels = %d, want 2", result.Panels)
	}
	if !result.Converged || result.Explanation == "" {
		t.Errorf("result = %+v", result)
	}
}

func TestTrapezoidIsExactForALine(t *testing.T) {
	line := func(x float64) float64 { return 2*x + 1 }
	options := Defaults()
	options.Panels = 1
	result, err := Integrate(RuleTrapezoid, line, 0, 3, options)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	// The integral of 2x+1 over [0, 3] is 9 + 3 = 12.
	if math.Abs(result.Value-12) > 1e-12 {
		t.Fatalf("trapezoid on a line gave %v, want 12", result.Value)
	}
}

func TestTrapezoidConvergesAtSecondOrder(t *testing.T) {
	options := Defaults()
	options.Panels = 20
	coarse, err := Integrate(RuleTrapezoid, cubic, 0, 2, options)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	options.Panels = 40
	fine, err := Integrate(RuleTrapezoid, cubic, 0, 2, options)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	coarseError := math.Abs(coarse.Value - 6)
	fineError := math.Abs(fine.Value - 6)
	ratio := coarseError / fineError
	if ratio < 3.5 || ratio > 4.5 {
		t.Fatalf("halving the step changed the error by a factor of %v, want about 4", ratio)
	}
}

func TestGaussLegendreIsTabulatedForOneToFiveNodes(t *testing.T) {
	options := Defaults()
	for count := 1; count <= 5; count++ {
		options.Nodes = count
		if _, err := Integrate(RuleGaussLegendre, cubic, 0, 2, options); err != nil {
			t.Errorf("%d nodes: %v", count, err)
		}
	}
	options.Nodes = 6
	if _, err := Integrate(RuleGaussLegendre, cubic, 0, 2, options); err == nil {
		t.Error("six nodes are not tabulated and must be refused")
	}
	options.Nodes = 0
	if _, err := Integrate(RuleGaussLegendre, cubic, 0, 2, options); err == nil {
		t.Error("zero nodes must be refused")
	}
}

func TestGaussLegendreIsExactUpToItsDegree(t *testing.T) {
	options := Defaults()
	// Two nodes are exact through degree three.
	options.Nodes = 2
	result, err := Integrate(RuleGaussLegendre, cubic, 0, 2, options)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	if math.Abs(result.Value-6) > 1e-12 {
		t.Fatalf("two node Gauss on a quadratic gave %v, want 6", result.Value)
	}
	if result.Evaluations != 2 {
		t.Errorf("evaluations = %d, want 2", result.Evaluations)
	}
	// Three nodes are exact through degree five.
	options.Nodes = 3
	result, err = Integrate(RuleGaussLegendre, quintic, 0, 1, options)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	if math.Abs(result.Value-1.0/6.0) > 1e-12 {
		t.Fatalf("three node Gauss on x^5 gave %v, want one sixth", result.Value)
	}
	// Five nodes are exact through degree nine.
	options.Nodes = 5
	ninth := func(x float64) float64 { return math.Pow(x, 9) }
	result, err = Integrate(RuleGaussLegendre, ninth, 0, 1, options)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	if math.Abs(result.Value-0.1) > 1e-12 {
		t.Fatalf("five node Gauss on x^9 gave %v, want 0.1", result.Value)
	}
}

func TestAdaptiveSimpsonMeetsItsTolerance(t *testing.T) {
	options := Defaults()
	options.Tolerance = 1e-10
	result, err := Integrate(RuleAdaptiveSimpson, math.Sin, 0, math.Pi, options)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	if math.Abs(result.Value-2) > 1e-9 {
		t.Fatalf("the integral of sin over [0, pi] came out as %v, want 2", result.Value)
	}
	if !result.Converged {
		t.Errorf("the run should converge: %s", result.Explanation)
	}
	if result.Depth < 1 {
		t.Errorf("depth = %d, want at least 1", result.Depth)
	}
}

func TestAdaptiveSimpsonRefusesBadSettings(t *testing.T) {
	options := Defaults()
	options.Tolerance = 0
	if _, err := Integrate(RuleAdaptiveSimpson, cubic, 0, 1, options); err == nil {
		t.Error("a non-positive tolerance must be refused")
	}
	options = Defaults()
	options.MaxDepth = 0
	if _, err := Integrate(RuleAdaptiveSimpson, cubic, 0, 1, options); err == nil {
		t.Error("a non-positive depth limit must be refused")
	}
}

func TestAdaptiveSimpsonReportsHittingItsDepthLimit(t *testing.T) {
	options := Defaults()
	options.Tolerance = 1e-14
	options.MaxDepth = 2
	peak := func(x float64) float64 { return 1 / (1e-6 + x*x) }
	result, err := Integrate(RuleAdaptiveSimpson, peak, -1, 1, options)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	if result.Converged {
		t.Fatal("a depth limit of two cannot resolve a narrow peak")
	}
	if result.Depth != 2 {
		t.Errorf("depth reached = %d, want 2", result.Depth)
	}
	if result.Estimate <= 0 {
		t.Errorf("a non-converged run must report an error estimate, got %v", result.Estimate)
	}
}

func TestAdaptiveSimpsonSpendsItsEffortWhereItIsNeeded(t *testing.T) {
	options := Defaults()
	options.Tolerance = 1e-8
	smooth, err := Integrate(RuleAdaptiveSimpson, cubic, 0, 2, options)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	peaked, err := Integrate(RuleAdaptiveSimpson, func(x float64) float64 { return 1 / (1e-3 + x*x) }, -1, 1, options)
	if err != nil {
		t.Fatalf("Integrate: %v", err)
	}
	if peaked.Evaluations <= smooth.Evaluations {
		t.Fatalf("the peaked integrand took %d evaluations against the smooth one's %d",
			peaked.Evaluations, smooth.Evaluations)
	}
}

func TestDegenerateIntervalIntegratesToZero(t *testing.T) {
	options := Defaults()
	options.Panels = 2
	for _, rule := range Rules() {
		result, err := Integrate(rule, cubic, 1, 1, options)
		if err != nil {
			t.Fatalf("%s: %v", rule, err)
		}
		if result.Value != 0 {
			t.Errorf("%s over an empty interval gave %v, want 0", rule, result.Value)
		}
	}
}

func TestEveryRuleAgreesOnASmoothIntegrand(t *testing.T) {
	options := Defaults()
	options.Panels = 200
	options.Nodes = 5
	options.Tolerance = 1e-10
	for _, rule := range Rules() {
		result, err := Integrate(rule, math.Cos, 0, 1, options)
		if err != nil {
			t.Fatalf("%s: %v", rule, err)
		}
		if math.Abs(result.Value-math.Sin(1)) > 1e-5 {
			t.Errorf("%s gave %v, want %v", rule, result.Value, math.Sin(1))
		}
		if result.Evaluations < 1 {
			t.Errorf("%s reported %d evaluations", rule, result.Evaluations)
		}
	}
}

func TestNonFiniteIntegrandIsReported(t *testing.T) {
	options := Defaults()
	options.Panels = 2
	blow := func(x float64) float64 { return math.Inf(1) }
	if _, err := Integrate(RuleSimpson, blow, 0, 1, options); err == nil {
		t.Error("an integrand that returns infinity must be reported")
	}
}
