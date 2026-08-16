package report

import (
	"strings"
	"testing"

	"Numerion/internal/linsolve"
	"Numerion/internal/matrix"
	"Numerion/internal/ode"
	"Numerion/internal/poly"
	"Numerion/internal/quad"
	"Numerion/internal/stats"
)

func TestTableAlignsColumnsToTheWidestCell(t *testing.T) {
	table := Table{
		Header: []string{"id", "value"},
		Rows: [][]string{
			{"a-very-long-identifier", "1"},
			{"b", "22"},
		},
	}
	lines := strings.Split(strings.TrimRight(table.Render(), "\n"), "\n")
	if len(lines) != 4 {
		t.Fatalf("rendered %d lines, want a header, a rule and two rows", len(lines))
	}
	if lines[0] != "id                      value" {
		t.Errorf("header = %q", lines[0])
	}
	if lines[1] != "----------------------  -----" {
		t.Errorf("rule = %q", lines[1])
	}
	if lines[3] != "b                       22" {
		t.Errorf("second row = %q", lines[3])
	}
}

func TestTableTrimsTrailingPadding(t *testing.T) {
	table := Table{Header: []string{"a", "b"}, Rows: [][]string{{"x", ""}}}
	for _, line := range strings.Split(strings.TrimRight(table.Render(), "\n"), "\n") {
		if strings.HasSuffix(line, " ") {
			t.Errorf("line %q carries trailing padding", line)
		}
	}
}

func TestVectorIsIndexed(t *testing.T) {
	text := Vector("solution", []float64{1.5, -2.25}, 3)
	if !strings.Contains(text, "index") || !strings.Contains(text, "solution") {
		t.Errorf("vector table = \n%s", text)
	}
	if !strings.Contains(text, "1.500") || !strings.Contains(text, "-2.250") {
		t.Errorf("vector table = \n%s", text)
	}
}

func TestDirectSolveStatesTheDiagnostics(t *testing.T) {
	a, err := matrix.FromRows([][]float64{{2, 0}, {0, 4}})
	if err != nil {
		t.Fatalf("FromRows: %v", err)
	}
	lu, err := matrix.Decompose(a)
	if err != nil {
		t.Fatalf("Decompose: %v", err)
	}
	text := DirectSolve(lu, []float64{1, 1}, []float64{0, 0}, 6)
	for _, want := range []string{"dense LU with partial pivoting", "determinant:", "pivot ratio:", "residual norm:", "solution"} {
		if !strings.Contains(text, want) {
			t.Errorf("direct solve report is missing %q:\n%s", want, text)
		}
	}
}

func TestIterativeSolveStatesConvergence(t *testing.T) {
	result := linsolve.Result{
		Method: linsolve.MethodCG, Solution: []float64{1, 2}, Iterations: 3,
		Converged: false, ResidualNorm: 1e-3, Tolerance: 1e-10,
		Explanation: "cg stopped early",
	}
	text := IterativeSolve(result, []float64{1e-3, 0}, 6)
	for _, want := range []string{"method: cg", "converged: false", "iterations: 3", "cg stopped early", "true residual norm:"} {
		if !strings.Contains(text, want) {
			t.Errorf("iterative report is missing %q:\n%s", want, text)
		}
	}
}

func TestRootsReportNamesThePolynomial(t *testing.T) {
	p, err := poly.New([]float64{6, -7, 0, 1})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	text := Roots(p, []poly.RootReport{
		{Value: 1, Iterations: 4, Residual: 0, Converged: true},
	}, 6)
	for _, want := range []string{"polynomial:", "degree: 3", "real roots found: 1", "1.000000", "true"} {
		if !strings.Contains(text, want) {
			t.Errorf("roots report is missing %q:\n%s", want, text)
		}
	}
}

func TestQuadratureReportShowsTheErrorOnlyWhenKnown(t *testing.T) {
	results := []quad.Result{
		{Rule: quad.RuleSimpson, Value: 6.0001, Evaluations: 11, Converged: true},
	}
	known := Quadrature(results, 6, true, 6)
	if !strings.Contains(known, "exact: 6.000000") || !strings.Contains(known, "absolute error") {
		t.Errorf("report with a known exact value = \n%s", known)
	}
	unknown := Quadrature(results, 0, false, 6)
	if !strings.Contains(unknown, "not known in closed form") {
		t.Errorf("report without a known exact value = \n%s", unknown)
	}
	if strings.Contains(unknown, "absolute error") {
		t.Errorf("an unknown exact value cannot have an error column:\n%s", unknown)
	}
}

func TestTrajectoryReportShowsTheComparisonWhenKnown(t *testing.T) {
	result := ode.Result{
		Method: ode.MethodRK4, Completed: true, FinalT: 1, Steps: 10, Evaluations: 40,
		SmallestStep: 0.1, LargestStep: 0.1, Final: []float64{0.5},
		Samples:     []ode.Sample{{T: 0, Y: []float64{1}}, {T: 1, Y: []float64{0.5}}},
		Explanation: "rk4 reached t=1",
	}
	text := Trajectory(result, []float64{0.5000001}, true, 6)
	for _, want := range []string{"method: rk4", "completed: true", "accepted steps: 10", "y0", "computed", "exact", "absolute error"} {
		if !strings.Contains(text, want) {
			t.Errorf("trajectory report is missing %q:\n%s", want, text)
		}
	}
	plain := Trajectory(result, nil, false, 6)
	if strings.Contains(plain, "absolute error") {
		t.Errorf("an unknown solution cannot have a comparison table:\n%s", plain)
	}
}

func TestSummaryReportListsEveryStatistic(t *testing.T) {
	summary, err := stats.Describe([]float64{1, 2, 3, 4})
	if err != nil {
		t.Fatalf("Describe: %v", err)
	}
	text := Summary(summary, 6)
	for _, want := range []string{"count", "mean", "variance", "std dev", "minimum", "p25", "median", "p75", "maximum", "sum", "explanation:"} {
		if !strings.Contains(text, want) {
			t.Errorf("summary report is missing %q:\n%s", want, text)
		}
	}
}

func TestFitReportListsCoefficientsAndResiduals(t *testing.T) {
	fit, err := stats.LeastSquares([]float64{0, 1, 2}, []float64{1, 3, 5}, 1)
	if err != nil {
		t.Fatalf("LeastSquares: %v", err)
	}
	text := Fit(fit, 6)
	for _, want := range []string{"degree: 1", "points: 3", "r squared:", "power", "coefficient", "x^0", "x^1", "residual"} {
		if !strings.Contains(text, want) {
			t.Errorf("fit report is missing %q:\n%s", want, text)
		}
	}
}

func TestReportsAreByteIdenticalBetweenCalls(t *testing.T) {
	summary, err := stats.Describe([]float64{1, 2, 3, 4})
	if err != nil {
		t.Fatalf("Describe: %v", err)
	}
	if Summary(summary, 6) != Summary(summary, 6) {
		t.Fatal("two renderings of the same summary must be identical")
	}
}
