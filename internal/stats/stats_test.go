package stats

import (
	"math"
	"testing"
)

func TestDescribeRefusesEmptyAndNonFiniteSamples(t *testing.T) {
	if _, err := Describe(nil); err == nil {
		t.Error("an empty sample must be refused")
	}
	if _, err := Describe([]float64{1, math.Inf(1)}); err == nil {
		t.Error("a sample holding infinity must be refused")
	}
}

func TestDescribeOnASmallSample(t *testing.T) {
	summary, err := Describe([]float64{2, 4, 4, 4, 5, 5, 7, 9})
	if err != nil {
		t.Fatalf("Describe: %v", err)
	}
	if summary.Count != 8 {
		t.Errorf("count = %d, want 8", summary.Count)
	}
	if math.Abs(summary.Mean-5) > 1e-12 {
		t.Errorf("mean = %v, want 5", summary.Mean)
	}
	// The unbiased sample variance of this classic sample is 32/7.
	if math.Abs(summary.Variance-32.0/7.0) > 1e-12 {
		t.Errorf("variance = %v, want %v", summary.Variance, 32.0/7.0)
	}
	if math.Abs(summary.StdDev-math.Sqrt(32.0/7.0)) > 1e-12 {
		t.Errorf("standard deviation = %v", summary.StdDev)
	}
	if summary.Minimum != 2 || summary.Maximum != 9 {
		t.Errorf("range = %v to %v, want 2 to 9", summary.Minimum, summary.Maximum)
	}
	if math.Abs(summary.Median-4.5) > 1e-12 {
		t.Errorf("median = %v, want 4.5", summary.Median)
	}
	if math.Abs(summary.Sum-40) > 1e-12 {
		t.Errorf("sum = %v, want 40", summary.Sum)
	}
	if summary.Explanation == "" {
		t.Error("a summary must explain itself")
	}
}

func TestSingleObservationHasNoVariance(t *testing.T) {
	summary, err := Describe([]float64{7})
	if err != nil {
		t.Fatalf("Describe: %v", err)
	}
	if summary.Mean != 7 || summary.Median != 7 || summary.Minimum != 7 || summary.Maximum != 7 {
		t.Fatalf("summary = %+v", summary)
	}
	if !math.IsNaN(summary.Variance) || !math.IsNaN(summary.StdDev) {
		t.Fatalf("a single observation has no spread, got variance %v", summary.Variance)
	}
}

func TestVarianceSurvivesALargeOffset(t *testing.T) {
	// The naive sum of squares loses every digit of this spread; the recurrence
	// keeps it.
	base := 1e9
	values := []float64{base + 1, base + 2, base + 3, base + 4, base + 5}
	summary, err := Describe(values)
	if err != nil {
		t.Fatalf("Describe: %v", err)
	}
	if math.Abs(summary.Variance-2.5) > 1e-9 {
		t.Fatalf("variance = %v, want 2.5", summary.Variance)
	}
}

func TestDescribeLeavesTheSampleOrderAlone(t *testing.T) {
	values := []float64{5, 1, 3}
	if _, err := Describe(values); err != nil {
		t.Fatalf("Describe: %v", err)
	}
	if values[0] != 5 || values[1] != 1 || values[2] != 3 {
		t.Fatalf("Describe sorted the caller sample: %v", values)
	}
}

func TestQuantileInterpolatesBetweenOrderStatistics(t *testing.T) {
	values := []float64{1, 2, 3, 4}
	cases := map[float64]float64{0: 1, 0.5: 2.5, 1: 4, 0.25: 1.75}
	for fraction, want := range cases {
		got, err := Quantile(values, fraction)
		if err != nil {
			t.Fatalf("Quantile(%v): %v", fraction, err)
		}
		if math.Abs(got-want) > 1e-12 {
			t.Errorf("Quantile(%v) = %v, want %v", fraction, got, want)
		}
	}
	if _, err := Quantile(nil, 0.5); err == nil {
		t.Error("an empty sample has no quantile")
	}
	if _, err := Quantile(values, 1.5); err == nil {
		t.Error("a fraction outside the unit interval must be refused")
	}
	if _, err := Quantile([]float64{math.NaN()}, 0.5); err == nil {
		t.Error("a sample holding NaN must be refused")
	}
	single, err := Quantile([]float64{9}, 0.3)
	if err != nil || single != 9 {
		t.Errorf("the only observation is every quantile, got %v, %v", single, err)
	}
}

func TestLeastSquaresRecoversAnExactPolynomial(t *testing.T) {
	xs := []float64{-3, -2, -1, 0, 1, 2, 3, 4}
	ys := make([]float64, len(xs))
	for index, x := range xs {
		ys[index] = 2*x*x - 3*x + 1
	}
	fit, err := LeastSquares(xs, ys, 2)
	if err != nil {
		t.Fatalf("LeastSquares: %v", err)
	}
	want := []float64{1, -3, 2}
	for index := range want {
		if math.Abs(fit.Coefficients[index]-want[index]) > 1e-9 {
			t.Fatalf("coefficients = %v, want %v", fit.Coefficients, want)
		}
	}
	if fit.SumSquares > 1e-18 {
		t.Errorf("residual sum of squares = %v, want zero", fit.SumSquares)
	}
	if math.Abs(fit.RSquared-1) > 1e-12 {
		t.Errorf("r squared = %v, want 1", fit.RSquared)
	}
	if fit.RootMean > 1e-9 {
		t.Errorf("root mean square error = %v, want zero", fit.RootMean)
	}
	if fit.Points != len(xs) || fit.Degree != 2 {
		t.Errorf("fit reports %d point(s) at degree %d", fit.Points, fit.Degree)
	}
	if len(fit.Residuals) != len(xs) {
		t.Errorf("residuals = %d, want %d", len(fit.Residuals), len(xs))
	}
	if fit.Explanation == "" {
		t.Error("a fit must explain itself")
	}
}

func TestLeastSquaresFitsAStraightLineThroughNoisyData(t *testing.T) {
	xs := []float64{0, 1, 2, 3, 4}
	ys := []float64{1.1, 1.9, 3.2, 3.9, 5.1}
	fit, err := LeastSquares(xs, ys, 1)
	if err != nil {
		t.Fatalf("LeastSquares: %v", err)
	}
	if math.Abs(fit.Coefficients[1]-1) > 0.1 {
		t.Errorf("slope = %v, want about 1", fit.Coefficients[1])
	}
	if fit.RSquared < 0.99 {
		t.Errorf("r squared = %v, want a close fit", fit.RSquared)
	}
	// The residuals must sum to zero for a least squares fit with a constant term.
	total := 0.0
	for _, residual := range fit.Residuals {
		total += residual
	}
	if math.Abs(total) > 1e-9 {
		t.Errorf("the residuals sum to %v, want zero", total)
	}
}

func TestDegreeZeroFitIsTheMean(t *testing.T) {
	ys := []float64{2, 4, 6, 8}
	fit, err := LeastSquares([]float64{1, 2, 3, 4}, ys, 0)
	if err != nil {
		t.Fatalf("LeastSquares: %v", err)
	}
	if math.Abs(fit.Coefficients[0]-5) > 1e-12 {
		t.Fatalf("constant fit = %v, want the mean 5", fit.Coefficients[0])
	}
	if math.Abs(fit.RSquared) > 1e-12 {
		t.Errorf("a constant fit explains no variance, r squared = %v", fit.RSquared)
	}
}

func TestRSquaredIsMeasuredAgainstTheMean(t *testing.T) {
	// Every observation is far from zero but close to its own mean, so a fit that
	// measured the total sum of squares from zero would report a misleadingly high
	// coefficient of determination.
	xs := []float64{0, 1, 2, 3}
	ys := []float64{1000, 1001, 1002.5, 1002}
	fit, err := LeastSquares(xs, ys, 1)
	if err != nil {
		t.Fatalf("LeastSquares: %v", err)
	}
	mean := (1000 + 1001 + 1002.5 + 1002) / 4
	total := 0.0
	for _, value := range ys {
		total += (value - mean) * (value - mean)
	}
	if math.Abs(fit.TotalSquares-total) > 1e-9 {
		t.Fatalf("total sum of squares = %v, want %v measured from the mean", fit.TotalSquares, total)
	}
	if fit.RSquared > 0.99 {
		t.Errorf("r squared = %v; this data is not that well explained by a line", fit.RSquared)
	}
}

func TestConstantDataIsFullyExplained(t *testing.T) {
	fit, err := LeastSquares([]float64{1, 2, 3}, []float64{7, 7, 7}, 0)
	if err != nil {
		t.Fatalf("LeastSquares: %v", err)
	}
	if fit.TotalSquares != 0 {
		t.Fatalf("total sum of squares = %v, want zero", fit.TotalSquares)
	}
	if fit.RSquared != 1 {
		t.Errorf("r squared = %v, want 1 when there is nothing to explain", fit.RSquared)
	}
}

func TestLeastSquaresRefusesUnderdeterminedRequests(t *testing.T) {
	if _, err := LeastSquares([]float64{1, 2}, []float64{1}, 1); err == nil {
		t.Error("mismatched lengths must be refused")
	}
	if _, err := LeastSquares([]float64{1, 2}, []float64{1, 2}, -1); err == nil {
		t.Error("a negative degree must be refused")
	}
	if _, err := LeastSquares([]float64{1, 2}, []float64{1, 2}, 5); err == nil {
		t.Error("a degree five fit through two points must be refused")
	}
	if _, err := LeastSquares([]float64{1, math.NaN()}, []float64{1, 2}, 1); err == nil {
		t.Error("data holding NaN must be refused")
	}
	if _, err := LeastSquares([]float64{2, 2, 2}, []float64{1, 2, 3}, 2); err == nil {
		t.Error("a repeated abscissa cannot support a degree two fit")
	}
}

func TestCorrelation(t *testing.T) {
	xs := []float64{1, 2, 3, 4, 5}
	rising := []float64{2, 4, 6, 8, 10}
	got, err := Correlation(xs, rising)
	if err != nil {
		t.Fatalf("Correlation: %v", err)
	}
	if math.Abs(got-1) > 1e-12 {
		t.Errorf("correlation = %v, want 1", got)
	}
	falling := []float64{10, 8, 6, 4, 2}
	got, err = Correlation(xs, falling)
	if err != nil {
		t.Fatalf("Correlation: %v", err)
	}
	if math.Abs(got+1) > 1e-12 {
		t.Errorf("correlation = %v, want -1", got)
	}
	if _, err := Correlation(xs, []float64{1}); err == nil {
		t.Error("mismatched lengths must be refused")
	}
	if _, err := Correlation([]float64{1}, []float64{1}); err == nil {
		t.Error("a single point has no correlation")
	}
	if _, err := Correlation(xs, []float64{1, 1, 1, 1, 1}); err == nil {
		t.Error("a sample with no spread has no correlation")
	}
	if _, err := Correlation(xs, []float64{1, 2, 3, 4, math.NaN()}); err == nil {
		t.Error("data holding NaN must be refused")
	}
}
