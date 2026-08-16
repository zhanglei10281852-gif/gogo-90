// Package stats holds the descriptive statistics and the least squares fit.
//
// The variance is accumulated with Welford's recurrence rather than from the sum
// of squares, because the textbook shortcut loses every significant digit on data
// whose spread is small next to its mean. Quantiles use linear interpolation
// between order statistics and are stated as such, since a percentile is only
// meaningful once its interpolation rule is named.
package stats

import (
	"fmt"
	"math"

	"Numerion/internal/matrix"
	"Numerion/internal/scalar"
)

// Summary is the descriptive summary of one sample.
type Summary struct {
	Count       int     `json:"count"`
	Mean        float64 `json:"mean"`
	Variance    float64 `json:"variance"`
	StdDev      float64 `json:"std_dev"`
	Minimum     float64 `json:"minimum"`
	Maximum     float64 `json:"maximum"`
	Median      float64 `json:"median"`
	P25         float64 `json:"p25"`
	P75         float64 `json:"p75"`
	Sum         float64 `json:"sum"`
	Explanation string  `json:"explanation"`
}

// Describe summarises a sample. The sample variance uses the unbiased divisor,
// so a single observation has no variance rather than a variance of zero.
func Describe(values []float64) (Summary, error) {
	if len(values) == 0 {
		return Summary{}, fmt.Errorf("a summary needs at least one observation")
	}
	if !scalar.AllFinite(values) {
		return Summary{}, fmt.Errorf("the sample carries a value that is not finite")
	}
	out := Summary{Count: len(values)}
	mean := 0.0
	moment := 0.0
	for index, value := range values {
		delta := value - mean
		mean += delta / float64(index+1)
		moment += delta * (value - mean)
	}
	out.Mean = mean
	if len(values) > 1 {
		out.Variance = moment / float64(len(values)-1)
		out.StdDev = math.Sqrt(out.Variance)
	} else {
		out.Variance = math.NaN()
		out.StdDev = math.NaN()
	}
	out.Sum = scalar.Sum(values)
	sorted := scalar.Sorted(values)
	out.Minimum = sorted[0]
	out.Maximum = sorted[len(sorted)-1]
	out.Median = quantileOfSorted(sorted, 0.5)
	out.P25 = quantileOfSorted(sorted, 0.25)
	out.P75 = quantileOfSorted(sorted, 0.75)
	out.Explanation = fmt.Sprintf("%d observation(s), mean %s, sample standard deviation %s, range %s to %s",
		out.Count, scalar.Format(out.Mean, 9), scalar.Format(out.StdDev, 9),
		scalar.Format(out.Minimum, 9), scalar.Format(out.Maximum, 9))
	return out, nil
}

// Quantile returns the interpolated quantile of a sample, leaving the input
// order untouched.
func Quantile(values []float64, fraction float64) (float64, error) {
	if len(values) == 0 {
		return 0, fmt.Errorf("a quantile needs at least one observation")
	}
	if !(fraction >= 0) || !(fraction <= 1) {
		return 0, fmt.Errorf("a quantile fraction must sit in [0, 1], got %v", fraction)
	}
	if !scalar.AllFinite(values) {
		return 0, fmt.Errorf("the sample carries a value that is not finite")
	}
	return quantileOfSorted(scalar.Sorted(values), fraction), nil
}

// quantileOfSorted interpolates linearly between the neighbouring order
// statistics of an already sorted sample.
func quantileOfSorted(sorted []float64, fraction float64) float64 {
	if len(sorted) == 1 {
		return sorted[0]
	}
	position := fraction * float64(len(sorted)-1)
	lower := int(math.Floor(position))
	upper := lower + 1
	if upper >= len(sorted) {
		return sorted[len(sorted)-1]
	}
	weight := position - float64(lower)
	return sorted[lower] + weight*(sorted[upper]-sorted[lower])
}

// Fit is the outcome of a least squares polynomial fit.
type Fit struct {
	Degree       int       `json:"degree"`
	Coefficients []float64 `json:"coefficients"`
	Residuals    []float64 `json:"residuals"`
	SumSquares   float64   `json:"residual_sum_of_squares"`
	TotalSquares float64   `json:"total_sum_of_squares"`
	RSquared     float64   `json:"r_squared"`
	RootMean     float64   `json:"root_mean_square_error"`
	Points       int       `json:"points"`
	Explanation  string    `json:"explanation"`
}

// LeastSquares fits a polynomial of the given degree through the sample points by
// solving the normal equations. The design matrix is formed explicitly and its
// condition number is checked, because the normal equations square the
// conditioning of the problem and a high degree fit on closely spaced abscissae
// is exactly where that becomes visible.
func LeastSquares(xs, ys []float64, degree int) (Fit, error) {
	if len(xs) != len(ys) {
		return Fit{}, fmt.Errorf("a fit needs matching lengths, got %d and %d", len(xs), len(ys))
	}
	if degree < 0 {
		return Fit{}, fmt.Errorf("the degree cannot be negative, got %d", degree)
	}
	if len(xs) < degree+1 {
		return Fit{}, fmt.Errorf("a degree %d fit needs at least %d points, got %d", degree, degree+1, len(xs))
	}
	if !scalar.AllFinite(xs) || !scalar.AllFinite(ys) {
		return Fit{}, fmt.Errorf("the sample carries a value that is not finite")
	}
	width := degree + 1
	design := make([][]float64, len(xs))
	for row := range xs {
		powers := make([]float64, width)
		value := 1.0
		for col := 0; col < width; col++ {
			powers[col] = value
			value *= xs[row]
		}
		design[row] = powers
	}
	a, err := matrix.FromRows(design)
	if err != nil {
		return Fit{}, err
	}
	transpose := a.Transpose()
	normal, err := transpose.Mul(a)
	if err != nil {
		return Fit{}, err
	}
	rhs, err := transpose.Apply(ys)
	if err != nil {
		return Fit{}, err
	}
	lu, err := matrix.Decompose(normal)
	if err != nil {
		return Fit{}, err
	}
	if lu.Singular() {
		return Fit{}, fmt.Errorf("the normal equations are singular; the abscissae do not support a degree %d fit", degree)
	}
	coefficients, err := lu.Solve(rhs)
	if err != nil {
		return Fit{}, err
	}
	out := Fit{Degree: degree, Coefficients: coefficients, Points: len(xs)}
	mean := 0.0
	for index, value := range ys {
		mean += (value - mean) / float64(index+1)
	}
	residualTerms := make([]float64, 0, len(xs))
	totalTerms := make([]float64, 0, len(xs))
	out.Residuals = make([]float64, len(xs))
	for row := range xs {
		predicted := 0.0
		for col := width - 1; col >= 0; col-- {
			predicted = predicted*xs[row] + coefficients[col]
		}
		residual := ys[row] - predicted
		out.Residuals[row] = residual
		residualTerms = append(residualTerms, residual*residual)
		deviation := ys[row] - mean
		totalTerms = append(totalTerms, deviation*deviation)
	}
	out.SumSquares = scalar.Sum(residualTerms)
	out.TotalSquares = scalar.Sum(totalTerms)
	out.RootMean = math.Sqrt(out.SumSquares / float64(len(xs)))
	if out.TotalSquares == 0 {
		// Every observation is identical, so the fit explains nothing and there is
		// nothing left to explain either.
		out.RSquared = 1
	} else {
		out.RSquared = 1 - out.SumSquares/out.TotalSquares
	}
	out.Explanation = fmt.Sprintf("degree %d fit through %d point(s): R^2 %s, root mean square error %s",
		out.Degree, out.Points, scalar.Format(out.RSquared, 9), scalar.Format(out.RootMean, 9))
	return out, nil
}

// Correlation is the Pearson correlation coefficient of two samples.
func Correlation(xs, ys []float64) (float64, error) {
	if len(xs) != len(ys) {
		return 0, fmt.Errorf("a correlation needs matching lengths, got %d and %d", len(xs), len(ys))
	}
	if len(xs) < 2 {
		return 0, fmt.Errorf("a correlation needs at least two points, got %d", len(xs))
	}
	if !scalar.AllFinite(xs) || !scalar.AllFinite(ys) {
		return 0, fmt.Errorf("the sample carries a value that is not finite")
	}
	meanX, meanY := 0.0, 0.0
	for index := range xs {
		meanX += (xs[index] - meanX) / float64(index+1)
		meanY += (ys[index] - meanY) / float64(index+1)
	}
	cross := make([]float64, len(xs))
	squareX := make([]float64, len(xs))
	squareY := make([]float64, len(xs))
	for index := range xs {
		dx := xs[index] - meanX
		dy := ys[index] - meanY
		cross[index] = dx * dy
		squareX[index] = dx * dx
		squareY[index] = dy * dy
	}
	denominator := math.Sqrt(scalar.Sum(squareX)) * math.Sqrt(scalar.Sum(squareY))
	if denominator == 0 {
		return 0, fmt.Errorf("a correlation is undefined when one sample has no spread")
	}
	return scalar.Clamp(scalar.Sum(cross)/denominator, -1, 1), nil
}
