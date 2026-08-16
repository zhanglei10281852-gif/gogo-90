// Package scalar holds the floating point primitives every other package builds
// on.
//
// Numerical code lives or dies by how it compares and accumulates floating point
// numbers, so those two decisions are made once, here. Comparison is always
// relative with an absolute floor, because an absolute tolerance that works for
// quantities near one is meaningless for quantities near a million. Summation is
// compensated, because a naive loop over a few thousand terms of mixed magnitude
// loses digits that the rest of the pipeline then reports as signal.
package scalar

import (
	"fmt"
	"math"
	"sort"
	"strconv"
)

// Epsilon is the default relative tolerance used across the toolkit.
const Epsilon = 1e-12

// AbsoluteFloor is the absolute tolerance used when both operands are tiny.
const AbsoluteFloor = 1e-300

// Finite reports whether value is a usable real number.
func Finite(value float64) bool {
	return !math.IsNaN(value) && !math.IsInf(value, 0)
}

// AllFinite reports whether every element is a usable real number.
func AllFinite(values []float64) bool {
	for _, value := range values {
		if !Finite(value) {
			return false
		}
	}
	return true
}

// Close reports whether left and right agree to a relative tolerance, falling
// back to an absolute comparison when both are close to zero.
func Close(left, right, tolerance float64) bool {
	if left == right {
		return true
	}
	if !Finite(left) || !Finite(right) {
		return false
	}
	difference := math.Abs(left - right)
	scale := math.Max(math.Abs(left), math.Abs(right))
	if scale < AbsoluteFloor {
		return difference < AbsoluteFloor
	}
	return difference <= tolerance*scale
}

// CloseDefault is Close at the default tolerance.
func CloseDefault(left, right float64) bool { return Close(left, right, Epsilon) }

// Sum adds values with Kahan compensation so a long run of terms of mixed
// magnitude does not quietly lose the small ones.
func Sum(values []float64) float64 {
	total := 0.0
	compensation := 0.0
	for _, value := range values {
		adjusted := value - compensation
		next := total + adjusted
		compensation = (next - total) - adjusted
		total = next
	}
	return total
}

// Dot is the compensated inner product of two vectors of equal length.
func Dot(left, right []float64) (float64, error) {
	if len(left) != len(right) {
		return 0, fmt.Errorf("dot product needs equal lengths, got %d and %d", len(left), len(right))
	}
	total := 0.0
	compensation := 0.0
	for index := range left {
		product := left[index] * right[index]
		adjusted := product - compensation
		next := total + adjusted
		compensation = (next - total) - adjusted
		total = next
	}
	return total, nil
}

// Norm2 is the Euclidean norm, computed by scaling out the largest magnitude so
// a vector of large entries does not overflow on the way to a finite answer.
func Norm2(values []float64) float64 {
	largest := 0.0
	for _, value := range values {
		magnitude := math.Abs(value)
		if magnitude > largest {
			largest = magnitude
		}
	}
	if largest == 0 || !Finite(largest) {
		return largest
	}
	total := 0.0
	for _, value := range values {
		scaled := value / largest
		total += scaled * scaled
	}
	return largest * math.Sqrt(total)
}

// NormInf is the largest magnitude in the vector.
func NormInf(values []float64) float64 {
	largest := 0.0
	for _, value := range values {
		magnitude := math.Abs(value)
		if magnitude > largest {
			largest = magnitude
		}
	}
	return largest
}

// SafeDiv divides numerator by denominator, returning fallback when the result
// would not be a usable real number.
func SafeDiv(numerator, denominator, fallback float64) float64 {
	if denominator == 0 {
		return fallback
	}
	result := numerator / denominator
	if !Finite(result) {
		return fallback
	}
	return result
}

// Clamp constrains value to the inclusive range low..high.
func Clamp(value, low, high float64) float64 {
	if value < low {
		return low
	}
	if value > high {
		return high
	}
	return value
}

// Round rounds value to digits decimals, half away from zero, and never returns
// a negative zero so text output is stable between runs.
func Round(value float64, digits int) float64 {
	if !Finite(value) {
		return value
	}
	if digits < 0 {
		digits = 0
	}
	if digits > 15 {
		digits = 15
	}
	scale := math.Pow(10, float64(digits))
	scaled := value * scale
	rounded := math.Floor(math.Abs(scaled) + 0.5)
	if scaled < 0 {
		rounded = -rounded
	}
	result := rounded / scale
	if result == 0 {
		return 0
	}
	return result
}

// Format renders value with a fixed number of decimals.
func Format(value float64, digits int) string {
	if math.IsNaN(value) {
		return "nan"
	}
	if math.IsInf(value, 1) {
		return "+inf"
	}
	if math.IsInf(value, -1) {
		return "-inf"
	}
	return strconv.FormatFloat(Round(value, digits), 'f', digits, 64)
}

// Sorted returns a sorted copy of values, leaving the input untouched.
func Sorted(values []float64) []float64 {
	out := append([]float64(nil), values...)
	sort.Float64s(out)
	return out
}

// Linspace returns count evenly spaced points from low to high inclusive.
func Linspace(low, high float64, count int) ([]float64, error) {
	if count < 2 {
		return nil, fmt.Errorf("linspace needs at least 2 points, got %d", count)
	}
	out := make([]float64, count)
	step := (high - low) / float64(count-1)
	for index := 0; index < count; index++ {
		out[index] = low + step*float64(index)
	}
	// The last point is set explicitly so the interval end is exact rather than
	// the accumulation of count-1 additions.
	out[count-1] = high
	return out, nil
}

// Sign returns -1, 0 or 1 according to the sign of value.
func Sign(value float64) int {
	switch {
	case value > 0:
		return 1
	case value < 0:
		return -1
	default:
		return 0
	}
}
