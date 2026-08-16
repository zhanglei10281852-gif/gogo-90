package scalar

import (
	"math"
	"testing"
)

func TestFiniteRejectsNaNAndInfinity(t *testing.T) {
	if Finite(math.NaN()) || Finite(math.Inf(1)) || Finite(math.Inf(-1)) {
		t.Error("NaN and infinity are not usable numbers")
	}
	if !Finite(0) || !Finite(-1e300) {
		t.Error("ordinary numbers are usable")
	}
	if AllFinite([]float64{1, math.NaN()}) {
		t.Error("AllFinite must reject a slice holding NaN")
	}
	if !AllFinite(nil) {
		t.Error("an empty slice holds nothing unusable")
	}
}

func TestCloseIsRelativeWithAnAbsoluteFloor(t *testing.T) {
	if !Close(1e6, 1e6+1e-6, 1e-9) {
		t.Error("a relative difference of 1e-12 at a scale of a million is close")
	}
	if Close(1, 1.1, 1e-9) {
		t.Error("a ten percent difference is not close")
	}
	if !Close(0, 0, 1e-9) {
		t.Error("zero is close to itself")
	}
	if !Close(1e-320, 2e-320, 1e-9) {
		t.Error("two subnormal values fall under the absolute floor")
	}
	if Close(math.NaN(), math.NaN(), 1e-9) {
		t.Error("NaN is close to nothing, including itself")
	}
	if !CloseDefault(1.0/3.0, 0.3333333333333333) {
		t.Error("the default tolerance accepts a correctly rounded third")
	}
}

func TestSumCompensatesForLostDigits(t *testing.T) {
	// A naive left to right sum of ten thousand tenths drifts off the exact value;
	// the compensated sum lands on it.
	terms := make([]float64, 10000)
	for index := range terms {
		terms[index] = 0.1
	}
	naive := 0.0
	for _, value := range terms {
		naive += value
	}
	if naive == 1000 {
		t.Skip("this platform sums tenths exactly, so there is nothing to compensate")
	}
	if got := Sum(terms); got != 1000 {
		t.Fatalf("Sum of ten thousand tenths = %v, want exactly 1000 (naive gives %v)", got, naive)
	}
	if got := Sum(nil); got != 0 {
		t.Fatalf("Sum(nil) = %v, want 0", got)
	}
}

func TestDotRequiresEqualLengths(t *testing.T) {
	got, err := Dot([]float64{1, 2, 3}, []float64{4, 5, 6})
	if err != nil || got != 32 {
		t.Fatalf("Dot = %v, %v; want 32", got, err)
	}
	if _, err := Dot([]float64{1}, []float64{1, 2}); err == nil {
		t.Error("mismatched lengths must be refused")
	}
}

func TestNorm2ScalesOutTheLargestMagnitude(t *testing.T) {
	if got := Norm2([]float64{3, 4}); math.Abs(got-5) > 1e-12 {
		t.Fatalf("Norm2 = %v, want 5", got)
	}
	// A naive sum of squares overflows here; scaling keeps the answer finite.
	got := Norm2([]float64{1e200, 1e200})
	if !Finite(got) {
		t.Fatalf("Norm2 overflowed to %v", got)
	}
	if math.Abs(got-1e200*math.Sqrt2)/got > 1e-12 {
		t.Fatalf("Norm2 = %v, want about %v", got, 1e200*math.Sqrt2)
	}
	if got := Norm2(nil); got != 0 {
		t.Fatalf("Norm2(nil) = %v, want 0", got)
	}
}

func TestNormInfTakesTheLargestMagnitude(t *testing.T) {
	if got := NormInf([]float64{-7, 3, 5}); got != 7 {
		t.Fatalf("NormInf = %v, want 7", got)
	}
	if got := NormInf(nil); got != 0 {
		t.Fatalf("NormInf(nil) = %v, want 0", got)
	}
}

func TestSafeDivAndClamp(t *testing.T) {
	if got := SafeDiv(6, 3, -1); got != 2 {
		t.Errorf("SafeDiv = %v, want 2", got)
	}
	if got := SafeDiv(1, 0, -1); got != -1 {
		t.Errorf("division by zero must fall back, got %v", got)
	}
	if got := SafeDiv(1e300, 1e-300, -1); got != -1 {
		t.Errorf("an overflowing quotient must fall back, got %v", got)
	}
	if got := Clamp(5, 0, 3); got != 3 {
		t.Errorf("Clamp = %v, want 3", got)
	}
	if got := Clamp(-5, 0, 3); got != 0 {
		t.Errorf("Clamp = %v, want 0", got)
	}
	if got := Clamp(1, 0, 3); got != 1 {
		t.Errorf("Clamp = %v, want 1", got)
	}
}

func TestRoundIsHalfAwayFromZeroAndHasNoNegativeZero(t *testing.T) {
	cases := []struct {
		value  float64
		digits int
		want   float64
	}{
		{0.125, 2, 0.13},
		{-0.125, 2, -0.13},
		{2.5, 0, 3},
		{-2.5, 0, -3},
		{-1e-9, 3, 0},
	}
	for _, item := range cases {
		got := Round(item.value, item.digits)
		if got != item.want {
			t.Errorf("Round(%v, %d) = %v, want %v", item.value, item.digits, got, item.want)
		}
		if got == 0 && math.Signbit(got) {
			t.Errorf("Round(%v, %d) produced negative zero", item.value, item.digits)
		}
	}
	if got := Round(math.NaN(), 3); !math.IsNaN(got) {
		t.Errorf("Round must pass NaN through, got %v", got)
	}
}

func TestFormatNamesTheSpecialValues(t *testing.T) {
	if got := Format(math.NaN(), 3); got != "nan" {
		t.Errorf("Format(NaN) = %q", got)
	}
	if got := Format(math.Inf(1), 3); got != "+inf" {
		t.Errorf("Format(+Inf) = %q", got)
	}
	if got := Format(math.Inf(-1), 3); got != "-inf" {
		t.Errorf("Format(-Inf) = %q", got)
	}
	if got := Format(1.5, 4); got != "1.5000" {
		t.Errorf("Format(1.5, 4) = %q", got)
	}
	if got := Format(-1e-9, 3); got != "0.000" {
		t.Errorf("Format must not print a negative zero, got %q", got)
	}
}

func TestSortedLeavesTheInputAlone(t *testing.T) {
	input := []float64{3, 1, 2}
	sorted := Sorted(input)
	if sorted[0] != 1 || sorted[2] != 3 {
		t.Fatalf("Sorted = %v", sorted)
	}
	if input[0] != 3 || input[1] != 1 || input[2] != 2 {
		t.Fatalf("Sorted modified its input: %v", input)
	}
}

func TestLinspaceHitsBothEndsExactly(t *testing.T) {
	points, err := Linspace(0, 1, 5)
	if err != nil {
		t.Fatalf("Linspace: %v", err)
	}
	if len(points) != 5 {
		t.Fatalf("Linspace returned %d points", len(points))
	}
	if points[0] != 0 || points[4] != 1 {
		t.Fatalf("Linspace ends at %v and %v, want 0 and 1", points[0], points[4])
	}
	if math.Abs(points[2]-0.5) > 1e-15 {
		t.Errorf("midpoint = %v, want 0.5", points[2])
	}
	if _, err := Linspace(0, 1, 1); err == nil {
		t.Error("a single point is not a range")
	}
}

func TestSign(t *testing.T) {
	if Sign(3) != 1 || Sign(-3) != -1 || Sign(0) != 0 {
		t.Error("Sign must report -1, 0 or 1")
	}
}
