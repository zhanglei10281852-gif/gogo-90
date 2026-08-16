package catalogue

import (
	"math"
	"sort"
	"testing"
)

func TestIntegrandsAreSortedAndComplete(t *testing.T) {
	names := Integrands()
	if len(names) != len(integrands) {
		t.Fatalf("Integrands returned %d names, the table holds %d", len(names), len(integrands))
	}
	if !sort.StringsAreSorted(names) {
		t.Fatalf("Integrands is not sorted: %v", names)
	}
	for _, name := range names {
		item, err := LookupIntegrand(name)
		if err != nil {
			t.Fatalf("LookupIntegrand(%q): %v", name, err)
		}
		if item.Name != name || item.Fn == nil || item.Exact == nil || item.Description == "" {
			t.Errorf("integrand %q is incomplete: %+v", name, item)
		}
	}
}

func TestLookupIntegrandRefusesAnUnknownName(t *testing.T) {
	if _, err := LookupIntegrand("bessel"); err == nil {
		t.Fatal("an unknown integrand must be refused")
	}
}

func TestNamedIntegrandsAgreeWithTheirClosedForms(t *testing.T) {
	cases := map[string][2]float64{
		"sin":   {0, math.Pi},
		"cos":   {0, 1},
		"exp":   {0, 2},
		"runge": {-1, 1},
		"peak":  {-1, 1},
	}
	for name, bounds := range cases {
		item, err := LookupIntegrand(name)
		if err != nil {
			t.Fatalf("LookupIntegrand(%q): %v", name, err)
		}
		exact, known := item.Exact(bounds[0], bounds[1])
		if !known {
			t.Fatalf("%s should carry a closed form", name)
		}
		// A fine composite Simpson rule stands in for the truth here, which is
		// enough to catch a transcription error in either the function or its
		// antiderivative.
		panels := 20000
		step := (bounds[1] - bounds[0]) / float64(panels)
		total := item.Fn(bounds[0]) + item.Fn(bounds[1])
		for index := 1; index < panels; index++ {
			weight := 2.0
			if index%2 == 1 {
				weight = 4.0
			}
			total += weight * item.Fn(bounds[0]+step*float64(index))
		}
		approximate := step / 3 * total
		if math.Abs(approximate-exact)/math.Max(1, math.Abs(exact)) > 1e-6 {
			t.Errorf("%s: closed form gives %v but quadrature gives %v", name, exact, approximate)
		}
	}
}

func TestGaussHasNoClosedForm(t *testing.T) {
	item, err := LookupIntegrand("gauss")
	if err != nil {
		t.Fatalf("LookupIntegrand: %v", err)
	}
	if _, known := item.Exact(0, 1); known {
		t.Error("the Gaussian has no elementary antiderivative and must say so")
	}
	if math.Abs(item.Fn(0)-1) > 1e-12 {
		t.Errorf("gauss(0) = %v, want 1", item.Fn(0))
	}
}

func TestSystemsAreSortedAndComplete(t *testing.T) {
	names := Systems()
	if len(names) != len(systems) {
		t.Fatalf("Systems returned %d names, the table holds %d", len(names), len(systems))
	}
	if !sort.StringsAreSorted(names) {
		t.Fatalf("Systems is not sorted: %v", names)
	}
	for _, name := range names {
		item, err := LookupSystem(name)
		if err != nil {
			t.Fatalf("LookupSystem(%q): %v", name, err)
		}
		if item.Name != name || item.Field == nil || item.Exact == nil || item.Dimension < 1 {
			t.Errorf("system %q is incomplete: %+v", name, item)
		}
	}
}

func TestNamedSystemsAgreeWithTheirClosedForms(t *testing.T) {
	cases := []struct {
		name    string
		initial []float64
		at      float64
	}{
		{"decay", []float64{2}, 1},
		{"harmonic", []float64{1, 0}, math.Pi / 2},
		{"logistic", []float64{0.1}, 3},
	}
	for _, item := range cases {
		system, err := LookupSystem(item.name)
		if err != nil {
			t.Fatalf("LookupSystem(%q): %v", item.name, err)
		}
		exact, known := system.Exact(item.at, item.initial)
		if !known {
			t.Fatalf("%s should carry a closed form", item.name)
		}
		// A fine fixed step RK4 stands in for the truth.
		y := append([]float64(nil), item.initial...)
		n := len(y)
		steps := 20000
		h := item.at / float64(steps)
		k1 := make([]float64, n)
		k2 := make([]float64, n)
		k3 := make([]float64, n)
		k4 := make([]float64, n)
		stage := make([]float64, n)
		tt := 0.0
		for step := 0; step < steps; step++ {
			system.Field(tt, y, k1)
			for index := range y {
				stage[index] = y[index] + h/2*k1[index]
			}
			system.Field(tt+h/2, stage, k2)
			for index := range y {
				stage[index] = y[index] + h/2*k2[index]
			}
			system.Field(tt+h/2, stage, k3)
			for index := range y {
				stage[index] = y[index] + h*k3[index]
			}
			system.Field(tt+h, stage, k4)
			for index := range y {
				y[index] += h / 6 * (k1[index] + 2*k2[index] + 2*k3[index] + k4[index])
			}
			tt += h
		}
		for index := range exact {
			if math.Abs(y[index]-exact[index]) > 1e-6 {
				t.Errorf("%s component %d: closed form gives %v but integration gives %v",
					item.name, index, exact[index], y[index])
			}
		}
	}
}

func TestLogisticStartingAtZeroStaysThere(t *testing.T) {
	system, err := LookupSystem("logistic")
	if err != nil {
		t.Fatalf("LookupSystem: %v", err)
	}
	exact, known := system.Exact(5, []float64{0})
	if !known || exact[0] != 0 {
		t.Fatalf("the zero equilibrium must stay at zero, got %v", exact)
	}
	out := make([]float64, 1)
	system.Field(0, []float64{0}, out)
	if out[0] != 0 {
		t.Errorf("the derivative at the equilibrium is %v, want 0", out[0])
	}
}

func TestStiffSystemHasNoClosedForm(t *testing.T) {
	system, err := LookupSystem("stiff")
	if err != nil {
		t.Fatalf("LookupSystem: %v", err)
	}
	if _, known := system.Exact(1, []float64{0}); known {
		t.Error("the stiff problem carries no closed form and must say so")
	}
	out := make([]float64, 1)
	system.Field(0, []float64{0}, out)
	// At t=0 with y=0 the derivative is -50(0 - 1) = 50.
	if math.Abs(out[0]-50) > 1e-12 {
		t.Errorf("the initial derivative is %v, want 50", out[0])
	}
}
