package problem

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func number(value float64) *float64 { return &value }
func count(value int) *int          { return &value }

func linear() Document {
	return Document{
		SchemaVersion: SchemaVersion,
		Kind:          KindLinear,
		Matrix:        [][]float64{{2, 1}, {1, 3}},
		RHS:           []float64{5, 10},
	}
}

func write(t *testing.T, body string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "problem.json")
	if err := os.WriteFile(path, []byte(body), 0o640); err != nil {
		t.Fatalf("write: %v", err)
	}
	return path
}

func TestKindsAreStable(t *testing.T) {
	kinds := Kinds()
	if len(kinds) != 6 {
		t.Fatalf("Kinds returned %d entries, want 6", len(kinds))
	}
	for index := 1; index < len(kinds); index++ {
		if kinds[index-1] >= kinds[index] {
			t.Fatalf("Kinds is not sorted at %d: %q then %q", index, kinds[index-1], kinds[index])
		}
	}
}

func TestValidateAcceptsASoundLinearSystem(t *testing.T) {
	if err := linear().Validate(); err != nil {
		t.Fatalf("a sound document must validate: %v", err)
	}
}

func TestValidateRejectsAForeignSchemaAndUnknownKind(t *testing.T) {
	document := linear()
	document.SchemaVersion = "numerion/v0"
	if err := document.Validate(); err == nil {
		t.Error("a foreign schema version must be refused")
	}
	document = linear()
	document.Kind = "eigenvalues"
	err := document.Validate()
	if err == nil {
		t.Fatal("an unknown kind must be refused")
	}
	if !strings.Contains(err.Error(), "linear-system") {
		t.Errorf("the error must list the supported kinds, got %v", err)
	}
}

func TestLinearSystemRequirements(t *testing.T) {
	cases := map[string]func(Document) Document{
		"no matrix":          func(d Document) Document { d.Matrix = nil; return d },
		"no right hand side": func(d Document) Document { d.RHS = nil; return d },
		"mismatched sizes":   func(d Document) Document { d.RHS = []float64{1}; return d },
		"matrix holds NaN":   func(d Document) Document { d.Matrix[0][0] = math.NaN(); return d },
		"rhs holds NaN":      func(d Document) Document { d.RHS[0] = math.NaN(); return d },
	}
	for name, mutate := range cases {
		if err := mutate(linear()).Validate(); err == nil {
			t.Errorf("%s must be refused", name)
		}
	}
}

func TestQuadratureRequirements(t *testing.T) {
	base := Document{
		SchemaVersion: SchemaVersion,
		Kind:          KindQuadrature,
		Coefficients:  []float64{0, 1},
		Low:           number(0),
		High:          number(1),
	}
	if err := base.Validate(); err != nil {
		t.Fatalf("a sound quadrature document must validate: %v", err)
	}
	named := base
	named.Coefficients = nil
	named.Integrand = "sin"
	if err := named.Validate(); err != nil {
		t.Fatalf("a named integrand must validate: %v", err)
	}
	both := base
	both.Integrand = "sin"
	if err := both.Validate(); err == nil {
		t.Error("coefficients and a named integrand together must be refused")
	}
	neither := base
	neither.Coefficients = nil
	if err := neither.Validate(); err == nil {
		t.Error("neither coefficients nor a named integrand must be refused")
	}
	open := base
	open.High = nil
	if err := open.Validate(); err == nil {
		t.Error("a missing bound must be refused")
	}
	backwards := base
	backwards.Low = number(1)
	backwards.High = number(0)
	if err := backwards.Validate(); err == nil {
		t.Error("a decreasing interval must be refused")
	}
	low, high := base.Bounds()
	if low != 0 || high != 1 {
		t.Errorf("Bounds = %v, %v", low, high)
	}
	if empty := (Document{}); func() bool { l, h := empty.Bounds(); return l != 0 || h != 0 }() {
		t.Error("a document without bounds reports zeros")
	}
}

func TestODERequirements(t *testing.T) {
	base := Document{
		SchemaVersion: SchemaVersion,
		Kind:          KindODE,
		System:        "decay",
		Initial:       []float64{1},
		T0:            number(0),
		T1:            number(1),
	}
	if err := base.Validate(); err != nil {
		t.Fatalf("a sound initial value problem must validate: %v", err)
	}
	withMatrix := base
	withMatrix.System = ""
	withMatrix.Matrix = [][]float64{{0, 1}, {-1, 0}}
	withMatrix.Initial = []float64{1, 0}
	if err := withMatrix.Validate(); err != nil {
		t.Fatalf("a matrix system must validate: %v", err)
	}
	both := withMatrix
	both.System = "decay"
	if err := both.Validate(); err == nil {
		t.Error("a matrix and a named system together must be refused")
	}
	neither := base
	neither.System = ""
	if err := neither.Validate(); err == nil {
		t.Error("neither a matrix nor a named system must be refused")
	}
	noState := base
	noState.Initial = nil
	if err := noState.Validate(); err == nil {
		t.Error("a missing initial state must be refused")
	}
	badState := base
	badState.Initial = []float64{math.Inf(1)}
	if err := badState.Validate(); err == nil {
		t.Error("an initial state holding infinity must be refused")
	}
	backwards := base
	backwards.T0 = number(1)
	backwards.T1 = number(0)
	if err := backwards.Validate(); err == nil {
		t.Error("a decreasing span must be refused")
	}
	open := base
	open.T1 = nil
	if err := open.Validate(); err == nil {
		t.Error("a missing span end must be refused")
	}
	t0, t1 := base.Span()
	if t0 != 0 || t1 != 1 {
		t.Errorf("Span = %v, %v", t0, t1)
	}
}

func TestSampleAndFitRequirements(t *testing.T) {
	sample := Document{SchemaVersion: SchemaVersion, Kind: KindSample, Values: []float64{1, 2}}
	if err := sample.Validate(); err != nil {
		t.Fatalf("a sound sample must validate: %v", err)
	}
	empty := sample
	empty.Values = nil
	if err := empty.Validate(); err == nil {
		t.Error("an empty sample must be refused")
	}
	bad := sample
	bad.Values = []float64{math.NaN()}
	if err := bad.Validate(); err == nil {
		t.Error("a sample holding NaN must be refused")
	}
	fit := Document{
		SchemaVersion: SchemaVersion, Kind: KindFit,
		X: []float64{1, 2, 3}, Y: []float64{1, 4, 9}, Degree: count(2),
	}
	if err := fit.Validate(); err != nil {
		t.Fatalf("a sound fit must validate: %v", err)
	}
	if fit.FitDegree() != 2 {
		t.Errorf("FitDegree = %d, want 2", fit.FitDegree())
	}
	if (Document{}).FitDegree() != 0 {
		t.Error("a document without a degree reports zero")
	}
	mismatched := fit
	mismatched.Y = []float64{1}
	if err := mismatched.Validate(); err == nil {
		t.Error("mismatched lengths must be refused")
	}
	noDegree := fit
	noDegree.Degree = nil
	if err := noDegree.Validate(); err == nil {
		t.Error("a fit without a degree must be refused")
	}
	negative := fit
	negative.Degree = count(-1)
	if err := negative.Validate(); err == nil {
		t.Error("a negative degree must be refused")
	}
	tooHigh := fit
	tooHigh.Degree = count(9)
	if err := tooHigh.Validate(); err == nil {
		t.Error("a degree nine fit through three points must be refused")
	}
}

func TestPolynomialRequirements(t *testing.T) {
	document := Document{SchemaVersion: SchemaVersion, Kind: KindPolynomial, Coefficients: []float64{1, 2}}
	if err := document.Validate(); err != nil {
		t.Fatalf("a sound polynomial must validate: %v", err)
	}
	document.Coefficients = nil
	if err := document.Validate(); err == nil {
		t.Error("a polynomial without coefficients must be refused")
	}
	document.Coefficients = []float64{math.NaN()}
	if err := document.Validate(); err == nil {
		t.Error("a coefficient that is not finite must be refused")
	}
}

func TestNamePrefersTheLabel(t *testing.T) {
	document := linear()
	if got := document.Name(); got != string(KindLinear) {
		t.Errorf("Name = %q, want the kind", got)
	}
	document.Label = "  my system  "
	if got := document.Name(); got != "  my system  " {
		t.Errorf("Name = %q, want the label", got)
	}
}

func TestLoadReadsAndValidates(t *testing.T) {
	path := write(t, `{"schema_version":"numerion/v1","kind":"sample","values":[1,2,3]}`+"\n")
	document, err := Load(path)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if document.Kind != KindSample || len(document.Values) != 3 {
		t.Fatalf("loaded %+v", document)
	}
}

func TestLoadRefusesUnknownMembersAndInvalidDocuments(t *testing.T) {
	path := write(t, `{"schema_version":"numerion/v1","kind":"sample","value":[1]}`+"\n")
	if _, err := Load(path); err == nil {
		t.Error("a misspelled member must be refused")
	}
	path = write(t, `{"schema_version":"numerion/v1","kind":"sample","values":[]}`+"\n")
	err := Load2(t, path)
	if err == nil {
		t.Error("an empty sample must be refused")
	}
	if err != nil && !strings.Contains(err.Error(), "problem.json") {
		t.Errorf("the error must name the file, got %v", err)
	}
	if _, err := Load(filepath.Join(t.TempDir(), "absent.json")); err == nil {
		t.Error("a missing file must be refused")
	}
}

// Load2 is a small helper so the error of a failing Load can be inspected.
func Load2(t *testing.T, path string) error {
	t.Helper()
	_, err := Load(path)
	return err
}
