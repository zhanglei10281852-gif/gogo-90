// Package problem holds the JSON problem descriptions the command line accepts.
//
// Every document carries an explicit kind and an explicit schema version. A
// numerical toolkit that guesses which problem it was handed from the shape of
// the document will eventually guess wrong on a document that happens to be
// valid for two kinds at once.
package problem

import (
	"fmt"
	"sort"
	"strings"

	"Numerion/internal/scalar"
	"Numerion/internal/strictjson"
)

// SchemaVersion tags a problem document.
const SchemaVersion = "numerion/v1"

// Kind names one problem family.
type Kind string

// The problem kinds.
const (
	KindLinear     Kind = "linear-system"
	KindPolynomial Kind = "polynomial"
	KindQuadrature Kind = "quadrature"
	KindODE        Kind = "ode"
	KindSample     Kind = "sample"
	KindFit        Kind = "fit"
)

// Kinds returns every supported kind in report order.
func Kinds() []Kind {
	return []Kind{KindFit, KindLinear, KindODE, KindPolynomial, KindQuadrature, KindSample}
}

// Document is one problem description.
type Document struct {
	SchemaVersion string      `json:"schema_version"`
	Kind          Kind        `json:"kind"`
	Label         string      `json:"label,omitempty"`
	Matrix        [][]float64 `json:"matrix,omitempty"`
	RHS           []float64   `json:"rhs,omitempty"`
	Coefficients  []float64   `json:"coefficients,omitempty"`
	Low           *float64    `json:"low,omitempty"`
	High          *float64    `json:"high,omitempty"`
	Integrand     string      `json:"integrand,omitempty"`
	System        string      `json:"system,omitempty"`
	Initial       []float64   `json:"initial,omitempty"`
	T0            *float64    `json:"t0,omitempty"`
	T1            *float64    `json:"t1,omitempty"`
	Values        []float64   `json:"values,omitempty"`
	X             []float64   `json:"x,omitempty"`
	Y             []float64   `json:"y,omitempty"`
	Degree        *int        `json:"degree,omitempty"`
}

// Load reads and validates one problem document.
func Load(path string) (Document, error) {
	var document Document
	if err := strictjson.DecodeFile(path, &document); err != nil {
		return Document{}, err
	}
	if err := document.Validate(); err != nil {
		return Document{}, fmt.Errorf("%s: %w", path, err)
	}
	return document, nil
}

// Validate checks the document against the requirements of its own kind.
func (d Document) Validate() error {
	problems := []string{}
	add := func(format string, args ...any) {
		problems = append(problems, fmt.Sprintf(format, args...))
	}
	if d.SchemaVersion != SchemaVersion {
		add("schema_version is %q, want %q", d.SchemaVersion, SchemaVersion)
	}
	known := false
	for _, candidate := range Kinds() {
		if candidate == d.Kind {
			known = true
		}
	}
	if !known {
		add("kind %q is not one of %s", d.Kind, joinKinds())
		sort.Strings(problems)
		return fmt.Errorf("%s", strings.Join(problems, "; "))
	}
	switch d.Kind {
	case KindLinear:
		if len(d.Matrix) == 0 {
			add("a linear system needs a matrix")
		}
		if len(d.RHS) == 0 {
			add("a linear system needs a right hand side")
		}
		if len(d.Matrix) > 0 && len(d.RHS) > 0 && len(d.Matrix) != len(d.RHS) {
			add("the matrix has %d row(s) but the right hand side has %d entry(ies)", len(d.Matrix), len(d.RHS))
		}
		for index, row := range d.Matrix {
			if !scalar.AllFinite(row) {
				add("matrix row %d carries a value that is not finite", index)
			}
		}
		if !scalar.AllFinite(d.RHS) {
			add("the right hand side carries a value that is not finite")
		}
	case KindPolynomial:
		if len(d.Coefficients) == 0 {
			add("a polynomial needs coefficients")
		}
		if !scalar.AllFinite(d.Coefficients) {
			add("a coefficient is not finite")
		}
	case KindQuadrature:
		if len(d.Coefficients) == 0 && strings.TrimSpace(d.Integrand) == "" {
			add("quadrature needs either coefficients or a named integrand")
		}
		if len(d.Coefficients) > 0 && strings.TrimSpace(d.Integrand) != "" {
			add("quadrature takes either coefficients or a named integrand, not both")
		}
		if d.Low == nil || d.High == nil {
			add("quadrature needs both low and high bounds")
		} else if *d.High < *d.Low {
			add("the interval must be increasing, got %v to %v", *d.Low, *d.High)
		}
		if !scalar.AllFinite(d.Coefficients) {
			add("a coefficient is not finite")
		}
	case KindODE:
		if len(d.Matrix) == 0 && strings.TrimSpace(d.System) == "" {
			add("an initial value problem needs either a matrix or a named system")
		}
		if len(d.Matrix) > 0 && strings.TrimSpace(d.System) != "" {
			add("an initial value problem takes either a matrix or a named system, not both")
		}
		if len(d.Initial) == 0 {
			add("an initial value problem needs an initial state")
		}
		if !scalar.AllFinite(d.Initial) {
			add("the initial state carries a value that is not finite")
		}
		if d.T0 == nil || d.T1 == nil {
			add("an initial value problem needs both t0 and t1")
		} else if *d.T1 < *d.T0 {
			add("the time span must be increasing, got %v to %v", *d.T0, *d.T1)
		}
	case KindSample:
		if len(d.Values) == 0 {
			add("a sample needs values")
		}
		if !scalar.AllFinite(d.Values) {
			add("the sample carries a value that is not finite")
		}
	case KindFit:
		if len(d.X) == 0 || len(d.Y) == 0 {
			add("a fit needs both x and y")
		}
		if len(d.X) != len(d.Y) {
			add("x has %d entry(ies) but y has %d", len(d.X), len(d.Y))
		}
		if d.Degree == nil {
			add("a fit needs a degree")
		} else if *d.Degree < 0 {
			add("the degree cannot be negative, got %d", *d.Degree)
		} else if len(d.X) < *d.Degree+1 {
			add("a degree %d fit needs at least %d point(s), got %d", *d.Degree, *d.Degree+1, len(d.X))
		}
		if !scalar.AllFinite(d.X) || !scalar.AllFinite(d.Y) {
			add("the fit data carries a value that is not finite")
		}
	}
	if len(problems) == 0 {
		return nil
	}
	sort.Strings(problems)
	return fmt.Errorf("%s", strings.Join(problems, "; "))
}

// Bounds returns the quadrature interval.
func (d Document) Bounds() (float64, float64) {
	low, high := 0.0, 0.0
	if d.Low != nil {
		low = *d.Low
	}
	if d.High != nil {
		high = *d.High
	}
	return low, high
}

// Span returns the integration time span.
func (d Document) Span() (float64, float64) {
	t0, t1 := 0.0, 0.0
	if d.T0 != nil {
		t0 = *d.T0
	}
	if d.T1 != nil {
		t1 = *d.T1
	}
	return t0, t1
}

// FitDegree returns the requested fit degree.
func (d Document) FitDegree() int {
	if d.Degree == nil {
		return 0
	}
	return *d.Degree
}

// Name renders a label for reports.
func (d Document) Name() string {
	if strings.TrimSpace(d.Label) != "" {
		return d.Label
	}
	return string(d.Kind)
}

// joinKinds renders the supported kinds as a stable list.
func joinKinds() string {
	names := make([]string, 0, len(Kinds()))
	for _, kind := range Kinds() {
		names = append(names, string(kind))
	}
	return strings.Join(names, ", ")
}
