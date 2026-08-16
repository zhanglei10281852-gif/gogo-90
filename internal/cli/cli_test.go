package cli

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// documents are the problem descriptions the tests work from.
const (
	spdSystem = `{
  "schema_version": "numerion/v1",
  "kind": "linear-system",
  "label": "symmetric positive definite",
  "matrix": [[4, -1, 0, 0], [-1, 4, -1, 0], [0, -1, 4, -1], [0, 0, -1, 4]],
  "rhs": [15, 10, 10, 15]
}
`
	singularSystem = `{
  "schema_version": "numerion/v1",
  "kind": "linear-system",
  "matrix": [[1, 2], [2, 4]],
  "rhs": [3, 6]
}
`
	cubicPolynomial = `{
  "schema_version": "numerion/v1",
  "kind": "polynomial",
  "label": "x^3 - 7x + 6",
  "coefficients": [6, -7, 0, 1]
}
`
	quinticQuadrature = `{
  "schema_version": "numerion/v1",
  "kind": "quadrature",
  "coefficients": [0, 1, 0, -2, 0, 3],
  "low": 0,
  "high": 2
}
`
	namedQuadrature = `{
  "schema_version": "numerion/v1",
  "kind": "quadrature",
  "integrand": "runge",
  "low": -1,
  "high": 1
}
`
	harmonicODE = `{
  "schema_version": "numerion/v1",
  "kind": "ode",
  "system": "harmonic",
  "initial": [1, 0],
  "t0": 0,
  "t1": 1.5707963267948966
}
`
	matrixODE = `{
  "schema_version": "numerion/v1",
  "kind": "ode",
  "matrix": [[0, 1], [-1, 0]],
  "initial": [1, 0],
  "t0": 0,
  "t1": 1.5707963267948966
}
`
	sampleDocument = `{
  "schema_version": "numerion/v1",
  "kind": "sample",
  "values": [2, 4, 4, 4, 5, 5, 7, 9]
}
`
	fitDocument = `{
  "schema_version": "numerion/v1",
  "kind": "fit",
  "x": [-3, -2, -1, 0, 1, 2, 3, 4],
  "y": [28, 15, 6, 1, 0, 3, 10, 21],
  "degree": 2
}
`
)

func write(t *testing.T, body string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "problem.json")
	if err := os.WriteFile(path, []byte(body), 0o640); err != nil {
		t.Fatalf("write: %v", err)
	}
	return path
}

func invoke(args ...string) (int, string, string) {
	var stdout, stderr bytes.Buffer
	code := Run(args, &stdout, &stderr)
	return code, stdout.String(), stderr.String()
}

func TestNoArgumentsFails(t *testing.T) {
	code, _, stderr := invoke()
	if code != ExitFailure {
		t.Fatalf("exit = %d, want %d", code, ExitFailure)
	}
	if !strings.Contains(stderr, "usage:") {
		t.Errorf("stderr must carry the usage:\n%s", stderr)
	}
}

func TestVersionAndHelpSucceed(t *testing.T) {
	for _, name := range []string{"version", "--version", "-v"} {
		code, stdout, _ := invoke(name)
		if code != ExitOK || !strings.Contains(stdout, Version) {
			t.Errorf("%s exited %d with %q", name, code, stdout)
		}
		if !strings.Contains(stdout, "study tool only") {
			t.Errorf("%s must state the scope of the tool", name)
		}
	}
	for _, name := range []string{"help", "--help", "-h"} {
		code, stdout, _ := invoke(name)
		if code != ExitOK || !strings.Contains(stdout, "usage:") {
			t.Errorf("%s exited %d with %q", name, code, stdout)
		}
	}
}

func TestCatalogueListsTheClosedSets(t *testing.T) {
	code, stdout, _ := invoke("catalogue")
	if code != ExitOK {
		t.Fatalf("exit = %d", code)
	}
	for _, want := range []string{"integrands:", "systems:", "linear methods:", "quadrature rules:", "integrators:", "runge", "harmonic", "cash-karp", "gauss-legendre"} {
		if !strings.Contains(stdout, want) {
			t.Errorf("catalogue is missing %q:\n%s", want, stdout)
		}
	}
}

func TestUnknownCommandAndFlagsFail(t *testing.T) {
	code, _, stderr := invoke("eigen")
	if code != ExitFailure || !strings.Contains(stderr, "unknown command") {
		t.Fatalf("exit = %d, stderr = %q", code, stderr)
	}
	path := write(t, sampleDocument)
	if code, _, _ := invoke("describe", "-in", path, "-nope"); code != ExitFailure {
		t.Errorf("an unknown flag must be refused, exit = %d", code)
	}
	if code, _, stderr := invoke("describe", "-in", path, "extra"); code != ExitFailure || !strings.Contains(stderr, "unexpected argument") {
		t.Errorf("a surplus argument must be refused, exit = %d, stderr = %q", code, stderr)
	}
	if code, _, _ := invoke("describe"); code != ExitFailure {
		t.Error("-in is required")
	}
	if code, _, _ := invoke("describe", "-in", path, "-format", "yaml"); code != ExitFailure {
		t.Error("an unsupported format must be refused")
	}
	if code, _, _ := invoke("describe", "-in", path, "-digits", "40"); code != ExitFailure {
		t.Error("an out of range digit count must be refused")
	}
	if code, _, _ := invoke("describe", "-in", filepath.Join(t.TempDir(), "absent.json")); code != ExitFailure {
		t.Error("a missing document must be refused")
	}
}

func TestValidateReportsWhatTheDocumentHolds(t *testing.T) {
	code, stdout, stderr := invoke("validate", "-in", write(t, spdSystem))
	if code != ExitOK {
		t.Fatalf("exit = %d (%s)", code, stderr)
	}
	for _, want := range []string{"schema: numerion/v1", "kind: linear-system", "label: symmetric positive definite", "ok: true"} {
		if !strings.Contains(stdout, want) {
			t.Errorf("validate output is missing %q:\n%s", want, stdout)
		}
	}
}

func TestEachCommandRefusesTheWrongDocumentKind(t *testing.T) {
	sample := write(t, sampleDocument)
	for _, command := range []string{"solve", "roots", "integrate", "trajectory", "fit"} {
		code, _, stderr := invoke(command, "-in", sample)
		if code != ExitFailure {
			t.Errorf("%s accepted a sample document, exit = %d", command, code)
		}
		if !strings.Contains(stderr, "document") {
			t.Errorf("%s must explain the mismatch, got %q", command, stderr)
		}
	}
}

func TestSolveByDenseLU(t *testing.T) {
	code, stdout, stderr := invoke("solve", "-in", write(t, spdSystem))
	if code != ExitOK {
		t.Fatalf("exit = %d (%s)", code, stderr)
	}
	for _, want := range []string{"dense LU with partial pivoting", "determinant:", "5.000000000"} {
		if !strings.Contains(stdout, want) {
			t.Errorf("solve output is missing %q:\n%s", want, stdout)
		}
	}
}

func TestSolveRefusesASingularSystem(t *testing.T) {
	code, _, stderr := invoke("solve", "-in", write(t, singularSystem))
	if code != ExitFailure {
		t.Fatalf("exit = %d, want %d", code, ExitFailure)
	}
	if !strings.Contains(stderr, "singular") {
		t.Errorf("stderr = %q", stderr)
	}
}

func TestSolveByEveryIterativeMethod(t *testing.T) {
	path := write(t, spdSystem)
	for _, method := range []string{"cg", "jacobi", "gauss-seidel"} {
		code, stdout, stderr := invoke("solve", "-in", path, "-method", method, "-iterations", "5000")
		if code != ExitOK {
			t.Fatalf("%s exited %d (%s)", method, code, stderr)
		}
		if !strings.Contains(stdout, "converged: true") {
			t.Errorf("%s output = \n%s", method, stdout)
		}
		if !strings.Contains(stdout, "5.000000000") {
			t.Errorf("%s did not reach the expected solution:\n%s", method, stdout)
		}
	}
	if code, _, _ := invoke("solve", "-in", path, "-method", "sor"); code != ExitFailure {
		t.Error("an unsupported method must be refused")
	}
}

func TestIterationLimitProducesTheInexactCode(t *testing.T) {
	code, stdout, _ := invoke("solve", "-in", write(t, spdSystem),
		"-method", "jacobi", "-iterations", "2", "-tolerance", "1e-14")
	if code != ExitInexact {
		t.Fatalf("exit = %d, want %d", code, ExitInexact)
	}
	if !strings.Contains(stdout, "converged: false") {
		t.Errorf("the report must say it did not converge:\n%s", stdout)
	}
	if !strings.Contains(stdout, "solution") {
		t.Errorf("the last iterate must still be reported:\n%s", stdout)
	}
}

func TestRootsLocatesEveryRoot(t *testing.T) {
	code, stdout, stderr := invoke("roots", "-in", write(t, cubicPolynomial))
	if code != ExitOK {
		t.Fatalf("exit = %d (%s)", code, stderr)
	}
	if !strings.Contains(stdout, "real roots found: 3") {
		t.Errorf("roots output = \n%s", stdout)
	}
	for _, want := range []string{"1.000000000", "2.000000000", "-3.000000000"} {
		if !strings.Contains(stdout, want) {
			t.Errorf("roots output is missing %q:\n%s", want, stdout)
		}
	}
}

func TestIntegrateEveryRuleAndCompare(t *testing.T) {
	path := write(t, quinticQuadrature)
	for _, rule := range []string{"trapezoid", "simpson", "gauss-legendre", "adaptive-simpson"} {
		code, stdout, stderr := invoke("integrate", "-in", path, "-rule", rule, "-panels", "200")
		if code != ExitOK {
			t.Fatalf("%s exited %d (%s)", rule, code, stderr)
		}
		if !strings.Contains(stdout, "exact: 26.000000000") {
			t.Errorf("%s output is missing the exact value:\n%s", rule, stdout)
		}
	}
	code, stdout, stderr := invoke("integrate", "-in", path, "-compare", "-panels", "200")
	if code != ExitOK {
		t.Fatalf("compare exited %d (%s)", code, stderr)
	}
	for _, rule := range []string{"trapezoid", "simpson", "gauss-legendre", "adaptive-simpson"} {
		if !strings.Contains(stdout, rule) {
			t.Errorf("the comparison is missing %q:\n%s", rule, stdout)
		}
	}
	if code, _, _ := invoke("integrate", "-in", path, "-rule", "romberg"); code != ExitFailure {
		t.Error("an unsupported rule must be refused")
	}
}

func TestIntegrateANamedIntegrand(t *testing.T) {
	code, stdout, stderr := invoke("integrate", "-in", write(t, namedQuadrature), "-rule", "adaptive-simpson")
	if code != ExitOK {
		t.Fatalf("exit = %d (%s)", code, stderr)
	}
	if !strings.Contains(stdout, "exact:") {
		t.Errorf("the Runge function has a closed form:\n%s", stdout)
	}
}

func TestAdaptiveDepthLimitProducesTheInexactCode(t *testing.T) {
	code, stdout, _ := invoke("integrate", "-in", write(t, namedQuadrature),
		"-rule", "adaptive-simpson", "-tolerance", "1e-14", "-depth", "2")
	if code != ExitInexact {
		t.Fatalf("exit = %d, want %d", code, ExitInexact)
	}
	if !strings.Contains(stdout, "false") {
		t.Errorf("the report must say the rule did not converge:\n%s", stdout)
	}
}

func TestTrajectoryFromANamedSystem(t *testing.T) {
	code, stdout, stderr := invoke("trajectory", "-in", write(t, harmonicODE))
	if code != ExitOK {
		t.Fatalf("exit = %d (%s)", code, stderr)
	}
	for _, want := range []string{"method: cash-karp", "completed: true", "computed", "exact", "absolute error"} {
		if !strings.Contains(stdout, want) {
			t.Errorf("trajectory output is missing %q:\n%s", want, stdout)
		}
	}
}

func TestTrajectoryFromAMatrixSystem(t *testing.T) {
	code, stdout, stderr := invoke("trajectory", "-in", write(t, matrixODE), "-method", "rk4", "-step", "0.01")
	if code != ExitOK {
		t.Fatalf("exit = %d (%s)", code, stderr)
	}
	if !strings.Contains(stdout, "method: rk4") {
		t.Errorf("trajectory output = \n%s", stdout)
	}
	if strings.Contains(stdout, "absolute error") {
		t.Errorf("a matrix system carries no closed form:\n%s", stdout)
	}
	if code, _, _ := invoke("trajectory", "-in", write(t, matrixODE), "-method", "euler"); code != ExitFailure {
		t.Error("an unsupported integrator must be refused")
	}
}

func TestTrajectoryRefusesAMismatchedInitialState(t *testing.T) {
	document := strings.Replace(harmonicODE, `"initial": [1, 0]`, `"initial": [1]`, 1)
	code, _, stderr := invoke("trajectory", "-in", write(t, document))
	if code != ExitFailure {
		t.Fatalf("exit = %d, want %d", code, ExitFailure)
	}
	if !strings.Contains(stderr, "initial value") {
		t.Errorf("stderr = %q", stderr)
	}
}

func TestStepBudgetProducesTheInexactCode(t *testing.T) {
	code, stdout, _ := invoke("trajectory", "-in", write(t, matrixODE),
		"-method", "rk4", "-step", "0.0001", "-iterations", "5")
	if code != ExitInexact {
		t.Fatalf("exit = %d, want %d", code, ExitInexact)
	}
	if !strings.Contains(stdout, "completed: false") {
		t.Errorf("the report must say the run stopped short:\n%s", stdout)
	}
}

func TestDescribeSummarisesTheSample(t *testing.T) {
	code, stdout, stderr := invoke("describe", "-in", write(t, sampleDocument))
	if code != ExitOK {
		t.Fatalf("exit = %d (%s)", code, stderr)
	}
	for _, want := range []string{"count", "mean", "median", "explanation:"} {
		if !strings.Contains(stdout, want) {
			t.Errorf("describe output is missing %q:\n%s", want, stdout)
		}
	}
	if !strings.Contains(stdout, "5.000000000") {
		t.Errorf("the mean of this sample is 5:\n%s", stdout)
	}
}

func TestFitRecoversTheGeneratingPolynomial(t *testing.T) {
	code, stdout, stderr := invoke("fit", "-in", write(t, fitDocument))
	if code != ExitOK {
		t.Fatalf("exit = %d (%s)", code, stderr)
	}
	if !strings.Contains(stdout, "r squared: 1.000000000") {
		t.Errorf("the fit should be exact:\n%s", stdout)
	}
	for _, want := range []string{"x^0", "x^1", "x^2"} {
		if !strings.Contains(stdout, want) {
			t.Errorf("fit output is missing %q:\n%s", want, stdout)
		}
	}
}

func TestJSONFormatIsMachineReadable(t *testing.T) {
	code, stdout, stderr := invoke("describe", "-in", write(t, sampleDocument), "-format", "json")
	if code != ExitOK {
		t.Fatalf("exit = %d (%s)", code, stderr)
	}
	var payload struct {
		Count int     `json:"count"`
		Mean  float64 `json:"mean"`
	}
	if err := json.Unmarshal([]byte(stdout), &payload); err != nil {
		t.Fatalf("stdout is not JSON: %v\n%s", err, stdout)
	}
	if payload.Count != 8 || payload.Mean != 5 {
		t.Fatalf("payload = %+v", payload)
	}
	for _, command := range []string{"validate", "solve", "roots", "integrate", "trajectory", "fit"} {
		var document string
		switch command {
		case "validate", "solve":
			document = spdSystem
		case "roots":
			document = cubicPolynomial
		case "integrate":
			document = quinticQuadrature
		case "trajectory":
			document = harmonicODE
		case "fit":
			document = fitDocument
		}
		code, stdout, stderr := invoke(command, "-in", write(t, document), "-format", "json")
		if code != ExitOK {
			t.Fatalf("%s exited %d (%s)", command, code, stderr)
		}
		var any map[string]json.RawMessage
		if err := json.Unmarshal([]byte(stdout), &any); err != nil {
			t.Errorf("%s did not produce a JSON object: %v", command, err)
		}
	}
}

func TestOutFlagWritesToAFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "problem.json")
	if err := os.WriteFile(path, []byte(sampleDocument), 0o640); err != nil {
		t.Fatalf("write: %v", err)
	}
	target := filepath.Join(dir, "out.txt")
	code, stdout, stderr := invoke("describe", "-in", path, "-out", target)
	if code != ExitOK {
		t.Fatalf("exit = %d (%s)", code, stderr)
	}
	if stdout != "" {
		t.Errorf("stdout must stay empty when -out is given, got %q", stdout)
	}
	data, err := os.ReadFile(target)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	if !strings.Contains(string(data), "median") {
		t.Errorf("file = \n%s", data)
	}
}

func TestDigitsControlTheRendering(t *testing.T) {
	path := write(t, sampleDocument)
	_, coarse, _ := invoke("describe", "-in", path, "-digits", "2")
	_, fine, _ := invoke("describe", "-in", path, "-digits", "9")
	if !strings.Contains(coarse, "5.00") {
		t.Errorf("two digit output = \n%s", coarse)
	}
	if !strings.Contains(fine, "5.000000000") {
		t.Errorf("nine digit output = \n%s", fine)
	}
}

func TestOutputIsByteIdenticalBetweenRuns(t *testing.T) {
	path := write(t, harmonicODE)
	_, first, _ := invoke("trajectory", "-in", path)
	_, second, _ := invoke("trajectory", "-in", path)
	if first != second {
		t.Fatal("two runs over the same document must produce identical output")
	}
}
