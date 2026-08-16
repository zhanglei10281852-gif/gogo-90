// Package cli is the Numerion command surface.
//
// Exit codes are part of the contract: 0 means the command ran and its answer is
// trustworthy, 1 means the command could not run, and 2 means it ran but the
// result does not meet the accuracy the caller asked for. A solver that returns
// success while its iteration failed to converge is useless in a script, so a
// non-converged iteration, an adaptive rule that hit its depth limit and an
// integration that did not reach the end of its span all produce 2.
package cli

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"sort"
	"strings"

	"Numerion/internal/catalogue"
	"Numerion/internal/linsolve"
	"Numerion/internal/matrix"
	"Numerion/internal/ode"
	"Numerion/internal/poly"
	"Numerion/internal/problem"
	"Numerion/internal/quad"
	"Numerion/internal/report"
	"Numerion/internal/scalar"
	"Numerion/internal/stats"
	"Numerion/internal/strictjson"
)

// Version identifies the build.
const Version = "numerion 1.0.0"

// Exit codes.
const (
	ExitOK      = 0
	ExitFailure = 1
	ExitInexact = 2
)

// options holds the parsed flags shared by the subcommands.
type options struct {
	input      string
	method     string
	rule       string
	format     string
	out        string
	digits     int
	tolerance  float64
	iterations int
	panels     int
	nodes      int
	step       float64
	depth      int
	guess      float64
	compare    bool
}

// Run dispatches one invocation.
func Run(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		usage(stderr)
		return ExitFailure
	}
	command := args[0]
	switch command {
	case "version", "--version", "-v":
		fmt.Fprintln(stdout, Version)
		fmt.Fprintln(stdout, "study tool only: provides no engineering, scientific or safety advice")
		return ExitOK
	case "help", "--help", "-h":
		usage(stdout)
		return ExitOK
	case "catalogue":
		fmt.Fprintln(stdout, "integrands: "+strings.Join(catalogue.Integrands(), ", "))
		fmt.Fprintln(stdout, "systems: "+strings.Join(catalogue.Systems(), ", "))
		fmt.Fprintln(stdout, "linear methods: "+joinMethods())
		fmt.Fprintln(stdout, "quadrature rules: "+joinRules())
		fmt.Fprintln(stdout, "integrators: "+joinIntegrators())
		return ExitOK
	}
	known := map[string]bool{
		"validate": true, "solve": true, "roots": true, "integrate": true,
		"trajectory": true, "describe": true, "fit": true,
	}
	if !known[command] {
		fmt.Fprintf(stderr, "unknown command %q\n", command)
		usage(stderr)
		return ExitFailure
	}
	opts, err := parse(command, args[1:])
	if err != nil {
		fmt.Fprintln(stderr, err)
		return ExitFailure
	}
	document, err := problem.Load(opts.input)
	if err != nil {
		fmt.Fprintln(stderr, err)
		return ExitFailure
	}
	code, text, err := dispatch(command, document, opts)
	if err != nil {
		fmt.Fprintln(stderr, err)
		return ExitFailure
	}
	if err := emit(opts, text, stdout); err != nil {
		fmt.Fprintln(stderr, err)
		return ExitFailure
	}
	return code
}

// parse reads the flags for one subcommand.
func parse(command string, args []string) (options, error) {
	opts := options{format: "text", digits: 9}
	set := flag.NewFlagSet("numerion "+command, flag.ContinueOnError)
	set.SetOutput(io.Discard)
	set.StringVar(&opts.input, "in", "", "problem document")
	set.StringVar(&opts.method, "method", "", "iterative method or integrator")
	set.StringVar(&opts.rule, "rule", "", "quadrature rule")
	set.StringVar(&opts.format, "format", "text", "text or json")
	set.StringVar(&opts.out, "out", "", "write output to a file")
	set.IntVar(&opts.digits, "digits", 9, "decimals in text output")
	set.Float64Var(&opts.tolerance, "tolerance", 0, "convergence tolerance")
	set.IntVar(&opts.iterations, "iterations", 0, "iteration budget")
	set.IntVar(&opts.panels, "panels", 0, "panels for the fixed quadrature rules")
	set.IntVar(&opts.nodes, "nodes", 0, "nodes for the Gauss-Legendre rule")
	set.Float64Var(&opts.step, "step", 0, "initial step for an integrator")
	set.IntVar(&opts.depth, "depth", 0, "depth limit for adaptive quadrature")
	set.Float64Var(&opts.guess, "guess", 0, "starting guess for a root search")
	set.BoolVar(&opts.compare, "compare", false, "run every rule and compare")
	if err := set.Parse(args); err != nil {
		return options{}, fmt.Errorf("%s: %w", command, err)
	}
	if set.NArg() > 0 {
		return options{}, fmt.Errorf("%s: unexpected argument %q", command, set.Arg(0))
	}
	if strings.TrimSpace(opts.input) == "" {
		return options{}, fmt.Errorf("%s: -in is required", command)
	}
	if opts.format != "text" && opts.format != "json" {
		return options{}, fmt.Errorf("%s: format must be text or json", command)
	}
	if opts.digits < 0 || opts.digits > 15 {
		return options{}, fmt.Errorf("%s: digits must sit in [0, 15]", command)
	}
	return opts, nil
}

// dispatch runs one subcommand and returns its exit code and rendered output.
func dispatch(command string, document problem.Document, opts options) (int, string, error) {
	switch command {
	case "validate":
		return runValidate(document, opts)
	case "solve":
		return runSolve(document, opts)
	case "roots":
		return runRoots(document, opts)
	case "integrate":
		return runIntegrate(document, opts)
	case "trajectory":
		return runTrajectory(document, opts)
	case "describe":
		return runDescribe(document, opts)
	case "fit":
		return runFit(document, opts)
	default:
		return ExitFailure, "", fmt.Errorf("unknown command %q", command)
	}
}

// requireKind refuses a document of the wrong family.
func requireKind(document problem.Document, wanted problem.Kind) error {
	if document.Kind != wanted {
		return fmt.Errorf("this command needs a %q document, got %q", wanted, document.Kind)
	}
	return nil
}

// runValidate reports that a document loaded and what it holds.
func runValidate(document problem.Document, opts options) (int, string, error) {
	payload := map[string]any{
		"schema_version": document.SchemaVersion,
		"kind":           document.Kind,
		"label":          document.Name(),
		"ok":             true,
	}
	if opts.format == "json" {
		text, err := renderJSON(payload)
		return ExitOK, text, err
	}
	var builder strings.Builder
	fmt.Fprintf(&builder, "schema: %s\n", document.SchemaVersion)
	fmt.Fprintf(&builder, "kind: %s\n", document.Kind)
	fmt.Fprintf(&builder, "label: %s\n", document.Name())
	fmt.Fprintf(&builder, "ok: true\n")
	return ExitOK, builder.String(), nil
}

// runSolve solves a linear system, directly or iteratively.
func runSolve(document problem.Document, opts options) (int, string, error) {
	if err := requireKind(document, problem.KindLinear); err != nil {
		return ExitFailure, "", err
	}
	a, err := matrix.FromRows(document.Matrix)
	if err != nil {
		return ExitFailure, "", err
	}
	if !a.Square() {
		return ExitFailure, "", fmt.Errorf("a linear system needs a square matrix, got %dx%d", a.Rows(), a.Cols())
	}
	method := strings.TrimSpace(opts.method)
	if method == "" || method == "lu" {
		lu, err := matrix.Decompose(a)
		if err != nil {
			return ExitFailure, "", err
		}
		solution, err := lu.Solve(document.RHS)
		if err != nil {
			return ExitFailure, "", err
		}
		residual, err := matrix.Residual(a, solution, document.RHS)
		if err != nil {
			return ExitFailure, "", err
		}
		if opts.format == "json" {
			text, err := renderJSON(map[string]any{
				"method":        "lu",
				"solution":      solution,
				"determinant":   lu.Determinant(),
				"pivot_ratio":   lu.Condition,
				"residual_norm": scalar.Norm2(residual),
			})
			return ExitOK, text, err
		}
		return ExitOK, report.DirectSolve(lu, solution, residual, opts.digits), nil
	}
	resolved, err := linsolve.ParseMethod(method)
	if err != nil {
		return ExitFailure, "", err
	}
	settings := linsolve.Defaults()
	if opts.tolerance > 0 {
		settings.Tolerance = opts.tolerance
	}
	if opts.iterations > 0 {
		settings.MaxIterations = opts.iterations
	}
	result, err := linsolve.Solve(resolved, a, document.RHS, settings)
	var notConverged *linsolve.ErrNotConverged
	switch {
	case err != nil && errors.As(err, &notConverged):
		// The iterate is still reported, but the exit code says it is not a
		// converged solution.
	case err != nil:
		return ExitFailure, "", err
	}
	residual, err := matrix.Residual(a, result.Solution, document.RHS)
	if err != nil {
		return ExitFailure, "", err
	}
	code := ExitOK
	if !result.Converged {
		code = ExitInexact
	}
	if opts.format == "json" {
		text, err := renderJSON(map[string]any{
			"result":             result,
			"true_residual_norm": scalar.Norm2(residual),
		})
		return code, text, err
	}
	return code, report.IterativeSolve(result, residual, opts.digits), nil
}

// runRoots locates the real roots of a polynomial.
func runRoots(document problem.Document, opts options) (int, string, error) {
	if err := requireKind(document, problem.KindPolynomial); err != nil {
		return ExitFailure, "", err
	}
	p, err := poly.New(document.Coefficients)
	if err != nil {
		return ExitFailure, "", err
	}
	settings := poly.DefaultRootOptions()
	if opts.tolerance > 0 {
		settings.Tolerance = opts.tolerance
	}
	if opts.iterations > 0 {
		settings.MaxIterations = opts.iterations
	}
	settings.Guess = opts.guess
	reports, err := poly.RealRoots(p, settings)
	if err != nil {
		return ExitFailure, "", err
	}
	code := ExitOK
	for _, item := range reports {
		if !item.Converged {
			code = ExitInexact
		}
	}
	if opts.format == "json" {
		text, err := renderJSON(map[string]any{
			"polynomial": p.String(),
			"degree":     p.Degree(),
			"roots":      reports,
		})
		return code, text, err
	}
	return code, report.Roots(p, reports, opts.digits), nil
}

// runIntegrate applies one or every quadrature rule.
func runIntegrate(document problem.Document, opts options) (int, string, error) {
	if err := requireKind(document, problem.KindQuadrature); err != nil {
		return ExitFailure, "", err
	}
	low, high := document.Bounds()
	var integrand quad.Integrand
	exact := 0.0
	known := false
	if len(document.Coefficients) > 0 {
		p, err := poly.New(document.Coefficients)
		if err != nil {
			return ExitFailure, "", err
		}
		integrand = p.Eval
		exact = p.Integrate(low, high)
		known = true
	} else {
		named, err := catalogue.LookupIntegrand(document.Integrand)
		if err != nil {
			return ExitFailure, "", err
		}
		integrand = named.Fn
		exact, known = named.Exact(low, high)
	}
	settings := quad.Defaults()
	if opts.panels > 0 {
		settings.Panels = opts.panels
	}
	if opts.nodes > 0 {
		settings.Nodes = opts.nodes
	}
	if opts.tolerance > 0 {
		settings.Tolerance = opts.tolerance
	}
	if opts.depth > 0 {
		settings.MaxDepth = opts.depth
	}
	rules := []quad.Rule{}
	if opts.compare {
		rules = quad.Rules()
	} else {
		name := strings.TrimSpace(opts.rule)
		if name == "" {
			name = string(quad.RuleAdaptiveSimpson)
		}
		resolved, err := quad.ParseRule(name)
		if err != nil {
			return ExitFailure, "", err
		}
		rules = append(rules, resolved)
	}
	results := make([]quad.Result, 0, len(rules))
	code := ExitOK
	for _, rule := range rules {
		result, err := quad.Integrate(rule, integrand, low, high, settings)
		if err != nil {
			return ExitFailure, "", err
		}
		if !result.Converged {
			code = ExitInexact
		}
		results = append(results, result)
	}
	if opts.format == "json" {
		payload := map[string]any{"results": results, "exact_known": known}
		if known {
			payload["exact"] = exact
		}
		text, err := renderJSON(payload)
		return code, text, err
	}
	return code, report.Quadrature(results, exact, known, opts.digits), nil
}

// runTrajectory integrates an initial value problem.
func runTrajectory(document problem.Document, opts options) (int, string, error) {
	if err := requireKind(document, problem.KindODE); err != nil {
		return ExitFailure, "", err
	}
	t0, t1 := document.Span()
	var field ode.Field
	var exact []float64
	known := false
	if len(document.Matrix) > 0 {
		built, err := ode.LinearField(document.Matrix)
		if err != nil {
			return ExitFailure, "", err
		}
		if len(document.Initial) != len(document.Matrix) {
			return ExitFailure, "", fmt.Errorf("the initial state has %d entry(ies) but the system has %d row(s)",
				len(document.Initial), len(document.Matrix))
		}
		field = built
	} else {
		system, err := catalogue.LookupSystem(document.System)
		if err != nil {
			return ExitFailure, "", err
		}
		if len(document.Initial) != system.Dimension {
			return ExitFailure, "", fmt.Errorf("system %q needs %d initial value(s), got %d",
				system.Name, system.Dimension, len(document.Initial))
		}
		field = system.Field
		exact, known = system.Exact(t1-t0, document.Initial)
	}
	name := strings.TrimSpace(opts.method)
	if name == "" {
		name = string(ode.MethodCashKarp)
	}
	method, err := ode.ParseMethod(name)
	if err != nil {
		return ExitFailure, "", err
	}
	settings := ode.Defaults()
	if opts.step > 0 {
		settings.Step = opts.step
		if settings.MinStep > settings.Step {
			settings.MinStep = settings.Step / 1e6
		}
	}
	if opts.tolerance > 0 {
		settings.Tolerance = opts.tolerance
	}
	if opts.iterations > 0 {
		settings.MaxSteps = opts.iterations
	}
	result, err := ode.Integrate(method, field, t0, t1, document.Initial, settings)
	if err != nil {
		return ExitFailure, "", err
	}
	code := ExitOK
	if !result.Completed {
		code = ExitInexact
	}
	if opts.format == "json" {
		payload := map[string]any{"result": result, "exact_known": known}
		if known {
			payload["exact"] = exact
		}
		text, err := renderJSON(payload)
		return code, text, err
	}
	return code, report.Trajectory(result, exact, known, opts.digits), nil
}

// runDescribe summarises a sample.
func runDescribe(document problem.Document, opts options) (int, string, error) {
	if err := requireKind(document, problem.KindSample); err != nil {
		return ExitFailure, "", err
	}
	summary, err := stats.Describe(document.Values)
	if err != nil {
		return ExitFailure, "", err
	}
	if opts.format == "json" {
		text, err := renderJSON(summary)
		return ExitOK, text, err
	}
	return ExitOK, report.Summary(summary, opts.digits), nil
}

// runFit fits a polynomial by least squares.
func runFit(document problem.Document, opts options) (int, string, error) {
	if err := requireKind(document, problem.KindFit); err != nil {
		return ExitFailure, "", err
	}
	fit, err := stats.LeastSquares(document.X, document.Y, document.FitDegree())
	if err != nil {
		return ExitFailure, "", err
	}
	if opts.format == "json" {
		text, err := renderJSON(fit)
		return ExitOK, text, err
	}
	return ExitOK, report.Fit(fit, opts.digits), nil
}

// renderJSON encodes a payload.
func renderJSON(payload any) (string, error) {
	data, err := strictjson.Encode(payload)
	if err != nil {
		return "", err
	}
	return string(data), nil
}

// emit writes text to the chosen destination.
func emit(opts options, text string, stdout io.Writer) error {
	if strings.TrimSpace(opts.out) == "" {
		_, err := io.WriteString(stdout, text)
		return err
	}
	return os.WriteFile(opts.out, []byte(text), 0o640)
}

// joinMethods renders the iterative methods as a stable list.
func joinMethods() string {
	names := make([]string, 0, len(linsolve.Methods())+1)
	names = append(names, "lu")
	for _, method := range linsolve.Methods() {
		names = append(names, string(method))
	}
	sort.Strings(names)
	return strings.Join(names, ", ")
}

// joinRules renders the quadrature rules as a stable list.
func joinRules() string {
	names := make([]string, 0, len(quad.Rules()))
	for _, rule := range quad.Rules() {
		names = append(names, string(rule))
	}
	sort.Strings(names)
	return strings.Join(names, ", ")
}

// joinIntegrators renders the integrators as a stable list.
func joinIntegrators() string {
	names := make([]string, 0, len(ode.Methods()))
	for _, method := range ode.Methods() {
		names = append(names, string(method))
	}
	sort.Strings(names)
	return strings.Join(names, ", ")
}

// usage prints the command surface.
func usage(writer io.Writer) {
	fmt.Fprintln(writer, Version)
	fmt.Fprintln(writer, "study tool only: provides no engineering, scientific or safety advice")
	fmt.Fprintln(writer, "")
	fmt.Fprintln(writer, "usage: numerion <command> -in <problem.json> [flags]")
	fmt.Fprintln(writer, "")
	commands := []string{
		"validate    load a problem document and report what it holds",
		"solve       solve a linear system by dense LU or an iterative method",
		"roots       locate the real roots of a polynomial",
		"integrate   integrate a polynomial or a named function over an interval",
		"trajectory  integrate an initial value problem",
		"describe    summarise a sample",
		"fit         fit a polynomial through data by least squares",
		"catalogue   list the named integrands, systems, methods and rules",
	}
	sort.Strings(commands)
	for _, line := range commands {
		fmt.Fprintln(writer, "  "+line)
	}
	fmt.Fprintln(writer, "")
	fmt.Fprintln(writer, "exit codes: 0 trustworthy, 1 could not run, 2 ran but did not reach the requested accuracy")
}
