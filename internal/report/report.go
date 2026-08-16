// Package report renders results as deterministic text.
//
// Column widths are computed from the cells themselves, never from a terminal
// size or a locale, so two runs over the same result produce byte-identical
// output that can be diffed.
package report

import (
	"fmt"
	"strings"

	"Numerion/internal/linsolve"
	"Numerion/internal/matrix"
	"Numerion/internal/ode"
	"Numerion/internal/poly"
	"Numerion/internal/quad"
	"Numerion/internal/scalar"
	"Numerion/internal/stats"
)

// Table is a fixed-width text table.
type Table struct {
	Header []string
	Rows   [][]string
}

// Render lays the table out with two spaces between columns.
func (t Table) Render() string {
	widths := make([]int, len(t.Header))
	for index, cell := range t.Header {
		widths[index] = len(cell)
	}
	for _, row := range t.Rows {
		for index, cell := range row {
			if index >= len(widths) {
				continue
			}
			if len(cell) > widths[index] {
				widths[index] = len(cell)
			}
		}
	}
	var builder strings.Builder
	writeRow := func(cells []string) {
		parts := make([]string, 0, len(cells))
		for index, cell := range cells {
			width := 0
			if index < len(widths) {
				width = widths[index]
			}
			parts = append(parts, pad(cell, width))
		}
		builder.WriteString(strings.TrimRight(strings.Join(parts, "  "), " "))
		builder.WriteString("\n")
	}
	writeRow(t.Header)
	separators := make([]string, len(widths))
	for index, width := range widths {
		separators[index] = strings.Repeat("-", width)
	}
	writeRow(separators)
	for _, row := range t.Rows {
		writeRow(row)
	}
	return builder.String()
}

// pad right-pads a cell to width.
func pad(cell string, width int) string {
	if len(cell) >= width {
		return cell
	}
	return cell + strings.Repeat(" ", width-len(cell))
}

// Vector renders a vector as an indexed table.
func Vector(name string, values []float64, digits int) string {
	table := Table{Header: []string{"index", name}}
	for index, value := range values {
		table.Rows = append(table.Rows, []string{
			fmt.Sprintf("%d", index), scalar.Format(value, digits),
		})
	}
	return table.Render()
}

// DirectSolve renders a dense factorisation result.
func DirectSolve(lu *matrix.LU, solution, residual []float64, digits int) string {
	var builder strings.Builder
	fmt.Fprintf(&builder, "method: dense LU with partial pivoting\n")
	fmt.Fprintf(&builder, "determinant: %s\n", scalar.Format(lu.Determinant(), digits))
	fmt.Fprintf(&builder, "pivot ratio: %s\n", scalar.Format(lu.Condition, 6))
	fmt.Fprintf(&builder, "residual norm: %s\n", scalar.Format(scalar.Norm2(residual), 12))
	builder.WriteString("\n")
	builder.WriteString(Vector("solution", solution, digits))
	return builder.String()
}

// IterativeSolve renders an iterative solver result.
func IterativeSolve(result linsolve.Result, residual []float64, digits int) string {
	var builder strings.Builder
	fmt.Fprintf(&builder, "method: %s\n", result.Method)
	fmt.Fprintf(&builder, "converged: %t\n", result.Converged)
	fmt.Fprintf(&builder, "iterations: %d\n", result.Iterations)
	fmt.Fprintf(&builder, "tolerance: %s\n", scalar.Format(result.Tolerance, 12))
	fmt.Fprintf(&builder, "residual norm: %s\n", scalar.Format(result.ResidualNorm, 12))
	fmt.Fprintf(&builder, "true residual norm: %s\n", scalar.Format(scalar.Norm2(residual), 12))
	fmt.Fprintf(&builder, "explanation: %s\n", result.Explanation)
	builder.WriteString("\n")
	builder.WriteString(Vector("solution", result.Solution, digits))
	return builder.String()
}

// Roots renders the located roots of a polynomial.
func Roots(p *poly.Polynomial, reports []poly.RootReport, digits int) string {
	var builder strings.Builder
	fmt.Fprintf(&builder, "polynomial: %s\n", p.String())
	fmt.Fprintf(&builder, "degree: %d\n", p.Degree())
	fmt.Fprintf(&builder, "real roots found: %d\n", len(reports))
	builder.WriteString("\n")
	table := Table{Header: []string{"root", "iterations", "residual", "converged"}}
	for _, item := range reports {
		table.Rows = append(table.Rows, []string{
			scalar.Format(item.Value, digits),
			fmt.Sprintf("%d", item.Iterations),
			scalar.Format(item.Residual, 12),
			fmt.Sprintf("%t", item.Converged),
		})
	}
	builder.WriteString(table.Render())
	return builder.String()
}

// Quadrature renders one or more quadrature results side by side.
func Quadrature(results []quad.Result, exact float64, known bool, digits int) string {
	var builder strings.Builder
	if known {
		fmt.Fprintf(&builder, "exact: %s\n", scalar.Format(exact, digits))
	} else {
		builder.WriteString("exact: not known in closed form\n")
	}
	builder.WriteString("\n")
	header := []string{"rule", "value", "evaluations", "converged"}
	if known {
		header = append(header, "absolute error")
	}
	table := Table{Header: header}
	for _, item := range results {
		row := []string{
			string(item.Rule),
			scalar.Format(item.Value, digits),
			fmt.Sprintf("%d", item.Evaluations),
			fmt.Sprintf("%t", item.Converged),
		}
		if known {
			row = append(row, scalar.Format(absolute(item.Value-exact), 12))
		}
		table.Rows = append(table.Rows, row)
	}
	builder.WriteString(table.Render())
	return builder.String()
}

// Trajectory renders an integration result.
func Trajectory(result ode.Result, exact []float64, known bool, digits int) string {
	var builder strings.Builder
	fmt.Fprintf(&builder, "method: %s\n", result.Method)
	fmt.Fprintf(&builder, "completed: %t\n", result.Completed)
	fmt.Fprintf(&builder, "final t: %s\n", scalar.Format(result.FinalT, digits))
	fmt.Fprintf(&builder, "accepted steps: %d\n", result.Steps)
	fmt.Fprintf(&builder, "rejected steps: %d\n", result.Rejected)
	fmt.Fprintf(&builder, "evaluations: %d\n", result.Evaluations)
	fmt.Fprintf(&builder, "step range: %s to %s\n",
		scalar.Format(result.SmallestStep, 12), scalar.Format(result.LargestStep, 12))
	fmt.Fprintf(&builder, "explanation: %s\n", result.Explanation)
	builder.WriteString("\n")
	width := 0
	if len(result.Final) > width {
		width = len(result.Final)
	}
	header := []string{"t"}
	for index := 0; index < width; index++ {
		header = append(header, fmt.Sprintf("y%d", index))
	}
	table := Table{Header: header}
	for _, sample := range result.Samples {
		row := []string{scalar.Format(sample.T, digits)}
		for index := 0; index < width; index++ {
			if index < len(sample.Y) {
				row = append(row, scalar.Format(sample.Y[index], digits))
			} else {
				row = append(row, "")
			}
		}
		table.Rows = append(table.Rows, row)
	}
	builder.WriteString(table.Render())
	if known && len(exact) == len(result.Final) {
		builder.WriteString("\n")
		comparison := Table{Header: []string{"component", "computed", "exact", "absolute error"}}
		for index := range exact {
			comparison.Rows = append(comparison.Rows, []string{
				fmt.Sprintf("y%d", index),
				scalar.Format(result.Final[index], digits),
				scalar.Format(exact[index], digits),
				scalar.Format(absolute(result.Final[index]-exact[index]), 12),
			})
		}
		builder.WriteString(comparison.Render())
	}
	return builder.String()
}

// Summary renders a descriptive summary.
func Summary(summary stats.Summary, digits int) string {
	table := Table{Header: []string{"statistic", "value"}}
	rows := [][2]any{
		{"count", summary.Count},
		{"mean", summary.Mean},
		{"variance", summary.Variance},
		{"std dev", summary.StdDev},
		{"minimum", summary.Minimum},
		{"p25", summary.P25},
		{"median", summary.Median},
		{"p75", summary.P75},
		{"maximum", summary.Maximum},
		{"sum", summary.Sum},
	}
	for _, row := range rows {
		value := ""
		switch typed := row[1].(type) {
		case int:
			value = fmt.Sprintf("%d", typed)
		case float64:
			value = scalar.Format(typed, digits)
		}
		table.Rows = append(table.Rows, []string{row[0].(string), value})
	}
	return table.Render() + "\nexplanation: " + summary.Explanation + "\n"
}

// Fit renders a least squares fit.
func Fit(fit stats.Fit, digits int) string {
	var builder strings.Builder
	fmt.Fprintf(&builder, "degree: %d\n", fit.Degree)
	fmt.Fprintf(&builder, "points: %d\n", fit.Points)
	fmt.Fprintf(&builder, "residual sum of squares: %s\n", scalar.Format(fit.SumSquares, 12))
	fmt.Fprintf(&builder, "total sum of squares: %s\n", scalar.Format(fit.TotalSquares, 12))
	fmt.Fprintf(&builder, "r squared: %s\n", scalar.Format(fit.RSquared, 9))
	fmt.Fprintf(&builder, "root mean square error: %s\n", scalar.Format(fit.RootMean, 12))
	fmt.Fprintf(&builder, "explanation: %s\n", fit.Explanation)
	builder.WriteString("\n")
	table := Table{Header: []string{"power", "coefficient"}}
	for index, coefficient := range fit.Coefficients {
		table.Rows = append(table.Rows, []string{
			fmt.Sprintf("x^%d", index), scalar.Format(coefficient, digits),
		})
	}
	builder.WriteString(table.Render())
	builder.WriteString("\n")
	builder.WriteString(Vector("residual", fit.Residuals, 12))
	return builder.String()
}

// absolute is the magnitude of a value.
func absolute(value float64) float64 {
	if value < 0 {
		return -value
	}
	return value
}
