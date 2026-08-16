// Command numerion is the Numerion entry point.
package main

import (
	"os"

	"Numerion/internal/cli"
)

func main() {
	os.Exit(cli.Run(os.Args[1:], os.Stdout, os.Stderr))
}
