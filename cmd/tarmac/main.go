package main

import (
	"flag"
	"fmt"
	"os"

	"github.com/danexpo/tarmac/internal/config"
)

const version = "0.1.0-dev"

func main() {
	if len(os.Args) < 2 {
		printUsage()
		os.Exit(2)
	}

	switch os.Args[1] {
	case "version", "-v", "--version":
		fmt.Printf("tarmac %s\n", version)
	case "validate":
		if err := runValidate(os.Args[2:]); err != nil {
			fmt.Fprintf(os.Stderr, "tarmac validate: %v\n", err)
			os.Exit(1)
		}
	case "help", "-h", "--help":
		printUsage()
	default:
		fmt.Fprintf(os.Stderr, "tarmac: unknown or not-yet-implemented command %q\n\n", os.Args[1])
		printUsage()
		os.Exit(2)
	}
}

func runValidate(args []string) error {
	fs := flag.NewFlagSet("validate", flag.ContinueOnError)
	cfgPath := fs.String("config", "", "path to coordinator.yaml")
	recipesDir := fs.String("recipes", "", "optional directory of node recipe YAML files")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *cfgPath == "" {
		return fmt.Errorf("--config is required")
	}

	cfg, err := config.LoadCoordinatorConfig(*cfgPath)
	if err != nil {
		return err
	}
	fmt.Printf("config ok: %d models, %d api keys\n", len(cfg.Models), len(cfg.APIKeys))

	if *recipesDir != "" {
		recipes, err := config.LoadRecipesDir(*recipesDir)
		if err != nil {
			return err
		}
		fmt.Printf("recipes ok: %d recipes loaded from %s\n", len(recipes), *recipesDir)
		warnings, err := config.VerifyGuaranteedEnvelopes(cfg, recipes)
		if err != nil {
			return err
		}
		for _, w := range warnings {
			fmt.Fprintf(os.Stderr, "warning: %s\n", w)
		}
	}
	return nil
}

func printUsage() {
	fmt.Println(`tarmac — hardware-aware local LLM fleet router & scheduler

Usage:
  tarmac validate --config <coordinator.yaml> [--recipes <dir>]
  tarmac version

Planned commands (Milestones 1-2):
  tarmac up | coordinator | agent
  tarmac status | explain | lease | pin | drain | reload | env`)
}
