package main

import (
	"flag"
	"fmt"
	"os"

	"github.com/danexpo/tarmac/internal/config"
)

var version = "0.4.0-dev"

func main() {
	if len(os.Args) < 2 {
		printUsage()
		os.Exit(2)
	}

	var err error
	switch os.Args[1] {
	case "version", "-v", "--version":
		fmt.Printf("tarmac %s\n", version)
		return
	case "init":
		err = runInit(os.Args[2:])
	case "validate":
		err = runValidate(os.Args[2:])
	case "up":
		err = runUp(os.Args[2:])
	case "coordinator":
		err = runCoordinator(os.Args[2:])
	case "agent":
		err = runAgent(os.Args[2:])
	case "lease":
		err = runLease(os.Args[2:])
	case "unlease":
		err = runUnlease(os.Args[2:])
	case "leases":
		err = runLeases(os.Args[2:])
	case "status":
		err = runStatus(os.Args[2:])
	case "explain":
		err = runExplain(os.Args[2:])
	case "budget":
		err = runBudget(os.Args[2:])
	case "bench":
		err = runBench(os.Args[2:])
	case "gate":
		err = runGate(os.Args[2:])
	case "discover":
		err = runDiscover(os.Args[2:])
	case "join":
		err = runJoin(os.Args[2:])
	case "pin":
		err = runPin(os.Args[2:], false)
	case "unpin":
		err = runPin(os.Args[2:], true)
	case "drain":
		err = runDrain(os.Args[2:], false)
	case "undrain":
		err = runDrain(os.Args[2:], true)
	case "reload":
		err = runReload(os.Args[2:])
	case "env":
		err = runEnv(os.Args[2:])
	case "export":
		err = runExport(os.Args[2:])
	case "sync-client":
		err = runSyncClient(os.Args[2:])
	case "help", "-h", "--help":
		printUsage()
		return
	default:
		fmt.Fprintf(os.Stderr, "tarmac: unknown command %q\n\n", os.Args[1])
		printUsage()
		os.Exit(2)
	}

	if err != nil {
		fmt.Fprintf(os.Stderr, "tarmac %s: %v\n", os.Args[1], err)
		os.Exit(1)
	}
}

func runValidate(args []string) error {
	fs := flag.NewFlagSet("validate", flag.ContinueOnError)
	cfgPath := fs.String("config", "", "path to coordinator.yaml")
	recipesDir := fs.String("recipes", "", "optional directory of recipe YAML files (flat or <node-id>/*.yaml)")
	allowMissingSecrets := fs.Bool("allow-missing-secrets", false, "skip reading cluster_secret_file and api_keys[*].key_file from disk")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *cfgPath == "" {
		return fmt.Errorf("--config is required")
	}

	cfg, err := config.LoadCoordinatorConfigWithOptions(*cfgPath, config.LoadOptions{
		AllowMissingSecrets: *allowMissingSecrets,
	})
	if err != nil {
		return err
	}
	fmt.Printf("config ok: %d models, %d api keys\n", len(cfg.Models), len(cfg.APIKeys))

	if *recipesDir != "" {
		byNode, all, err := loadNodeRecipes(*recipesDir)
		if err != nil {
			return err
		}
		fmt.Printf("recipes ok: %d recipes across %d node(s) in %s\n", len(all), len(byNode), *recipesDir)
		warnings, err := config.VerifyGuaranteedEnvelopes(cfg, all)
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
  tarmac init        [--dir ./tarmac-config] [--mode single|coordinator|agent] [--node <id>] [--coordinator-url URL] [--force]
  tarmac discover    [--timeout 3s] [--fingerprint HEX] [--json]
  tarmac join        --mint [--ttl 10m] [--uses 1]  |  --token <tok> [--coordinator URL] [--dir ./tarmac-agent] [--node <id>]
  tarmac up          --config <coordinator.yaml> --recipes <dir> [--node <id>]
  tarmac coordinator --config <coordinator.yaml> [--recipes <dir>]
  tarmac agent       --node <id> --coordinator <url> --cluster-key <file> --recipes <dir>
  tarmac validate    --config <coordinator.yaml> [--recipes <dir>] [--allow-missing-secrets]
  tarmac bench       --model <id> [--recipe NAME] [--node ID] [--prompt-tokens 2048] [--output-tokens 128] [--runs 2] [--concurrency 1] [--write-priors DIR] [--json]
  tarmac gate        --model <id> [--recipe NAME] [--node ID] [--ref RECIPE[@NODE]] [--checks all|list] [--ledger PATH] [--note LABEL] [--json]
  tarmac gate diff   [--ledger PATH] [--model ID] [--recipe NAME] [--baseline ID] [--candidate ID] [--fail-on-regression] [--json]
  tarmac gate history [--ledger PATH] [--model ID] [--recipe NAME] [--last 20] [--json]
  tarmac status      [--url URL] [--key-file PATH] [--json]
  tarmac explain     <req-id> [--url URL] [--key-file PATH] [--json]
  tarmac budget      --model <id> [--priority batch|agent|interactive]
  tarmac lease       --node <id> [--all-gpus | --gpu-count N | --gpu PCI] [--for label] [--ttl S] [--restore] [--scope] [-- <cmd...>]
  tarmac unlease     <lease-id> | --all [--url URL] [--key-file PATH]
  tarmac leases      [--url URL] [--key-file PATH]
  tarmac pin         <model> <recipe|@node|recipe@node>
  tarmac unpin       <model>
  tarmac drain       <node-id>
  tarmac undrain     <node-id>
  tarmac reload
  tarmac env claude  (--config <coordinator.yaml> | --url URL) (--model <id> | --list)
  tarmac export      <pi|t3|claude|inventory> --config <coordinator.yaml> [flags]
  tarmac sync-client [--url URL] [--key-file PATH] [--dry-run] [--quiet] [--rollback ID]
  tarmac version`)
}
