package main

import (
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/danexpo/tarmac/internal/config"
	"github.com/danexpo/tarmac/internal/export"
	"github.com/danexpo/tarmac/internal/types"
)

func runExport(args []string) error {
	return runExportTo(args, os.Stdout)
}

func runExportTo(args []string, stdout io.Writer) error {
	if len(args) < 1 {
		return fmt.Errorf("usage: tarmac export <pi|pi-settings|t3|claude|inventory> --config <coordinator.yaml> [flags]")
	}
	sub := args[0]
	rest := args[1:]
	switch sub {
	case "pi":
		return runExportPi(rest, stdout)
	case "pi-settings":
		return runExportPiSettings(rest, stdout)
	case "t3":
		return runExportT3(rest, stdout)
	case "claude":
		return runExportClaude(rest, stdout)
	case "inventory":
		return runExportInventory(rest, stdout)
	case "-h", "--help", "help":
		fmt.Fprint(stdout, `Usage:
  tarmac export pi          --config <coordinator.yaml> [--url URL] [--provider localai] [--key-file PATH] [--existing PATH] [--out PATH]
  tarmac export pi-settings --config <coordinator.yaml> [--provider localai] [--existing PATH] [--personal] [--force-default-model] [--out PATH]
  tarmac export t3          --config <coordinator.yaml> [--instance localClaude] [--merge-settings PATH] [--array] [--out PATH]
  tarmac export claude      --config <coordinator.yaml> [--out PATH]
  tarmac export inventory   --config <coordinator.yaml> [--recipes DIR] [--format json|markdown] [--out PATH]
`)
		return nil
	default:
		return fmt.Errorf("unknown export target %q (want pi, pi-settings, t3, claude, or inventory)", sub)
	}
}

func runExportPi(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("export pi", flag.ContinueOnError)
	cfgPath := fs.String("config", "", "path to coordinator.yaml")
	baseURL := fs.String("url", "", "coordinator base URL (e.g. http://127.0.0.1:8092 or .../v1)")
	provider := fs.String("provider", "localai", "Pi provider key in models.json")
	keyFile := fs.String("key-file", "", "optional API key file (value written to apiKey; never printed to logs)")
	existing := fs.String("existing", "", "optional existing Pi models.json to preserve other providers and apiKey")
	outPath := fs.String("out", "", "optional output file path (writes atomically; default stdout)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *cfgPath == "" {
		return fmt.Errorf("--config is required")
	}
	cfg, err := config.LoadCoordinatorConfigWithOptions(*cfgPath, config.LoadOptions{AllowMissingSecrets: true})
	if err != nil {
		return err
	}
	var existingData []byte
	if *existing != "" {
		existingData, err = os.ReadFile(*existing)
		if err != nil && !os.IsNotExist(err) {
			return fmt.Errorf("read --existing: %w", err)
		}
	}
	apiKey := ""
	if *keyFile != "" {
		raw, err := os.ReadFile(*keyFile)
		if err != nil {
			return fmt.Errorf("read --key-file: %w", err)
		}
		apiKey = strings.TrimSpace(string(raw))
	}
	data, err := export.BuildPiModelsJSON(cfg, export.PiOptions{
		BaseURL:  *baseURL,
		Provider: *provider,
		APIKey:   apiKey,
		Existing: existingData,
	})
	if err != nil {
		return err
	}
	return writeExportOutput(*outPath, data, 0o600, stdout)
}

func runExportPiSettings(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("export pi-settings", flag.ContinueOnError)
	cfgPath := fs.String("config", "", "path to coordinator.yaml")
	provider := fs.String("provider", "localai", "Pi provider prefix in settings.json")
	existing := fs.String("existing", "", "optional existing Pi settings.json to merge into")
	personal := fs.Bool("personal", false, "do not set or repair defaultProvider/defaultModel (for personal ~/.pi/agent/settings.json)")
	forceDefault := fs.Bool("force-default-model", false, "overwrite defaultModel even if current model is active")
	outPath := fs.String("out", "", "optional output file path (writes atomically; default stdout)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *cfgPath == "" {
		return fmt.Errorf("--config is required")
	}
	cfg, err := config.LoadCoordinatorConfigWithOptions(*cfgPath, config.LoadOptions{AllowMissingSecrets: true})
	if err != nil {
		return err
	}
	var existingData []byte
	if *existing != "" {
		existingData, err = os.ReadFile(*existing)
		if err != nil && !os.IsNotExist(err) {
			return fmt.Errorf("read --existing: %w", err)
		}
	}
	var piDef *types.PiClientDefaults
	if cfg.Client != nil {
		piDef = cfg.Client.Pi
	}
	data, _, err := export.MergePiSettings(existingData, export.BuildCatalog(cfg), piDef, export.PiSettingsOptions{
		Provider:          *provider,
		AllowDefaultModel: !*personal,
		ForceDefaultModel: *forceDefault,
	})
	if err != nil {
		return err
	}
	return writeExportOutput(*outPath, data, 0o644, stdout)
}

func runExportT3(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("export t3", flag.ContinueOnError)
	cfgPath := fs.String("config", "", "path to coordinator.yaml")
	instance := fs.String("instance", "localClaude", "T3 providerInstances key to update")
	mergeSettings := fs.String("merge-settings", "", "optional existing T3 settings.json to merge customModels into")
	asArray := fs.Bool("array", false, "output a raw JSON array of model IDs instead of {\"customModels\": [...]}")
	outPath := fs.String("out", "", "optional output file path (writes atomically; default stdout)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *cfgPath == "" {
		return fmt.Errorf("--config is required")
	}
	cfg, err := config.LoadCoordinatorConfigWithOptions(*cfgPath, config.LoadOptions{AllowMissingSecrets: true})
	if err != nil {
		return err
	}
	models := export.BuildT3CustomModels(cfg)

	var data []byte
	switch {
	case *mergeSettings != "":
		existing, err := os.ReadFile(*mergeSettings)
		if err != nil && !os.IsNotExist(err) {
			return fmt.Errorf("read --merge-settings: %w", err)
		}
		data, err = export.MergeT3Settings(existing, *instance, models)
		if err != nil {
			return err
		}
	case *asArray:
		data, err = export.MarshalJSONIndent(models)
		if err != nil {
			return err
		}
	default:
		data, err = export.MarshalJSONIndent(map[string]any{"customModels": models})
		if err != nil {
			return err
		}
	}
	return writeExportOutput(*outPath, data, 0o644, stdout)
}

func runExportClaude(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("export claude", flag.ContinueOnError)
	cfgPath := fs.String("config", "", "path to coordinator.yaml")
	outPath := fs.String("out", "", "optional output file path (writes atomically; default stdout)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *cfgPath == "" {
		return fmt.Errorf("--config is required")
	}
	cfg, err := config.LoadCoordinatorConfigWithOptions(*cfgPath, config.LoadOptions{AllowMissingSecrets: true})
	if err != nil {
		return err
	}
	manifest := export.BuildClaudeManifest(cfg)
	data, err := export.MarshalJSONIndent(manifest)
	if err != nil {
		return err
	}
	return writeExportOutput(*outPath, data, 0o644, stdout)
}

func runExportInventory(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("export inventory", flag.ContinueOnError)
	cfgPath := fs.String("config", "", "path to coordinator.yaml")
	recipesDir := fs.String("recipes", "", "optional directory of recipe YAML files (flat or <node-id>/*.yaml)")
	format := fs.String("format", "json", "output format: json or markdown")
	outPath := fs.String("out", "", "optional output file path (writes atomically; default stdout)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *cfgPath == "" {
		return fmt.Errorf("--config is required")
	}
	cfg, err := config.LoadCoordinatorConfigWithOptions(*cfgPath, config.LoadOptions{AllowMissingSecrets: true})
	if err != nil {
		return err
	}
	var byNode map[string]map[string]types.RecipeSpec
	if *recipesDir != "" {
		byNode, _, err = loadNodeRecipes(*recipesDir)
		if err != nil {
			return err
		}
	}
	inv := export.BuildInventory(cfg, byNode)

	var data []byte
	switch strings.ToLower(strings.TrimSpace(*format)) {
	case "json":
		data, err = export.MarshalJSONIndent(inv)
		if err != nil {
			return err
		}
	case "md", "markdown":
		data = []byte(export.FormatInventoryMarkdown(inv))
	default:
		return fmt.Errorf("unsupported --format %q (want json or markdown)", *format)
	}
	return writeExportOutput(*outPath, data, 0o644, stdout)
}

func writeExportOutput(outPath string, data []byte, perm os.FileMode, stdout io.Writer) error {
	if outPath == "" {
		_, err := stdout.Write(data)
		return err
	}
	dir := filepath.Dir(outPath)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("create output directory: %w", err)
	}
	tmp, err := os.CreateTemp(dir, ".tarmac-export-*.tmp")
	if err != nil {
		return fmt.Errorf("create temp file: %w", err)
	}
	tmpName := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpName)
		}
	}()
	if err := tmp.Chmod(perm); err != nil {
		_ = tmp.Close()
		return err
	}
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpName, outPath); err != nil {
		return err
	}
	cleanup = false
	return nil
}
