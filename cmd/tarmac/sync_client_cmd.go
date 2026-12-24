package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/danexpo/tarmac/internal/export"
	"github.com/danexpo/tarmac/internal/types"
)

const (
	defaultMaxAgentsTokens = 4000
	maxSyncBackupsToKeep   = 10
)

var apiKeyRedactRE = regexp.MustCompile(`("apiKey"\s*:\s*)"[^"]*"`)

type multiStringFlag []string

func (m *multiStringFlag) String() string { return strings.Join(*m, ",") }
func (m *multiStringFlag) Set(v string) error {
	v = strings.TrimSpace(v)
	if v != "" {
		*m = append(*m, v)
	}
	return nil
}

type syncClientState struct {
	ETag        string                          `json:"etag,omitempty"`
	URL         string                          `json:"url,omitempty"`
	LastSync    time.Time                       `json:"last_sync,omitempty"`
	FileDigests map[string]string               `json:"file_digests,omitempty"`
	ManagedKeys map[string]export.PiManagedKeys `json:"managed_keys,omitempty"`
}

type syncBackupEntry struct {
	Original string      `json:"original"`
	Existed  bool        `json:"existed"`
	Backup   string      `json:"backup"`
	Mode     fs.FileMode `json:"mode,omitempty"`
}

type syncBackupManifest struct {
	ID        string            `json:"id"`
	CreatedAt time.Time         `json:"created_at"`
	Entries   []syncBackupEntry `json:"entries"`
}

type syncBackupManager struct {
	root       string
	snapshotID string
	dir        string
	entries    []syncBackupEntry
}

func newSyncBackupManager(stateDir string) *syncBackupManager {
	return &syncBackupManager{
		root: filepath.Join(stateDir, "sync-backups"),
	}
}

func (m *syncBackupManager) ensureDir() (string, error) {
	if m.dir != "" {
		return m.dir, nil
	}
	base := time.Now().Format("20060102-150405")
	id := base
	dir := filepath.Join(m.root, id)
	for suffix := 1; ; suffix++ {
		if _, err := os.Stat(dir); errors.Is(err, fs.ErrNotExist) {
			break
		}
		id = fmt.Sprintf("%s-%d", base, suffix)
		dir = filepath.Join(m.root, id)
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return "", err
	}
	_ = os.Chmod(dir, 0o700)
	m.snapshotID = id
	m.dir = dir
	return dir, nil
}

func (m *syncBackupManager) backupFile(path string) error {
	dir, err := m.ensureDir()
	if err != nil {
		return err
	}
	idx := len(m.entries)
	entry := syncBackupEntry{Original: path}
	info, err := os.Stat(path)
	if err == nil {
		entry.Existed = true
		entry.Mode = info.Mode().Perm()
		entry.Backup = fmt.Sprintf("%03d_%s", idx, filepath.Base(path))
		raw, readErr := os.ReadFile(path)
		if readErr != nil {
			return readErr
		}
		if writeErr := atomicWriteFile(filepath.Join(dir, entry.Backup), raw, 0o600); writeErr != nil {
			return writeErr
		}
	} else if !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	m.entries = append(m.entries, entry)
	mf := syncBackupManifest{
		ID:        m.snapshotID,
		CreatedAt: time.Now(),
		Entries:   m.entries,
	}
	data, err := export.MarshalJSONIndent(mf)
	if err != nil {
		return err
	}
	return atomicWriteFile(filepath.Join(dir, "manifest.json"), data, 0o600)
}

func (m *syncBackupManager) pruneOld(keep int) {
	if keep <= 0 {
		return
	}
	items, err := m.list()
	if err != nil || len(items) <= keep {
		return
	}
	for _, old := range items[:len(items)-keep] {
		_ = os.RemoveAll(filepath.Join(m.root, old.ID))
	}
}

func (m *syncBackupManager) list() ([]syncBackupManifest, error) {
	ents, err := os.ReadDir(m.root)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var out []syncBackupManifest
	for _, e := range ents {
		if !e.IsDir() {
			continue
		}
		raw, err := os.ReadFile(filepath.Join(m.root, e.Name(), "manifest.json"))
		if err != nil {
			continue
		}
		var mf syncBackupManifest
		if err := json.Unmarshal(raw, &mf); err == nil {
			if mf.ID == "" {
				mf.ID = e.Name()
			}
			out = append(out, mf)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out, nil
}

func (m *syncBackupManager) rollback(id string, dryRun bool, stdout io.Writer) error {
	dir := filepath.Join(m.root, id)
	raw, err := os.ReadFile(filepath.Join(dir, "manifest.json"))
	if err != nil {
		return fmt.Errorf("backup %q not found under %s", id, m.root)
	}
	var mf syncBackupManifest
	if err := json.Unmarshal(raw, &mf); err != nil {
		return fmt.Errorf("parse backup manifest: %w", err)
	}
	modeStr := "APPLY"
	if dryRun {
		modeStr = "DRY-RUN"
	}
	fmt.Fprintf(stdout, "Rollback %s (%d file(s), mode=%s):\n", id, len(mf.Entries), modeStr)
	for _, e := range mf.Entries {
		if e.Existed {
			fmt.Fprintf(stdout, "  restore %s <- %s\n", e.Original, e.Backup)
			if !dryRun {
				data, err := os.ReadFile(filepath.Join(dir, e.Backup))
				if err != nil {
					return err
				}
				perm := e.Mode
				if perm == 0 {
					perm = 0o644
				}
				if err := atomicWriteFile(e.Original, data, perm); err != nil {
					return err
				}
			}
		} else {
			fmt.Fprintf(stdout, "  remove  %s (did not exist before sync)\n", e.Original)
			if !dryRun {
				if err := os.Remove(e.Original); err != nil && !errors.Is(err, fs.ErrNotExist) {
					return err
				}
			}
		}
	}
	return nil
}

type syncPiTarget struct {
	Dir              string
	ModelsPath       string
	SettingsPath     string
	AgentsPath       string
	IsDedicatedLocal bool
	HasModelsFile    bool
}

type syncClientOptions struct {
	RawURL                string
	KeyFile               string
	Provider              string
	HomeDir               string
	StateDir              string
	PiDirs                []string
	Init                  bool
	NoPi                  bool
	NoSettings            bool
	NoAgents              bool
	NoT3                  bool
	NoClaudeManifest      bool
	T3SettingsPath        string
	T3Instance            string
	T3Create              bool
	ClaudeManifestPath    string
	ForceDefaultModel     bool
	CreateAgentsInventory bool
	MaxAgentsTokens       int
	Timeout               time.Duration
	DryRun                bool
	Quiet                 bool
	Force                 bool
	ListBackups           bool
	RollbackID            string
}

func runSyncClient(args []string) error {
	return runSyncClientTo(args, os.Stdout, os.Stderr)
}

func runSyncClientTo(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("sync-client", flag.ContinueOnError)
	fs.SetOutput(stderr)

	var opts syncClientOptions
	var piDirs multiStringFlag
	fs.StringVar(&opts.RawURL, "url", "", "coordinator URL (default $TARMAC_URL or baseUrl in existing models.json)")
	fs.StringVar(&opts.KeyFile, "key-file", "", "API key file (default $TARMAC_KEY/$TARMAC_KEY_FILE or apiKey in existing models.json)")
	fs.StringVar(&opts.Provider, "provider", "localai", "Pi provider key to manage in models.json and settings.json")
	fs.StringVar(&opts.StateDir, "state-dir", "", "state/backup directory (default ~/.local/state/tarmac)")
	fs.Var(&piDirs, "pi-dir", "Pi config directory to sync (repeatable; default auto-discovers ~/.pi-local and ~/.pi/agent)")
	fs.BoolVar(&opts.Init, "init", false, "create ~/.pi-local/models.json and settings.json if missing (requires URL and key)")
	fs.BoolVar(&opts.NoPi, "no-pi", false, "skip Pi models.json, settings.json, and AGENTS.md sync")
	fs.BoolVar(&opts.NoSettings, "no-settings", false, "skip Pi settings.json merge")
	fs.BoolVar(&opts.NoAgents, "no-agents", false, "skip Pi AGENTS.md inventory block update")
	fs.BoolVar(&opts.NoT3, "no-t3", false, "skip T3 settings.json customModels merge")
	fs.BoolVar(&opts.NoClaudeManifest, "no-claude-manifest", false, "skip claude-models.json fallback cache sync")
	fs.StringVar(&opts.T3SettingsPath, "t3-settings", "", "path to T3 settings.json (default ~/.t3/userdata/settings.json)")
	fs.StringVar(&opts.T3Instance, "t3-instance", "localClaude", "T3 providerInstances key to update when present")
	fs.BoolVar(&opts.T3Create, "t3-create", false, "create T3 providerInstances.<instance> if absent")
	fs.StringVar(&opts.ClaudeManifestPath, "claude-manifest", "", "path to claude-models.json (auto-synced if default path exists)")
	fs.BoolVar(&opts.ForceDefaultModel, "force-default-model", false, "overwrite defaultModel in ~/.pi-local/settings.json even if current model is active")
	fs.BoolVar(&opts.CreateAgentsInventory, "create-agents-inventory", false, "append inventory block to existing AGENTS.md even without markers")
	fs.IntVar(&opts.MaxAgentsTokens, "max-agents-tokens", defaultMaxAgentsTokens, "skip AGENTS.md update if total estimated tokens would exceed this budget (0 = unlimited)")
	fs.DurationVar(&opts.Timeout, "timeout", 3*time.Second, "HTTP request timeout")
	fs.BoolVar(&opts.DryRun, "dry-run", false, "preview redacted diffs without modifying files")
	fs.BoolVar(&opts.Quiet, "quiet", false, "suppress output when no changes are made or lock is held")
	fs.BoolVar(&opts.Force, "force", false, "ignore cached ETag and re-fetch full catalog")
	fs.BoolVar(&opts.ListBackups, "list-backups", false, "list saved rollback snapshots")
	fs.StringVar(&opts.RollbackID, "rollback", "", "restore files from a saved backup snapshot ID")

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	opts.PiDirs = piDirs
	home, err := os.UserHomeDir()
	if err != nil {
		return fmt.Errorf("resolve home directory: %w", err)
	}
	opts.HomeDir = home
	if opts.StateDir == "" {
		opts.StateDir = filepath.Join(home, ".local", "state", "tarmac")
	}
	return executeSyncClient(opts, stdout, stderr)
}

func executeSyncClient(opts syncClientOptions, stdout, stderr io.Writer) error {
	if opts.Provider == "" {
		opts.Provider = "localai"
	}
	if opts.T3Instance == "" {
		opts.T3Instance = "localClaude"
	}
	if opts.Timeout <= 0 {
		opts.Timeout = 3 * time.Second
	}
	if opts.HomeDir == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			return err
		}
		opts.HomeDir = home
	}
	if opts.StateDir == "" {
		opts.StateDir = filepath.Join(opts.HomeDir, ".local", "state", "tarmac")
	}

	backups := newSyncBackupManager(opts.StateDir)
	if opts.ListBackups {
		items, err := backups.list()
		if err != nil {
			return err
		}
		if len(items) == 0 {
			fmt.Fprintf(stdout, "No backups found under %s\n", backups.root)
			return nil
		}
		for _, item := range items {
			fmt.Fprintf(stdout, "%s  (%d file(s))\n", item.ID, len(item.Entries))
		}
		return nil
	}
	if opts.RollbackID != "" {
		return backups.rollback(opts.RollbackID, opts.DryRun, stdout)
	}

	unlock, err := acquireSyncLock(filepath.Join(opts.StateDir, "sync.lock"), 1*time.Second)
	if err != nil {
		if errors.Is(err, errSyncLocked) && opts.Quiet {
			return nil
		}
		return err
	}
	defer unlock()

	// 1. Discover targets.
	piTargets, err := discoverPiTargets(opts)
	if err != nil {
		return err
	}
	t3Path, syncT3, err := discoverT3Target(opts)
	if err != nil {
		return err
	}
	claudePath, syncClaude := discoverClaudeManifestTarget(opts)

	if len(piTargets) == 0 && !syncT3 && !syncClaude {
		if !opts.Quiet {
			fmt.Fprintln(stdout, "tarmac sync-client: no local Pi, T3, or Claude manifest targets found (pass --init to bootstrap ~/.pi-local)")
		}
		return nil
	}

	// 2. Resolve coordinator URL + API key from flags/env or existing Pi models.json.
	coordURL, apiKey, err := resolveSyncConnection(opts, piTargets)
	if err != nil {
		return err
	}

	// 3. Load previous state and decide whether conditional ETag check is safe.
	statePath := filepath.Join(opts.StateDir, "sync-state.json")
	state := loadSyncState(statePath)
	trackedPaths := collectTrackedPaths(piTargets, t3Path, syncT3, claudePath, syncClaude, opts)
	ifNoneMatch := ""
	if !opts.Force && !opts.DryRun && state.ETag != "" && state.URL == coordURL && allDigestsMatch(trackedPaths, state.FileDigests) {
		ifNoneMatch = state.ETag
	}

	// 4. Fetch live catalog from coordinator.
	catalog, etag, notModified, err := fetchClientCatalog(coordURL, apiKey, ifNoneMatch, opts.Timeout)
	if err != nil {
		return err
	}
	if notModified {
		if !opts.Quiet {
			fmt.Fprintf(stdout, "tarmac sync-client: up to date (304 Not Modified, etag=%s)\n", etag)
		}
		return nil
	}
	if len(catalog.Entries) == 0 {
		return fmt.Errorf("refusing to sync: coordinator returned 0 catalog entries")
	}

	// 5. Plan updates across all discovered targets.
	type plannedWrite struct {
		path      string
		label     string
		newBytes  []byte
		oldBytes  []byte
		existed   bool
		perm      fs.FileMode
		redact    bool
		checkJSON bool
	}

	var plans []plannedWrite
	newManagedByPath := make(map[string]export.PiManagedKeys, len(state.ManagedKeys))
	for k, v := range state.ManagedKeys {
		newManagedByPath[k] = v
	}
	newDigests := make(map[string]string, len(trackedPaths))

	var invMD string
	if catalog.Inventory != nil {
		invMD = export.FormatInventoryMarkdown(*catalog.Inventory)
	} else {
		invMD = export.FormatInventoryMarkdown(export.BuildInventoryFromCatalog(catalog.Entries, nil))
	}

	// 5a. Pi targets (models.json, settings.json, AGENTS.md)
	hasPiModels := false
	for _, e := range catalog.Entries {
		if e.HasSurface(export.SurfacePi) {
			hasPiModels = true
			break
		}
	}
	if len(piTargets) > 0 && !hasPiModels {
		return fmt.Errorf("refusing to sync Pi targets: catalog contains 0 models for surface %q", export.SurfacePi)
	}

	for _, t := range piTargets {
		// models.json
		existingModels, existed, err := readOptionalFile(t.ModelsPath)
		if err != nil {
			return fmt.Errorf("read %s: %w", t.ModelsPath, err)
		}
		keyForWrite := ""
		if !existed || !modelsHasProviderKey(existingModels, opts.Provider) {
			keyForWrite = apiKey
		}
		modelsBytes, err := export.BuildPiModelsFromCatalog(catalog.Entries, export.PiOptions{
			BaseURL:  coordURL,
			Provider: opts.Provider,
			APIKey:   keyForWrite,
			Existing: existingModels,
		})
		if err != nil {
			return fmt.Errorf("build %s: %w", t.ModelsPath, err)
		}
		plans = append(plans, plannedWrite{
			path:      t.ModelsPath,
			label:     t.ModelsPath,
			newBytes:  modelsBytes,
			oldBytes:  existingModels,
			existed:   existed,
			perm:      0o600,
			redact:    true,
			checkJSON: true,
		})
		newDigests[t.ModelsPath] = sha256Hex(modelsBytes)

		// settings.json
		if !opts.NoSettings {
			existingSettings, settingsExisted, err := readOptionalFile(t.SettingsPath)
			if err != nil {
				return fmt.Errorf("read %s: %w", t.SettingsPath, err)
			}
			// Only touch settings.json if it already exists, or if bootstrapping a dedicated local dir.
			if settingsExisted || (opts.Init && t.IsDedicatedLocal) {
				var piDef = catalogPiDefaults(catalog)
				mergedSettings, managed, err := export.MergePiSettings(existingSettings, catalog.Entries, piDef, export.PiSettingsOptions{
					Provider:          opts.Provider,
					AllowDefaultModel: t.IsDedicatedLocal,
					ForceDefaultModel: opts.ForceDefaultModel,
					PreviouslyManaged: state.ManagedKeys[t.SettingsPath],
				})
				if err != nil {
					return fmt.Errorf("merge %s: %w", t.SettingsPath, err)
				}
				newManagedByPath[t.SettingsPath] = managed
				plans = append(plans, plannedWrite{
					path:      t.SettingsPath,
					label:     t.SettingsPath,
					newBytes:  mergedSettings,
					oldBytes:  existingSettings,
					existed:   settingsExisted,
					perm:      filePermOrDefault(t.SettingsPath, 0o644),
					checkJSON: true,
				})
				newDigests[t.SettingsPath] = sha256Hex(mergedSettings)
			}
		}

		// AGENTS.md (existing files with markers only, unless --create-agents-inventory)
		if !opts.NoAgents && t.IsDedicatedLocal {
			existingAgents, agentsExisted, err := readOptionalFile(t.AgentsPath)
			if err != nil {
				return fmt.Errorf("read %s: %w", t.AgentsPath, err)
			}
			if agentsExisted {
				mergedAgents, _, skipped := export.MergeAgentsMarkdown(string(existingAgents), invMD, opts.CreateAgentsInventory)
				if !skipped {
					toks := export.EstimateTokens(mergedAgents)
					if opts.MaxAgentsTokens > 0 && toks > opts.MaxAgentsTokens {
						fmt.Fprintf(stderr, "warning: skipping %s: updated file would be %d tokens (budget %d)\n",
							t.AgentsPath, toks, opts.MaxAgentsTokens)
						newDigests[t.AgentsPath] = sha256Hex(existingAgents)
					} else {
						agentsBytes := []byte(mergedAgents)
						plans = append(plans, plannedWrite{
							path:     t.AgentsPath,
							label:    t.AgentsPath,
							newBytes: agentsBytes,
							oldBytes: existingAgents,
							existed:  true,
							perm:     filePermOrDefault(t.AgentsPath, 0o644),
						})
						newDigests[t.AgentsPath] = sha256Hex(agentsBytes)
					}
				}
			}
		}
	}

	// 5b. T3 settings.json
	if syncT3 {
		t3Models := export.BuildT3CustomModelsFromCatalog(catalog.Entries)
		if len(t3Models) == 0 {
			fmt.Fprintf(stderr, "warning: catalog has 0 models for surface %q; skipping %s\n", export.SurfaceT3, t3Path)
		} else {
			existingT3, existed, err := readOptionalFile(t3Path)
			if err != nil {
				return fmt.Errorf("read %s: %w", t3Path, err)
			}
			mergedT3, err := export.MergeT3Settings(existingT3, opts.T3Instance, t3Models)
			if err != nil {
				return fmt.Errorf("merge %s: %w", t3Path, err)
			}
			plans = append(plans, plannedWrite{
				path:      t3Path,
				label:     t3Path,
				newBytes:  mergedT3,
				oldBytes:  existingT3,
				existed:   existed,
				perm:      filePermOrDefault(t3Path, 0o644),
				checkJSON: true,
			})
			newDigests[t3Path] = sha256Hex(mergedT3)
		}
	}

	// 5c. claude-models.json fallback manifest
	if syncClaude {
		manifest := export.BuildClaudeManifestFromCatalog(catalog.Entries)
		if len(manifest.AllowedModels) > 0 {
			manifestBytes, err := export.MarshalJSONIndent(manifest)
			if err != nil {
				return fmt.Errorf("marshal claude manifest: %w", err)
			}
			existingClaude, existed, err := readOptionalFile(claudePath)
			if err != nil {
				return fmt.Errorf("read %s: %w", claudePath, err)
			}
			plans = append(plans, plannedWrite{
				path:      claudePath,
				label:     claudePath,
				newBytes:  manifestBytes,
				oldBytes:  existingClaude,
				existed:   existed,
				perm:      filePermOrDefault(claudePath, 0o644),
				checkJSON: true,
			})
			newDigests[claudePath] = sha256Hex(manifestBytes)
		}
	}

	// 6. Validate and apply (or print dry-run diffs).
	changedCount := 0
	for _, p := range plans {
		if p.checkJSON && !json.Valid(p.newBytes) {
			return fmt.Errorf("internal error: generated invalid JSON for %s", p.path)
		}
		if p.existed && bytes.Equal(p.oldBytes, p.newBytes) {
			if !opts.Quiet {
				fmt.Fprintf(stdout, "  [ok]      %s (up to date)\n", p.label)
			}
			continue
		}
		changedCount++
		tag := "update"
		if opts.DryRun {
			tag = "would update"
		}
		if !opts.Quiet || opts.DryRun {
			fmt.Fprintf(stdout, "  [%s] %s\n", tag, p.label)
			diff := formatSimpleDiff(string(p.oldBytes), string(p.newBytes), p.redact)
			if diff != "" {
				fmt.Fprint(stdout, diff)
			}
		}
		if !opts.DryRun {
			if err := backups.backupFile(p.path); err != nil {
				return fmt.Errorf("backup %s: %w", p.path, err)
			}
			if err := atomicWriteFile(p.path, p.newBytes, p.perm); err != nil {
				return fmt.Errorf("write %s: %w", p.path, err)
			}
		}
	}

	if !opts.DryRun {
		if changedCount > 0 {
			backups.pruneOld(maxSyncBackupsToKeep)
		}
		nextState := syncClientState{
			ETag:        etag,
			URL:         coordURL,
			LastSync:    time.Now().UTC(),
			FileDigests: newDigests,
			ManagedKeys: newManagedByPath,
		}
		if err := saveSyncState(statePath, nextState); err != nil {
			fmt.Fprintf(stderr, "warning: could not save sync state %s: %v\n", statePath, err)
		}
		if !opts.Quiet {
			if changedCount > 0 && backups.snapshotID != "" {
				fmt.Fprintf(stdout, "tarmac sync-client: updated %d file(s) (backup: %s)\n", changedCount, backups.snapshotID)
			} else if changedCount == 0 {
				fmt.Fprintln(stdout, "tarmac sync-client: all targets up to date")
			}
		}
	} else if !opts.Quiet {
		fmt.Fprintf(stdout, "tarmac sync-client: dry-run complete (%d file(s) would change)\n", changedCount)
	}
	return nil
}

func discoverPiTargets(opts syncClientOptions) ([]syncPiTarget, error) {
	if opts.NoPi {
		return nil, nil
	}
	type candidate struct {
		dir       string
		dedicated bool
		explicit  bool
	}
	var candidates []candidate
	if len(opts.PiDirs) > 0 {
		for _, d := range opts.PiDirs {
			abs := expandHome(d, opts.HomeDir)
			dedicated := filepath.Base(abs) == ".pi-local" || !strings.HasSuffix(abs, filepath.Join(".pi", "agent"))
			candidates = append(candidates, candidate{dir: abs, dedicated: dedicated, explicit: true})
		}
	} else {
		candidates = []candidate{
			{dir: filepath.Join(opts.HomeDir, ".pi-local"), dedicated: true},
			{dir: filepath.Join(opts.HomeDir, ".pi", "agent"), dedicated: false},
		}
	}

	var targets []syncPiTarget
	for _, c := range candidates {
		modelsPath := filepath.Join(c.dir, "models.json")
		raw, existed, err := readOptionalFile(modelsPath)
		if err != nil {
			return nil, fmt.Errorf("read %s: %w", modelsPath, err)
		}
		include := false
		if existed && modelsHasProvider(raw, opts.Provider) {
			include = true
		} else if opts.Init && (c.dedicated || c.explicit) {
			include = true
		}
		if !include {
			continue
		}
		targets = append(targets, syncPiTarget{
			Dir:              c.dir,
			ModelsPath:       modelsPath,
			SettingsPath:     filepath.Join(c.dir, "settings.json"),
			AgentsPath:       filepath.Join(c.dir, "AGENTS.md"),
			IsDedicatedLocal: c.dedicated,
			HasModelsFile:    existed,
		})
	}
	return targets, nil
}

func discoverT3Target(opts syncClientOptions) (string, bool, error) {
	if opts.NoT3 {
		return "", false, nil
	}
	path := opts.T3SettingsPath
	if path == "" {
		path = filepath.Join(opts.HomeDir, ".t3", "userdata", "settings.json")
	} else {
		path = expandHome(path, opts.HomeDir)
	}
	raw, existed, err := readOptionalFile(path)
	if err != nil {
		return "", false, fmt.Errorf("read %s: %w", path, err)
	}
	if !existed {
		if opts.T3Create {
			return path, true, nil
		}
		return "", false, nil
	}
	if opts.T3Create {
		return path, true, nil
	}
	var root map[string]any
	if err := json.Unmarshal(raw, &root); err != nil {
		return "", false, fmt.Errorf("parse %s: %w", path, err)
	}
	instances, ok := root["providerInstances"].(map[string]any)
	if !ok {
		return "", false, nil
	}
	if _, hasInst := instances[opts.T3Instance]; !hasInst {
		return "", false, nil
	}
	return path, true, nil
}

func discoverClaudeManifestTarget(opts syncClientOptions) (string, bool) {
	if opts.NoClaudeManifest {
		return "", false
	}
	path := strings.TrimSpace(opts.ClaudeManifestPath)
	if path == "" {
		path = strings.TrimSpace(os.Getenv("TARMAC_CLAUDE_MANIFEST"))
	}
	if path == "" {
		return "", false
	}
	return expandHome(path, opts.HomeDir), true
}

func resolveSyncConnection(opts syncClientOptions, piTargets []syncPiTarget) (string, string, error) {
	coordURL := strings.TrimSpace(opts.RawURL)
	if coordURL == "" {
		coordURL = strings.TrimSpace(os.Getenv("TARMAC_URL"))
	}
	apiKey := strings.TrimSpace(os.Getenv("TARMAC_KEY"))
	if opts.KeyFile != "" {
		raw, err := os.ReadFile(expandHome(opts.KeyFile, opts.HomeDir))
		if err != nil {
			return "", "", fmt.Errorf("read --key-file: %w", err)
		}
		apiKey = strings.TrimSpace(string(raw))
	} else if kf := strings.TrimSpace(os.Getenv("TARMAC_KEY_FILE")); apiKey == "" && kf != "" {
		raw, err := os.ReadFile(expandHome(kf, opts.HomeDir))
		if err != nil {
			return "", "", fmt.Errorf("read TARMAC_KEY_FILE: %w", err)
		}
		apiKey = strings.TrimSpace(string(raw))
	}

	// Fall back to baseUrl and apiKey already configured in an existing Pi models.json.
	for _, t := range piTargets {
		if !t.HasModelsFile {
			continue
		}
		raw, err := os.ReadFile(t.ModelsPath)
		if err != nil {
			continue
		}
		u, k := extractPiProviderConn(raw, opts.Provider)
		if coordURL == "" && u != "" {
			coordURL = stripTrailingV1(u)
		}
		if apiKey == "" && k != "" && !strings.HasPrefix(k, "${") {
			apiKey = k
		}
	}

	if coordURL == "" {
		coordURL = "http://127.0.0.1:8092"
	}
	coordURL = stripTrailingV1(coordURL)
	if apiKey == "" {
		return "", "", fmt.Errorf("no Tarmac API key found (pass --key-file, set TARMAC_KEY_FILE/TARMAC_KEY, or configure providers.%s.apiKey in models.json)", opts.Provider)
	}
	return coordURL, apiKey, nil
}

func fetchClientCatalog(coordURL, apiKey, ifNoneMatch string, timeout time.Duration) (export.ClientCatalog, string, bool, error) {
	req, err := http.NewRequest(http.MethodGet, strings.TrimRight(coordURL, "/")+"/v1/tarmac/catalog", nil)
	if err != nil {
		return export.ClientCatalog{}, "", false, err
	}
	if apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+apiKey)
	}
	if ifNoneMatch != "" {
		req.Header.Set("If-None-Match", ifNoneMatch)
	}
	client := &http.Client{Timeout: timeout}
	resp, err := client.Do(req)
	if err != nil {
		return export.ClientCatalog{}, "", false, fmt.Errorf("GET /v1/tarmac/catalog: %w", err)
	}
	defer resp.Body.Close()

	etag := strings.TrimSpace(resp.Header.Get("ETag"))
	if resp.StatusCode == http.StatusNotModified {
		if etag == "" {
			etag = ifNoneMatch
		}
		return export.ClientCatalog{}, etag, true, nil
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return export.ClientCatalog{}, "", false, err
	}
	if resp.StatusCode != http.StatusOK {
		return export.ClientCatalog{}, "", false, fmt.Errorf("GET /v1/tarmac/catalog: HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}
	var catalog export.ClientCatalog
	if err := json.Unmarshal(body, &catalog); err != nil {
		return export.ClientCatalog{}, "", false, fmt.Errorf("decode /v1/tarmac/catalog: %w", err)
	}
	if catalog.CatalogVersion < export.ClientCatalogVersion && len(catalog.Entries) == 0 {
		return export.ClientCatalog{}, "", false, fmt.Errorf("coordinator at %s serves catalog v1 without entries; upgrade coordinator binary first", coordURL)
	}
	return catalog, etag, false, nil
}

func catalogPiDefaults(c export.ClientCatalog) *types.PiClientDefaults {
	if c.ClientDefaults == nil {
		return nil
	}
	return c.ClientDefaults.Pi
}

func modelsHasProvider(raw []byte, provider string) bool {
	var root map[string]any
	if err := json.Unmarshal(raw, &root); err != nil {
		return false
	}
	provs, ok := root["providers"].(map[string]any)
	if !ok {
		return false
	}
	_, exists := provs[provider]
	return exists
}

func modelsHasProviderKey(raw []byte, provider string) bool {
	_, k := extractPiProviderConn(raw, provider)
	return k != "" && !strings.HasPrefix(k, "${")
}

func extractPiProviderConn(raw []byte, provider string) (baseURL, apiKey string) {
	var root map[string]any
	if err := json.Unmarshal(raw, &root); err != nil {
		return "", ""
	}
	provs, ok := root["providers"].(map[string]any)
	if !ok {
		return "", ""
	}
	p, ok := provs[provider].(map[string]any)
	if !ok {
		return "", ""
	}
	baseURL, _ = p["baseUrl"].(string)
	apiKey, _ = p["apiKey"].(string)
	return strings.TrimSpace(baseURL), strings.TrimSpace(apiKey)
}

func stripTrailingV1(raw string) string {
	s := strings.TrimRight(strings.TrimSpace(raw), "/")
	s = strings.TrimSuffix(s, "/v1")
	return strings.TrimRight(s, "/")
}

func expandHome(p, home string) string {
	if p == "~" {
		return home
	}
	if strings.HasPrefix(p, "~/") {
		return filepath.Join(home, p[2:])
	}
	return p
}

func readOptionalFile(path string) ([]byte, bool, error) {
	raw, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, false, nil
	}
	if err != nil {
		return nil, false, err
	}
	return raw, true, nil
}

func filePermOrDefault(path string, def fs.FileMode) fs.FileMode {
	if info, err := os.Stat(path); err == nil {
		return info.Mode().Perm()
	}
	return def
}

func atomicWriteFile(path string, data []byte, perm fs.FileMode) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, "."+filepath.Base(path)+".tmp-*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	cleanup := func() {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
	}
	if err := tmp.Chmod(perm); err != nil {
		cleanup()
		return err
	}
	if _, err := tmp.Write(data); err != nil {
		cleanup()
		return err
	}
	if err := tmp.Sync(); err != nil {
		cleanup()
		return err
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	if err := os.Rename(tmpName, path); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	return nil
}

func loadSyncState(path string) syncClientState {
	raw, err := os.ReadFile(path)
	if err != nil {
		return syncClientState{
			FileDigests: map[string]string{},
			ManagedKeys: map[string]export.PiManagedKeys{},
		}
	}
	var st syncClientState
	if err := json.Unmarshal(raw, &st); err != nil {
		return syncClientState{
			FileDigests: map[string]string{},
			ManagedKeys: map[string]export.PiManagedKeys{},
		}
	}
	if st.FileDigests == nil {
		st.FileDigests = map[string]string{}
	}
	if st.ManagedKeys == nil {
		st.ManagedKeys = map[string]export.PiManagedKeys{}
	}
	return st
}

func saveSyncState(path string, st syncClientState) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	data, err := export.MarshalJSONIndent(st)
	if err != nil {
		return err
	}
	return atomicWriteFile(path, data, 0o600)
}

func collectTrackedPaths(piTargets []syncPiTarget, t3Path string, syncT3 bool, claudePath string, syncClaude bool, opts syncClientOptions) []string {
	var paths []string
	for _, t := range piTargets {
		paths = append(paths, t.ModelsPath)
		if !opts.NoSettings {
			if _, err := os.Stat(t.SettingsPath); err == nil || (opts.Init && t.IsDedicatedLocal) {
				paths = append(paths, t.SettingsPath)
			}
		}
		if !opts.NoAgents && t.IsDedicatedLocal {
			if raw, err := os.ReadFile(t.AgentsPath); err == nil {
				if opts.CreateAgentsInventory || (strings.Contains(string(raw), export.AgentsInventoryBegin) && strings.Contains(string(raw), export.AgentsInventoryEnd)) {
					paths = append(paths, t.AgentsPath)
				}
			}
		}
	}
	if syncT3 {
		paths = append(paths, t3Path)
	}
	if syncClaude {
		paths = append(paths, claudePath)
	}
	return paths
}

func allDigestsMatch(paths []string, saved map[string]string) bool {
	if len(paths) == 0 || len(paths) != len(saved) {
		return false
	}
	for _, p := range paths {
		want, ok := saved[p]
		if !ok || want == "" {
			return false
		}
		raw, err := os.ReadFile(p)
		if err != nil {
			return false
		}
		if sha256Hex(raw) != want {
			return false
		}
	}
	return true
}

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func redactAPIKeys(s string) string {
	return apiKeyRedactRE.ReplaceAllString(s, `${1}"<REDACTED>"`)
}

// formatSimpleDiff emits a concise line-oriented diff with secrets redacted.
func formatSimpleDiff(oldText, newText string, redact bool) string {
	if redact {
		oldText = redactAPIKeys(oldText)
		newText = redactAPIKeys(newText)
	}
	oldLines := splitLines(oldText)
	newLines := splitLines(newText)
	oldSet := make(map[string]int, len(oldLines))
	for _, l := range oldLines {
		oldSet[l]++
	}
	newSet := make(map[string]int, len(newLines))
	for _, l := range newLines {
		newSet[l]++
	}
	var b strings.Builder
	shown := 0
	const maxLines = 40
	for _, l := range oldLines {
		if newSet[l] > 0 {
			newSet[l]--
			continue
		}
		if shown < maxLines {
			fmt.Fprintf(&b, "    - %s\n", l)
		}
		shown++
	}
	oldCheck := make(map[string]int, len(oldLines))
	for _, l := range oldLines {
		oldCheck[l]++
	}
	for _, l := range newLines {
		if oldCheck[l] > 0 {
			oldCheck[l]--
			continue
		}
		if shown < maxLines {
			fmt.Fprintf(&b, "    + %s\n", l)
		}
		shown++
	}
	if shown > maxLines {
		fmt.Fprintf(&b, "    ... (%d more changed lines)\n", shown-maxLines)
	}
	return b.String()
}

func splitLines(s string) []string {
	if s == "" {
		return nil
	}
	return strings.Split(strings.TrimRight(s, "\n"), "\n")
}
