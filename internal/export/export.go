// Package export derives client configuration surfaces (Pi models.json, T3
// customModels, Claude Code router manifests & shell exports, and fleet
// inventory JSON/Markdown) directly from coordinator.yaml and node recipes.
package export

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"
	"unicode/utf8"

	"github.com/danexpo/tarmac/internal/config"
	"github.com/danexpo/tarmac/internal/types"
)

// Supported client surface names.
const (
	SurfacePi     = "pi"
	SurfaceT3     = "t3"
	SurfaceClaude = "claude"

	// ClientCatalogVersion identifies the schema version returned by GET /v1/tarmac/catalog.
	ClientCatalogVersion = 2

	// Marker comments delimiting the auto-synced inventory table inside AGENTS.md.
	AgentsInventoryBegin = "<!-- BEGIN TARMAC-FLEET-INVENTORY -->"
	AgentsInventoryEnd   = "<!-- END TARMAC-FLEET-INVENTORY -->"
)

// CatalogEntry is one resolved logical model or alias ready for client export.
type CatalogEntry struct {
	ID                      string             `json:"id"`
	PrimaryModel            string             `json:"primary_model"`
	IsAlias                 bool               `json:"is_alias"`
	DisplayName             string             `json:"display_name"`
	Listed                  bool               `json:"listed"`
	ContextWindow           int                `json:"context_window"`
	MaxOutputTokens         int                `json:"max_output_tokens"`
	AutoCompactWindow       int                `json:"auto_compact_window,omitempty"`
	Vision                  bool               `json:"vision"`
	Tools                   bool               `json:"tools"`
	Reasoning               bool               `json:"reasoning"`
	ThinkingFormat          string             `json:"thinking_format"`
	ChatTemplateKwargs      map[string]any     `json:"chat_template_kwargs,omitempty"`
	ThinkingLevelMap        map[string]*string `json:"thinking_level_map,omitempty"`
	DefaultThinkingLevel    string             `json:"default_thinking_level,omitempty"`
	CompactionReserveTokens int                `json:"compaction_reserve_tokens,omitempty"`
	HaikuModel              string             `json:"haiku_model,omitempty"`
	PinRecipe               string             `json:"pin_recipe,omitempty"`
	PriorityOverride        string             `json:"priority_override,omitempty"`
	CandidateRecipes        []string           `json:"candidate_recipes,omitempty"`
	Surfaces                []string           `json:"surfaces"`
	Order                   int                `json:"order,omitempty"`
	Note                    string             `json:"note,omitempty"`
}

// HasSurface reports whether the entry is exported to the named surface.
func (e CatalogEntry) HasSurface(surface string) bool {
	return slices.Contains(e.Surfaces, surface)
}

// DefaultMaxOutputTokens derives a conservative max output token budget from a
// model's effective context window.
func DefaultMaxOutputTokens(ctxTokens int) int {
	var maxOut int
	switch {
	case ctxTokens >= 262144:
		maxOut = 32768
	case ctxTokens >= 98304:
		maxOut = 24576
	case ctxTokens >= 49152:
		maxOut = 16384
	default:
		maxOut = 10240
	}
	if ctxTokens > 0 && maxOut > ctxTokens/3 {
		maxOut = ctxTokens / 3
		if maxOut < 1024 && ctxTokens >= 1024 {
			maxOut = 1024
		}
	}
	return maxOut
}

// DefaultAutoCompactWindow derives a Claude Code auto-compaction window below
// the hard context ceiling, or 0 when Claude Code's built-in threshold should
// apply (Claude Code ignores values below 100,000).
func DefaultAutoCompactWindow(ctxTokens, maxOut int) int {
	if ctxTokens < 120000 {
		return 0
	}
	compact := ctxTokens - maxOut - 6000
	if compact < 100000 {
		return 0
	}
	return compact
}

// BuildCatalog resolves every primary model and alias in cfg into an ordered
// list of CatalogEntry values.
func BuildCatalog(cfg *config.CoordinatorConfig) []CatalogEntry {
	if cfg == nil {
		return nil
	}
	modelIDs := make([]string, 0, len(cfg.Models))
	for id := range cfg.Models {
		modelIDs = append(modelIDs, id)
	}
	sort.Strings(modelIDs)

	entries := make([]CatalogEntry, 0, len(modelIDs)*2)
	for _, id := range modelIDs {
		m := cfg.Models[id]
		m.ID = id
		rm, _ := config.ResolveModel(cfg, id)
		entries = append(entries, buildEntry(id, false, rm, m.DisplayName, m.Client, nil))

		aliasIDs := make([]string, 0, len(m.Aliases))
		for a := range m.Aliases {
			aliasIDs = append(aliasIDs, a)
		}
		sort.Strings(aliasIDs)
		for _, a := range aliasIDs {
			al := m.Aliases[a]
			arm, _ := config.ResolveModel(cfg, a)
			name := al.DisplayName
			if name == "" {
				if m.DisplayName != "" {
					name = fmt.Sprintf("%s (%s)", m.DisplayName, a)
				} else {
					name = a
				}
			}
			entries = append(entries, buildEntry(a, true, arm, name, m.Client, al.Client))
		}
	}

	sort.SliceStable(entries, func(i, j int) bool {
		a, b := entries[i], entries[j]
		aHasOrd := a.Order > 0
		bHasOrd := b.Order > 0
		if aHasOrd != bHasOrd {
			return aHasOrd
		}
		if aHasOrd && a.Order != b.Order {
			return a.Order < b.Order
		}
		if a.IsAlias != b.IsAlias {
			return !a.IsAlias
		}
		return a.ID < b.ID
	})
	return entries
}

func buildEntry(id string, isAlias bool, rm config.ResolvedModel, displayName string, parentHints, aliasHints *types.ClientHints) CatalogEntry {
	if displayName == "" {
		displayName = id
	}
	ctxTokens := rm.Envelope.Context

	// Reasoning defaults to true unless explicitly disabled.
	reasoning := true
	if parentHints != nil && parentHints.Reasoning != nil {
		reasoning = *parentHints.Reasoning
	}
	if aliasHints != nil && aliasHints.Reasoning != nil {
		reasoning = *aliasHints.Reasoning
	}

	// Output budget & compaction window: inherit from parent only when the alias
	// keeps the parent's context window; otherwise derive fresh from the
	// overridden context unless the alias sets an explicit value.
	maxOut := 0
	if (!isAlias || rm.ContextOverride == 0) && parentHints != nil && parentHints.MaxOutputTokens > 0 {
		maxOut = parentHints.MaxOutputTokens
	}
	if aliasHints != nil && aliasHints.MaxOutputTokens > 0 {
		maxOut = aliasHints.MaxOutputTokens
	}
	if maxOut <= 0 {
		maxOut = DefaultMaxOutputTokens(ctxTokens)
	}

	autoCompact := 0
	if (!isAlias || rm.ContextOverride == 0) && parentHints != nil && parentHints.AutoCompactWindow > 0 {
		autoCompact = parentHints.AutoCompactWindow
	}
	if aliasHints != nil && aliasHints.AutoCompactWindow > 0 {
		autoCompact = aliasHints.AutoCompactWindow
	}
	if autoCompact == 0 {
		autoCompact = DefaultAutoCompactWindow(ctxTokens, maxOut)
	}

	// Thinking format / level map / chat template kwargs inherit from parent.
	thinkingFormat := ""
	if parentHints != nil && parentHints.ThinkingFormat != "" {
		thinkingFormat = parentHints.ThinkingFormat
	}
	if aliasHints != nil && aliasHints.ThinkingFormat != "" {
		thinkingFormat = aliasHints.ThinkingFormat
	}

	var levelMap map[string]*string
	if parentHints != nil && len(parentHints.ThinkingLevelMap) > 0 {
		levelMap = cloneStringPtrMap(parentHints.ThinkingLevelMap)
	}
	if aliasHints != nil && len(aliasHints.ThinkingLevelMap) > 0 {
		levelMap = cloneStringPtrMap(aliasHints.ThinkingLevelMap)
	}

	var chatKwargs map[string]any
	if parentHints != nil && len(parentHints.ChatTemplateKwargs) > 0 {
		chatKwargs = cloneAnyMap(parentHints.ChatTemplateKwargs)
	}
	if aliasHints != nil && len(aliasHints.ChatTemplateKwargs) > 0 {
		chatKwargs = cloneAnyMap(aliasHints.ChatTemplateKwargs)
	}

	if thinkingFormat == "" {
		if len(levelMap) > 0 {
			thinkingFormat = "openai"
		} else {
			thinkingFormat = "chat-template"
		}
	}
	if thinkingFormat == "chat-template" && reasoning && len(chatKwargs) == 0 {
		chatKwargs = map[string]any{"enable_thinking": true}
	}

	haiku := ""
	if parentHints != nil && parentHints.HaikuModel != "" {
		haiku = parentHints.HaikuModel
	}
	if aliasHints != nil && aliasHints.HaikuModel != "" {
		haiku = aliasHints.HaikuModel
	}

	defaultThinking := ""
	if parentHints != nil && parentHints.DefaultThinkingLevel != "" {
		defaultThinking = parentHints.DefaultThinkingLevel
	}
	if aliasHints != nil && aliasHints.DefaultThinkingLevel != "" {
		defaultThinking = aliasHints.DefaultThinkingLevel
	}

	// Compaction reserve tokens inherit from parent when the alias keeps the
	// parent's context window (including an explicit override equal to parent context).
	compactionReserve := 0
	sameCtx := !isAlias || rm.ContextOverride == 0 || rm.ContextOverride == rm.Model.Guaranteed.Context
	if sameCtx && parentHints != nil && parentHints.CompactionReserveTokens > 0 {
		compactionReserve = parentHints.CompactionReserveTokens
	}
	if aliasHints != nil && aliasHints.CompactionReserveTokens > 0 {
		compactionReserve = aliasHints.CompactionReserveTokens
	}

	// Per-entry metadata (surfaces, order, note) do not inherit across aliases.
	own := parentHints
	if isAlias {
		own = aliasHints
	}

	var surfaces []string
	if own != nil && own.Surfaces != nil {
		surfaces = slices.Clone(own.Surfaces)
	} else if !isAlias {
		surfaces = []string{SurfacePi, SurfaceT3, SurfaceClaude}
	} else {
		surfaces = []string{SurfaceClaude}
	}

	order := 0
	note := ""
	if own != nil {
		order = own.Order
		note = own.Note
	}

	prio := ""
	if rm.PriorityOverride != types.PriorityUnset {
		prio = rm.PriorityOverride.String()
	}

	return CatalogEntry{
		ID:                      id,
		PrimaryModel:            rm.ModelID,
		IsAlias:                 isAlias,
		DisplayName:             displayName,
		Listed:                  rm.Model.Listed && !isAlias,
		ContextWindow:           ctxTokens,
		MaxOutputTokens:         maxOut,
		AutoCompactWindow:       autoCompact,
		Vision:                  rm.Envelope.Vision,
		Tools:                   rm.Envelope.Tools,
		Reasoning:               reasoning,
		ThinkingFormat:          thinkingFormat,
		ChatTemplateKwargs:      chatKwargs,
		ThinkingLevelMap:        levelMap,
		DefaultThinkingLevel:    defaultThinking,
		CompactionReserveTokens: compactionReserve,
		HaikuModel:              haiku,
		PinRecipe:               rm.PinRecipe,
		PriorityOverride:        prio,
		CandidateRecipes:        rm.CandidateRecipes(),
		Surfaces:                surfaces,
		Order:                   order,
		Note:                    note,
	}
}

func cloneStringPtrMap(in map[string]*string) map[string]*string {
	out := make(map[string]*string, len(in))
	for k, v := range in {
		if v == nil {
			out[k] = nil
		} else {
			cp := *v
			out[k] = &cp
		}
	}
	return out
}

func cloneAnyMap(in map[string]any) map[string]any {
	out := make(map[string]any, len(in))
	for k, v := range in {
		out[k] = v
	}
	return out
}

// PiOptions controls Pi models.json generation.
type PiOptions struct {
	BaseURL  string // e.g. "http://127.0.0.1:8092/v1" or "http://127.0.0.1:8092"
	Provider string // default "localai"
	APIKey   string // if empty, preserves existing provider apiKey or uses "${TARMAC_API_KEY}"
	Existing []byte // optional existing models.json whose other providers and apiKey are preserved
}

type piCost struct {
	Input      float64 `json:"input"`
	Output     float64 `json:"output"`
	CacheRead  float64 `json:"cacheRead"`
	CacheWrite float64 `json:"cacheWrite"`
}

type piCompat struct {
	ThinkingFormat          string         `json:"thinkingFormat"`
	ChatTemplateKwargs      map[string]any `json:"chatTemplateKwargs,omitempty"`
	SupportsDeveloperRole   bool           `json:"supportsDeveloperRole"`
	SupportsReasoningEffort bool           `json:"supportsReasoningEffort"`
	SupportsStore           bool           `json:"supportsStore"`
	MaxTokensField          string         `json:"maxTokensField"`
}

type piModel struct {
	ID               string             `json:"id"`
	Name             string             `json:"name"`
	Reasoning        bool               `json:"reasoning"`
	Input            []string           `json:"input"`
	ContextWindow    int                `json:"contextWindow"`
	MaxTokens        int                `json:"maxTokens"`
	Cost             piCost             `json:"cost"`
	Compat           piCompat           `json:"compat"`
	ThinkingLevelMap map[string]*string `json:"thinkingLevelMap,omitempty"`
}

type piProvider struct {
	BaseURL string    `json:"baseUrl"`
	API     string    `json:"api"`
	APIKey  string    `json:"apiKey"`
	Models  []piModel `json:"models"`
}

// BuildPiModelsJSON generates a Pi models.json document from cfg.
// If opts.Existing is provided, unrelated providers are preserved and an empty
// opts.APIKey inherits the existing provider's apiKey (or baseUrl if opts.BaseURL
// is empty).
func BuildPiModelsJSON(cfg *config.CoordinatorConfig, opts PiOptions) ([]byte, error) {
	return BuildPiModelsFromCatalog(BuildCatalog(cfg), opts)
}

// BuildPiModelsFromCatalog generates a Pi models.json document directly from
// pre-resolved catalog entries (for example from GET /v1/tarmac/catalog).
func BuildPiModelsFromCatalog(catalog []CatalogEntry, opts PiOptions) ([]byte, error) {
	providerName := strings.TrimSpace(opts.Provider)
	if providerName == "" {
		providerName = "localai"
	}

	root := make(map[string]any)
	providers := make(map[string]any)
	existingAPIKey := ""
	existingBaseURL := ""

	if len(bytes.TrimSpace(opts.Existing)) > 0 {
		if err := json.Unmarshal(opts.Existing, &root); err != nil {
			return nil, fmt.Errorf("parse existing Pi models.json: %w", err)
		}
		if rawProvs, ok := root["providers"].(map[string]any); ok {
			for k, v := range rawProvs {
				providers[k] = v
			}
			if cur, ok := rawProvs[providerName].(map[string]any); ok {
				if k, ok := cur["apiKey"].(string); ok {
					existingAPIKey = k
				}
				if u, ok := cur["baseUrl"].(string); ok {
					existingBaseURL = u
				}
			}
		}
	}

	baseURL := normalizeOpenAIBaseURL(opts.BaseURL)
	if baseURL == "" {
		baseURL = existingBaseURL
	}
	if baseURL == "" {
		baseURL = "http://127.0.0.1:8092/v1"
	}

	apiKey := opts.APIKey
	if apiKey == "" {
		apiKey = existingAPIKey
	}
	if apiKey == "" {
		apiKey = "${TARMAC_API_KEY}"
	}

	models := make([]piModel, 0, len(catalog))
	for _, e := range catalog {
		if !e.HasSurface(SurfacePi) {
			continue
		}
		inputs := []string{"text"}
		if e.Vision {
			inputs = append(inputs, "image")
		}
		compat := piCompat{
			ThinkingFormat:          e.ThinkingFormat,
			SupportsDeveloperRole:   false,
			SupportsReasoningEffort: e.ThinkingFormat == "openai" && e.Reasoning,
			SupportsStore:           false,
			MaxTokensField:          "max_tokens",
		}
		if e.ThinkingFormat == "chat-template" && len(e.ChatTemplateKwargs) > 0 {
			compat.ChatTemplateKwargs = e.ChatTemplateKwargs
		}
		pm := piModel{
			ID:            e.ID,
			Name:          e.DisplayName,
			Reasoning:     e.Reasoning,
			Input:         inputs,
			ContextWindow: e.ContextWindow,
			MaxTokens:     e.MaxOutputTokens,
			Cost:          piCost{},
			Compat:        compat,
		}
		if e.ThinkingFormat == "openai" && len(e.ThinkingLevelMap) > 0 {
			pm.ThinkingLevelMap = e.ThinkingLevelMap
		}
		models = append(models, pm)
	}

	providers[providerName] = piProvider{
		BaseURL: baseURL,
		API:     "openai-completions",
		APIKey:  apiKey,
		Models:  models,
	}
	root["providers"] = providers
	return marshalPrettyJSON(root)
}

func normalizeOpenAIBaseURL(raw string) string {
	s := strings.TrimSpace(raw)
	if s == "" {
		return ""
	}
	s = strings.TrimRight(s, "/")
	if !strings.HasSuffix(s, "/v1") {
		s += "/v1"
	}
	return s
}

// BuildT3CustomModels returns the ordered model IDs for T3's localClaude picker.
func BuildT3CustomModels(cfg *config.CoordinatorConfig) []string {
	return BuildT3CustomModelsFromCatalog(BuildCatalog(cfg))
}

// BuildT3CustomModelsFromCatalog returns the ordered model IDs for T3's picker
// from pre-resolved catalog entries.
func BuildT3CustomModelsFromCatalog(catalog []CatalogEntry) []string {
	out := make([]string, 0, len(catalog))
	for _, e := range catalog {
		if e.HasSurface(SurfaceT3) {
			out = append(out, e.ID)
		}
	}
	return out
}

// MergeT3Settings merges customModels into providerInstances.<instance>.config.customModels
// of an existing T3 settings.json without touching unrelated settings.
func MergeT3Settings(existing []byte, instance string, models []string) ([]byte, error) {
	if strings.TrimSpace(instance) == "" {
		instance = "localClaude"
	}
	root := make(map[string]any)
	if len(bytes.TrimSpace(existing)) > 0 {
		if err := json.Unmarshal(existing, &root); err != nil {
			return nil, fmt.Errorf("parse existing T3 settings.json: %w", err)
		}
	}
	instances, ok := root["providerInstances"].(map[string]any)
	if !ok || instances == nil {
		instances = make(map[string]any)
		root["providerInstances"] = instances
	}
	inst, ok := instances[instance].(map[string]any)
	if !ok || inst == nil {
		inst = make(map[string]any)
		instances[instance] = inst
	}
	instCfg, ok := inst["config"].(map[string]any)
	if !ok || instCfg == nil {
		instCfg = make(map[string]any)
		inst["config"] = instCfg
	}
	instCfg["customModels"] = models
	return marshalPrettyJSON(root)
}

// ClaudeModelEntry holds the per-model runtime parameters needed by Claude Code
// launcher wrappers (such as bin/claude-router).
type ClaudeModelEntry struct {
	Model             string `json:"model"`
	PrimaryModel      string `json:"primary_model"`
	DisplayName       string `json:"display_name"`
	ContextTokens     int    `json:"context_tokens"`
	MaxOutputTokens   int    `json:"max_output_tokens"`
	AutoCompactWindow int    `json:"auto_compact_window,omitempty"`
	HaikuModel        string `json:"haiku_model,omitempty"`
	Vision            bool   `json:"vision"`
	Tools             bool   `json:"tools"`
}

// ClaudeManifest is the machine-readable manifest exported by `tarmac export claude`
// and served live at GET /v1/tarmac/catalog.
type ClaudeManifest struct {
	AllowedModels []string                    `json:"allowed_models"`
	Models        map[string]ClaudeModelEntry `json:"models"`
}

// BuildClaudeManifest builds the Claude Code allowlist and per-model window map.
func BuildClaudeManifest(cfg *config.CoordinatorConfig) ClaudeManifest {
	return BuildClaudeManifestFromCatalog(BuildCatalog(cfg))
}

// BuildClaudeManifestFromCatalog builds a ClaudeManifest from pre-resolved entries.
func BuildClaudeManifestFromCatalog(catalog []CatalogEntry) ClaudeManifest {
	m := ClaudeManifest{
		AllowedModels: make([]string, 0, len(catalog)),
		Models:        make(map[string]ClaudeModelEntry, len(catalog)),
	}
	for _, e := range catalog {
		if !e.HasSurface(SurfaceClaude) {
			continue
		}
		m.AllowedModels = append(m.AllowedModels, e.ID)
		m.Models[e.ID] = ClaudeModelEntry{
			Model:             e.ID,
			PrimaryModel:      e.PrimaryModel,
			DisplayName:       e.DisplayName,
			ContextTokens:     e.ContextWindow,
			MaxOutputTokens:   e.MaxOutputTokens,
			AutoCompactWindow: e.AutoCompactWindow,
			HaikuModel:        e.HaikuModel,
			Vision:            e.Vision,
			Tools:             e.Tools,
		}
	}
	return m
}

// ClientCatalog is the backwards-compatible response payload served by
// GET /v1/tarmac/catalog. Top-level allowed_models and models preserve the
// ClaudeManifest contract while entries, client_defaults, and inventory support
// multi-surface client synchronization (Pi, T3, AGENTS.md, and Claude Code).
type ClientCatalog struct {
	CatalogVersion int                         `json:"catalog_version"`
	AllowedModels  []string                    `json:"allowed_models"`
	Models         map[string]ClaudeModelEntry `json:"models"`
	Entries        []CatalogEntry              `json:"entries"`
	ClientDefaults *types.ClientConfig         `json:"client_defaults,omitempty"`
	Inventory      *Inventory                  `json:"inventory,omitempty"`
}

// BuildClientCatalog constructs a ClientCatalog from already-filtered catalog
// entries, optional fleet client defaults, and optional node recipes.
func BuildClientCatalog(entries []CatalogEntry, defaults *types.ClientConfig, byNode map[string]map[string]types.RecipeSpec) ClientCatalog {
	claude := BuildClaudeManifestFromCatalog(entries)
	inv := BuildInventoryFromCatalog(entries, byNode)
	return ClientCatalog{
		CatalogVersion: ClientCatalogVersion,
		AllowedModels:  claude.AllowedModels,
		Models:         claude.Models,
		Entries:        entries,
		ClientDefaults: defaults,
		Inventory:      &inv,
	}
}

// FormatClaudeEnv formats POSIX shell export/unset lines for a single model.
func FormatClaudeEnv(entry ClaudeModelEntry) string {
	var b strings.Builder
	fmt.Fprintf(&b, "export ANTHROPIC_MODEL=%q\n", entry.Model)
	fmt.Fprintf(&b, "export ANTHROPIC_DEFAULT_OPUS_MODEL=%q\n", entry.Model)
	fmt.Fprintf(&b, "export ANTHROPIC_DEFAULT_SONNET_MODEL=%q\n", entry.Model)
	haiku := entry.HaikuModel
	if haiku == "" {
		haiku = entry.Model
	}
	fmt.Fprintf(&b, "export ANTHROPIC_DEFAULT_HAIKU_MODEL=%q\n", haiku)
	if entry.HaikuModel != "" {
		fmt.Fprintf(&b, "export TARMAC_HAIKU_MODEL=%q\n", entry.HaikuModel)
	} else {
		b.WriteString("unset TARMAC_HAIKU_MODEL\n")
	}
	fmt.Fprintf(&b, "export CLAUDE_CODE_MAX_CONTEXT_TOKENS=%d\n", entry.ContextTokens)
	fmt.Fprintf(&b, "export CLAUDE_CODE_MAX_OUTPUT_TOKENS=%d\n", entry.MaxOutputTokens)
	if entry.AutoCompactWindow >= 100000 {
		fmt.Fprintf(&b, "export CLAUDE_CODE_AUTO_COMPACT_WINDOW=%d\n", entry.AutoCompactWindow)
	} else {
		b.WriteString("unset CLAUDE_CODE_AUTO_COMPACT_WINDOW\n")
	}
	return b.String()
}

// InventoryRecipe is one node recipe flattened for fleet docs and monitoring tools.
type InventoryRecipe struct {
	Node                     string             `json:"node"`
	Recipe                   string             `json:"recipe"`
	Model                    string             `json:"model,omitempty"`
	Service                  string             `json:"service,omitempty"`
	Context                  int                `json:"context,omitempty"`
	MaxPoolContext           int                `json:"max_pool_context,omitempty"`
	Slots                    int                `json:"slots"`
	InteractiveReservedSlots int                `json:"interactive_reserved_slots,omitempty"`
	Vision                   bool               `json:"vision"`
	Tools                    bool               `json:"tools"`
	Backend                  string             `json:"backend,omitempty"`
	GPUCount                 int                `json:"gpu_count,omitempty"`
	Devices                  []string           `json:"devices,omitempty"`
	MinFreeVRAMGB            float64            `json:"min_free_vram_gb,omitempty"`
	RAMGB                    float64            `json:"ram_gb,omitempty"`
	Driver                   string             `json:"driver"`
	TTLS                     *int               `json:"ttl_s,omitempty"`
	TelemetryAdapter         string             `json:"telemetry_adapter"`
	ProtocolAdapter          string             `json:"protocol_adapter"`
	Upstream                 string             `json:"upstream,omitempty"`
	Priors                   types.RecipePriors `json:"priors"`
}

// Inventory is the complete machine-readable fleet inventory derived from
// coordinator.yaml and per-node recipe YAMLs.
type Inventory struct {
	Models        []CatalogEntry    `json:"models"`
	Recipes       []InventoryRecipe `json:"recipes"`
	FriendlyNames map[string]string `json:"friendly_names"`
	TelemetryByID map[string]string `json:"telemetry_by_id"`
	SlotsByID     map[string]int    `json:"slots_by_id"`
}

// BuildInventory merges coordinator models/aliases with per-node recipes into a
// single machine-readable inventory suitable for monitors and fleet docs.
func BuildInventory(cfg *config.CoordinatorConfig, byNode map[string]map[string]types.RecipeSpec) Inventory {
	return BuildInventoryFromCatalog(BuildCatalog(cfg), byNode)
}

// BuildInventoryFromCatalog builds an Inventory from pre-resolved catalog entries
// and per-node recipes.
func BuildInventoryFromCatalog(catalog []CatalogEntry, byNode map[string]map[string]types.RecipeSpec) Inventory {
	inv := Inventory{
		Models:        catalog,
		Recipes:       make([]InventoryRecipe, 0),
		FriendlyNames: make(map[string]string),
		TelemetryByID: make(map[string]string),
		SlotsByID:     make(map[string]int),
	}

	recipeByName := make(map[string]InventoryRecipe)
	nodes := make([]string, 0, len(byNode))
	for n := range byNode {
		nodes = append(nodes, n)
	}
	sort.Strings(nodes)
	for _, n := range nodes {
		recs := byNode[n]
		rNames := make([]string, 0, len(recs))
		for rn := range recs {
			rNames = append(rNames, rn)
		}
		sort.Strings(rNames)
		for _, rn := range rNames {
			r := recs[rn]
			gpuCount := r.Requires.GPUCount
			if gpuCount == 0 && len(r.Requires.Devices) > 0 {
				gpuCount = len(r.Requires.Devices)
			}
			ir := InventoryRecipe{
				Node:                     n,
				Recipe:                   r.Name,
				Model:                    r.Model,
				Service:                  r.Service,
				Context:                  r.Capabilities.Context,
				MaxPoolContext:           r.Capabilities.EffectiveMaxPoolContext(),
				Slots:                    r.Capabilities.EffectiveSlots(),
				InteractiveReservedSlots: r.Capabilities.InteractiveReservedSlots,
				Vision:                   r.Capabilities.Vision,
				Tools:                    r.Capabilities.Tools,
				Backend:                  r.Requires.Backend,
				GPUCount:                 gpuCount,
				Devices:                  slices.Clone(r.Requires.Devices),
				MinFreeVRAMGB:            r.Requires.MinFreeVRAMGB,
				RAMGB:                    r.Requires.RAMGB,
				Driver:                   r.Lifecycle.Driver,
				TTLS:                     r.Lifecycle.TTLS,
				TelemetryAdapter:         r.Telemetry.Adapter,
				ProtocolAdapter:          r.Protocol.Adapter,
				Upstream:                 r.Protocol.Upstream,
				Priors:                   r.Priors,
			}
			inv.Recipes = append(inv.Recipes, ir)
			recipeByName[r.Name] = ir
			inv.TelemetryByID[r.Name] = r.Telemetry.Adapter
			inv.SlotsByID[r.Name] = ir.Slots
			if r.Service != "" {
				inv.FriendlyNames[r.Service] = r.Service
				inv.FriendlyNames[r.Name] = r.Service
				inv.TelemetryByID[r.Service] = r.Telemetry.Adapter
				inv.SlotsByID[r.Service] = ir.Slots
			}
		}
	}

	for _, e := range catalog {
		inv.FriendlyNames[e.ID] = e.DisplayName
		if e.PinRecipe != "" {
			if ir, ok := recipeByName[e.PinRecipe]; ok {
				inv.TelemetryByID[e.ID] = ir.TelemetryAdapter
				inv.SlotsByID[e.ID] = ir.Slots
				// Prefer the pinned alias's human display name for the recipe too.
				inv.FriendlyNames[e.PinRecipe] = e.DisplayName
			}
		} else if len(e.CandidateRecipes) > 0 {
			if ir, ok := recipeByName[e.CandidateRecipes[0]]; ok {
				if _, exists := inv.TelemetryByID[e.ID]; !exists {
					inv.TelemetryByID[e.ID] = ir.TelemetryAdapter
				}
				if _, exists := inv.SlotsByID[e.ID]; !exists {
					inv.SlotsByID[e.ID] = ir.Slots
				}
				if _, exists := inv.FriendlyNames[ir.Recipe]; !exists && len(e.CandidateRecipes) == 1 {
					inv.FriendlyNames[ir.Recipe] = e.DisplayName
				}
			}
		}
	}
	return inv
}

// FormatInventoryMarkdown renders a compact Markdown summary of logical models
// and node recipes suitable for AGENTS.md or fleet runbooks.
func FormatInventoryMarkdown(inv Inventory) string {
	var b strings.Builder
	b.WriteString("| Model / Alias | Name | Ctx | Vision | Recipes / Pin | Notes |\n")
	b.WriteString("|---|---|---|---|---|---|\n")
	for _, e := range inv.Models {
		idCol := fmt.Sprintf("`%s`", e.ID)
		if e.IsAlias {
			idCol += " *(alias)*"
		} else if !e.Listed {
			idCol += " *(unlisted)*"
		}
		vis := "no"
		if e.Vision {
			vis = "yes"
		}
		recCol := ""
		if e.PinRecipe != "" {
			recCol = fmt.Sprintf("pin `%s`", e.PinRecipe)
		} else {
			parts := make([]string, len(e.CandidateRecipes))
			for i, r := range e.CandidateRecipes {
				parts[i] = fmt.Sprintf("`%s`", r)
			}
			recCol = strings.Join(parts, ", ")
		}
		note := e.Note
		if e.PriorityOverride != "" {
			if note != "" {
				note += "; "
			}
			note += "priority=" + e.PriorityOverride
		}
		fmt.Fprintf(&b, "| %s | %s | %s | %s | %s | %s |\n",
			idCol, escapePipe(e.DisplayName), formatTokens(e.ContextWindow), vis, recCol, escapePipe(note))
	}

	if len(inv.Recipes) > 0 {
		b.WriteString("\n| Node | Recipe | Target | GPUs | Ctx (Pool) | Slots | Priors (dec/pre/load) | Driver |\n")
		b.WriteString("|---|---|---|---|---|---|---|---|\n")
		for _, r := range inv.Recipes {
			target := r.Model
			if target == "" {
				target = "service:" + r.Service
			}
			gpuCol := "-"
			if r.GPUCount > 0 {
				if r.Backend != "" {
					gpuCol = fmt.Sprintf("%d× %s", r.GPUCount, r.Backend)
				} else {
					gpuCol = fmt.Sprintf("%d", r.GPUCount)
				}
			}
			ctxCol := "-"
			if r.Context > 0 {
				ctxCol = formatTokens(r.Context)
				if r.MaxPoolContext > 0 && r.MaxPoolContext != r.Context {
					ctxCol = fmt.Sprintf("%s (%s)", formatTokens(r.Context), formatTokens(r.MaxPoolContext))
				}
			}
			priorsCol := "-"
			if r.Priors.DecodeTPS > 0 || r.Priors.PrefillTPS > 0 {
				priorsCol = fmt.Sprintf("%.0f / %.0f t/s · %.0fs", r.Priors.DecodeTPS, r.Priors.PrefillTPS, r.Priors.ColdLoadS)
			}
			drv := r.Driver
			if r.TTLS != nil && *r.TTLS > 0 {
				drv = fmt.Sprintf("%s (ttl %ds)", drv, *r.TTLS)
			}
			fmt.Fprintf(&b, "| `%s` | `%s` | `%s` | %s | %s | %d | %s | %s |\n",
				r.Node, r.Recipe, target, gpuCol, ctxCol, r.Slots, priorsCol, drv)
		}
	}
	return b.String()
}

func formatTokens(n int) string {
	if n <= 0 {
		return "-"
	}
	if n%1024 == 0 {
		return fmt.Sprintf("%dK", n/1024)
	}
	return fmt.Sprintf("%d", n)
}

func escapePipe(s string) string {
	return strings.ReplaceAll(s, "|", "\\|")
}

// PiManagedKeys records which provider-prefixed keys in settings.json were last
// managed from the fleet catalog so removing a fleet default cleans it cleanly
// without touching manual per-machine overrides.
type PiManagedKeys struct {
	ThinkingKeys   []string `json:"thinking_keys,omitempty"`
	CompactionKeys []string `json:"compaction_keys,omitempty"`
}

// PiSettingsOptions controls how MergePiSettings updates a Pi settings.json file.
type PiSettingsOptions struct {
	Provider          string        // default "localai"
	AllowDefaultModel bool          // true for dedicated local dirs (e.g. ~/.pi-local), false for personal ~/.pi/agent
	ForceDefaultModel bool          // false = repair-only (set defaultModel only when unset or retired)
	PreviouslyManaged PiManagedKeys // keys managed on the previous sync run
}

// MergePiSettings merges per-model thinking and compaction defaults (and repair-only
// defaultModel when allowed) into an existing Pi settings.json while preserving
// unrelated providers, packages, themes, and hand-edited preferences.
func MergePiSettings(existing []byte, catalog []CatalogEntry, defaults *types.PiClientDefaults, opts PiSettingsOptions) ([]byte, PiManagedKeys, error) {
	provider := strings.TrimSpace(opts.Provider)
	if provider == "" {
		provider = "localai"
	}
	prefix := provider + "/"

	root := make(map[string]any)
	if len(bytes.TrimSpace(existing)) > 0 {
		if err := json.Unmarshal(existing, &root); err != nil {
			return nil, PiManagedKeys{}, fmt.Errorf("parse existing Pi settings.json: %w", err)
		}
	}

	activePi := make(map[string]bool, len(catalog))
	desiredThinking := make(map[string]string)
	desiredCompaction := make(map[string]int)
	for _, e := range catalog {
		if !e.HasSurface(SurfacePi) {
			continue
		}
		activePi[e.ID] = true
		fullID := prefix + e.ID
		if e.DefaultThinkingLevel != "" {
			desiredThinking[fullID] = e.DefaultThinkingLevel
		}
		if e.CompactionReserveTokens > 0 {
			desiredCompaction[fullID] = e.CompactionReserveTokens
		}
	}

	// 1. Repair-only defaultProvider / defaultModel (never touches unrelated providers or personal ~/.pi/agent).
	if opts.AllowDefaultModel && defaults != nil && defaults.DefaultModel != "" && activePi[defaults.DefaultModel] {
		curProv, _ := root["defaultProvider"].(string)
		curModel, _ := root["defaultModel"].(string)
		switch {
		case curProv == "" && curModel == "":
			root["defaultProvider"] = provider
			root["defaultModel"] = defaults.DefaultModel
		case curProv == "" || curProv == provider:
			if opts.ForceDefaultModel || curModel == "" || !activePi[curModel] {
				root["defaultProvider"] = provider
				root["defaultModel"] = defaults.DefaultModel
			}
		}
	}

	// 2. modelThinkingLevels: manage <provider>/* keys declared in catalog and prune retired <provider>/* keys.
	prevThinking := make(map[string]bool, len(opts.PreviouslyManaged.ThinkingKeys))
	for _, k := range opts.PreviouslyManaged.ThinkingKeys {
		prevThinking[k] = true
	}
	thinkingRaw, hasThinking := root["modelThinkingLevels"].(map[string]any)
	thinking := make(map[string]any, len(thinkingRaw)+len(desiredThinking))
	for k, v := range thinkingRaw {
		if strings.HasPrefix(k, prefix) {
			modelID := strings.TrimPrefix(k, prefix)
			if !activePi[modelID] {
				continue // prune retired model
			}
			if prevThinking[k] && desiredThinking[k] == "" {
				continue // previously fleet-managed default removed
			}
		}
		thinking[k] = v
	}
	managedThinking := make([]string, 0, len(desiredThinking))
	for k, v := range desiredThinking {
		thinking[k] = v
		managedThinking = append(managedThinking, k)
	}
	sort.Strings(managedThinking)
	if len(thinking) > 0 {
		root["modelThinkingLevels"] = thinking
	} else if hasThinking {
		delete(root, "modelThinkingLevels")
	}

	// 3. compaction.modelOverrides: manage <provider>/*.reserveTokens and prune retired <provider>/* keys.
	prevCompaction := make(map[string]bool, len(opts.PreviouslyManaged.CompactionKeys))
	for _, k := range opts.PreviouslyManaged.CompactionKeys {
		prevCompaction[k] = true
	}
	compactionRaw, hasCompaction := root["compaction"].(map[string]any)
	var overridesRaw map[string]any
	hasOverrides := false
	if hasCompaction {
		overridesRaw, hasOverrides = compactionRaw["modelOverrides"].(map[string]any)
	}
	overrides := make(map[string]any, len(overridesRaw)+len(desiredCompaction))
	for k, v := range overridesRaw {
		if strings.HasPrefix(k, prefix) {
			modelID := strings.TrimPrefix(k, prefix)
			if !activePi[modelID] {
				continue // prune retired model
			}
			if prevCompaction[k] && desiredCompaction[k] == 0 {
				// Remove only reserveTokens if other custom keys exist on this override object.
				if m, ok := v.(map[string]any); ok {
					cp := cloneAnyMap(m)
					delete(cp, "reserveTokens")
					if len(cp) > 0 {
						overrides[k] = cp
					}
				}
				continue
			}
		}
		overrides[k] = v
	}
	managedCompaction := make([]string, 0, len(desiredCompaction))
	for k, reserve := range desiredCompaction {
		entry := make(map[string]any)
		if cur, ok := overrides[k].(map[string]any); ok {
			entry = cloneAnyMap(cur)
		}
		entry["reserveTokens"] = reserve
		overrides[k] = entry
		managedCompaction = append(managedCompaction, k)
	}
	sort.Strings(managedCompaction)
	if len(overrides) > 0 {
		comp := make(map[string]any)
		if hasCompaction {
			comp = cloneAnyMap(compactionRaw)
		}
		comp["modelOverrides"] = overrides
		root["compaction"] = comp
	} else if hasCompaction && hasOverrides {
		comp := cloneAnyMap(compactionRaw)
		delete(comp, "modelOverrides")
		if len(comp) == 0 {
			delete(root, "compaction")
		} else {
			root["compaction"] = comp
		}
	}

	out, err := marshalPrettyJSON(root)
	if err != nil {
		return nil, PiManagedKeys{}, err
	}
	return out, PiManagedKeys{
		ThinkingKeys:   managedThinking,
		CompactionKeys: managedCompaction,
	}, nil
}

// MergeAgentsMarkdown replaces only the marker-delimited TARMAC-FLEET-INVENTORY
// block inside existing AGENTS.md content, preserving all surrounding rules and
// any external managed blocks (such as KB-MANAGED).
// When existing does not contain the markers and createIfNoMarkers is false,
// it returns existing unchanged with skipped=true.
func MergeAgentsMarkdown(existing, inventoryMD string, createIfNoMarkers bool) (merged string, changed bool, skipped bool) {
	block := fmt.Sprintf("%s\n_Auto-generated from Tarmac catalog; do not edit inside markers._\n\n%s\n%s",
		AgentsInventoryBegin, strings.TrimSpace(inventoryMD), AgentsInventoryEnd)

	start := strings.Index(existing, AgentsInventoryBegin)
	end := strings.Index(existing, AgentsInventoryEnd)
	if start != -1 && end != -1 && end > start {
		afterEnd := end + len(AgentsInventoryEnd)
		next := existing[:start] + block + existing[afterEnd:]
		return next, next != existing, false
	}
	if !createIfNoMarkers {
		return existing, false, true
	}
	if strings.TrimSpace(existing) == "" {
		next := "# Fleet Inventory\n\n" + block + "\n"
		return next, next != existing, false
	}
	next := strings.TrimRight(existing, "\r\n \t") + "\n\n## Auto-Synced Fleet Inventory\n\n" + block + "\n"
	return next, next != existing, false
}

// EstimateTokens estimates token count using ceil(runes / 3.6) to match kb render budgets.
func EstimateTokens(text string) int {
	if text == "" {
		return 0
	}
	return int(math.Ceil(float64(utf8.RuneCountInString(text)) / 3.6))
}

// MarshalJSONIndent serializes v with 2-space indentation, HTML escaping disabled,
// and a trailing newline.
func MarshalJSONIndent(v any) ([]byte, error) {
	return marshalPrettyJSON(v)
}

func marshalPrettyJSON(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}
