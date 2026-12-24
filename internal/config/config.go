// Package config loads, validates and hot-reloads coordinator.yaml and the
// node-local recipe files described in docs/DESIGN.md §4.2 and §4.3.
//
// A parsed *CoordinatorConfig is treated as immutable: hot reload builds a new
// value and swaps it into a Store atomically, so readers never need locks.
package config

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"gopkg.in/yaml.v3"

	"github.com/danexpo/tarmac/internal/types"
)

// Key scopes.
const (
	ScopeData  = "data"
	ScopeAdmin = "admin"
)

// Wildcard grants every model or service in an allow-list.
const Wildcard = "*"

// CoordinatorConfig mirrors coordinator.yaml (DESIGN.md §4.2).
type CoordinatorConfig struct {
	Listen            string          `yaml:"listen"`
	StatsListen       string          `yaml:"stats_listen,omitempty"`
	ClusterSecretFile string          `yaml:"cluster_secret_file"`
	StateDir          string          `yaml:"state_dir,omitempty"`
	APIKeys           []APIKeySpec        `yaml:"api_keys"`
	Scheduler         SchedulerConfig     `yaml:"scheduler"`
	Client            *types.ClientConfig `yaml:"client,omitempty"`
	// Models is keyed by primary model ID; each ModelSpec.ID is filled in from its key.
	Models map[string]types.ModelSpec `yaml:"models"`

	// ClusterSecret holds the trimmed contents of ClusterSecretFile (never serialized).
	ClusterSecret []byte `yaml:"-"`
}

// APIKeySpec is one entry of api_keys. Key holds the resolved secret from KeyFile.
type APIKeySpec struct {
	Name            string         `yaml:"name"`
	KeyFile         string         `yaml:"key_file"`
	Scope           string         `yaml:"scope"`
	DefaultPriority types.Priority `yaml:"default_priority"`
	MaxPriority     types.Priority `yaml:"max_priority"`
	AllowPin        bool           `yaml:"allow_pin,omitempty"`
	AllowedModels   []string       `yaml:"allowed_models,omitempty"`
	AllowedServices []string       `yaml:"allowed_services,omitempty"`
	// RateLimit optionally caps this key's request rate and token usage (nil = unlimited).
	RateLimit *RateLimitSpec `yaml:"rate_limit,omitempty" json:"rate_limit,omitempty"`

	// Key is the resolved secret value (never serialized).
	Key string `yaml:"-"`
}

// RateLimitSpec is a per-key rate_limit block. Zero (or omitted) means unlimited.
type RateLimitSpec struct {
	// RequestsPerMinute caps admitted requests over a sliding 60-second window.
	RequestsPerMinute int `yaml:"requests_per_minute,omitempty" json:"requests_per_minute,omitempty"`
	// TokensPerMinute caps measured prompt+completion tokens over a sliding 60-second window.
	TokensPerMinute int `yaml:"tokens_per_minute,omitempty" json:"tokens_per_minute,omitempty"`
	// DailyTokens caps measured prompt+completion tokens per UTC calendar day.
	DailyTokens int `yaml:"daily_tokens,omitempty" json:"daily_tokens,omitempty"`
}

// Enabled reports whether any limit is set.
func (r *RateLimitSpec) Enabled() bool {
	return r != nil && (r.RequestsPerMinute > 0 || r.TokensPerMinute > 0 || r.DailyTokens > 0)
}

// Validate rejects negative limits.
func (r *RateLimitSpec) Validate() error {
	if r == nil {
		return nil
	}
	switch {
	case r.RequestsPerMinute < 0:
		return errors.New("rate_limit.requests_per_minute must be >= 0")
	case r.TokensPerMinute < 0:
		return errors.New("rate_limit.tokens_per_minute must be >= 0")
	case r.DailyTokens < 0:
		return errors.New("rate_limit.daily_tokens must be >= 0")
	}
	return nil
}

// SchedulerConfig mirrors the scheduler: block. Unset fields keep DefaultSchedulerConfig values.
type SchedulerConfig struct {
	GlobalIdleTTLS      int               `yaml:"global_idle_ttl_s"`
	SpeculativeWarmup   bool              `yaml:"speculative_warmup"`
	WarmupCooldownS     int               `yaml:"warmup_cooldown_s"`
	WarmupUnusedTTLS    int               `yaml:"warmup_unused_ttl_s"`
	StickyHysteresisPct float64           `yaml:"sticky_hysteresis_pct"`
	StickyHysteresisS   float64           `yaml:"sticky_hysteresis_s"`
	SendLoadingState    bool              `yaml:"send_loading_state"`
	RoutingMode         types.RoutingMode `yaml:"routing_mode,omitempty"`
}

// DefaultSchedulerConfig returns the documented defaults from DESIGN.md §4.2.
func DefaultSchedulerConfig() SchedulerConfig {
	return SchedulerConfig{
		GlobalIdleTTLS:      1800,
		SpeculativeWarmup:   true,
		WarmupCooldownS:     180,
		WarmupUnusedTTLS:    300,
		StickyHysteresisPct: 20,
		StickyHysteresisS:   5.0,
		SendLoadingState:    true,
		RoutingMode:         types.RoutingModeBalanced,
	}
}

// LoadOptions controls optional behavior when loading coordinator.yaml.
type LoadOptions struct {
	// AllowMissingSecrets skips reading cluster_secret_file and api_keys[*].key_file
	// from disk while still validating all other fields (useful for offline
	// validation, CI checks, and client config exports on workstations without
	// production secrets).
	AllowMissingSecrets bool
}

// LoadCoordinatorConfig reads and validates coordinator.yaml. Relative secret
// and state paths resolve against the config file's directory.
func LoadCoordinatorConfig(path string) (*CoordinatorConfig, error) {
	return LoadCoordinatorConfigWithOptions(path, LoadOptions{})
}

// LoadCoordinatorConfigWithOptions reads and validates coordinator.yaml using opts.
func LoadCoordinatorConfigWithOptions(path string, opts LoadOptions) (*CoordinatorConfig, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read coordinator config: %w", err)
	}
	cfg, err := ParseCoordinatorConfigWithOptions(data, filepath.Dir(path), opts)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return cfg, nil
}

// ParseCoordinatorConfig decodes and validates coordinator.yaml content.
// Unknown keys are rejected so typos fail loudly. Relative key_file,
// cluster_secret_file and state_dir paths resolve against baseDir.
func ParseCoordinatorConfig(data []byte, baseDir string) (*CoordinatorConfig, error) {
	return ParseCoordinatorConfigWithOptions(data, baseDir, LoadOptions{})
}

// ParseCoordinatorConfigWithOptions decodes and validates coordinator.yaml content using opts.
func ParseCoordinatorConfigWithOptions(data []byte, baseDir string, opts LoadOptions) (*CoordinatorConfig, error) {
	cfg := &CoordinatorConfig{Scheduler: DefaultSchedulerConfig()}
	if err := decodeStrict(data, cfg); err != nil {
		return nil, fmt.Errorf("parse coordinator config: %w", err)
	}

	if strings.TrimSpace(cfg.Listen) == "" {
		return nil, errors.New("listen is required")
	}
	if strings.TrimSpace(cfg.ClusterSecretFile) == "" {
		return nil, errors.New("cluster_secret_file is required (session/prefix hashes are keyed by it)")
	}
	if !opts.AllowMissingSecrets {
		secret, err := readSecretFile(baseDir, cfg.ClusterSecretFile)
		if err != nil {
			return nil, fmt.Errorf("cluster_secret_file: %w", err)
		}
		cfg.ClusterSecret = []byte(secret)
	}
	if cfg.StateDir != "" {
		cfg.StateDir = resolvePath(baseDir, cfg.StateDir)
	}

	if err := cfg.resolveAndValidateKeys(baseDir, opts.AllowMissingSecrets); err != nil {
		return nil, err
	}
	if err := cfg.Scheduler.validate(); err != nil {
		return nil, fmt.Errorf("scheduler: %w", err)
	}
	if err := cfg.validateModels(); err != nil {
		return nil, err
	}
	return cfg, nil
}

func decodeStrict(data []byte, out any) error {
	dec := yaml.NewDecoder(bytes.NewReader(data))
	dec.KnownFields(true)
	if err := dec.Decode(out); err != nil {
		return err
	}
	// Reject multi-document files: a second document would be silently ignored.
	var extra any
	if err := dec.Decode(&extra); err == nil {
		return errors.New("multiple YAML documents are not supported")
	}
	return nil
}

func resolvePath(baseDir, p string) string {
	if filepath.IsAbs(p) || baseDir == "" {
		return p
	}
	return filepath.Join(baseDir, p)
}

func readSecretFile(baseDir, p string) (string, error) {
	full := resolvePath(baseDir, p)
	raw, err := os.ReadFile(full)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return "", fmt.Errorf("secret file %q does not exist", full)
		}
		return "", fmt.Errorf("read secret file %q: %w", full, err)
	}
	s := strings.TrimSpace(string(raw))
	if s == "" {
		return "", fmt.Errorf("secret file %q is empty", full)
	}
	return s, nil
}

func validPriority(p types.Priority) bool {
	switch p {
	case types.PriorityBatch, types.PriorityAgent, types.PriorityInteractive:
		return true
	}
	return false
}

func (cfg *CoordinatorConfig) resolveAndValidateKeys(baseDir string, allowMissingSecrets bool) error {
	if len(cfg.APIKeys) == 0 {
		return errors.New("api_keys: at least one key is required")
	}
	names := make(map[string]bool, len(cfg.APIKeys))
	values := make(map[string]string, len(cfg.APIKeys))
	for i := range cfg.APIKeys {
		k := &cfg.APIKeys[i]
		k.Name = strings.TrimSpace(k.Name)
		if k.Name == "" {
			return fmt.Errorf("api_keys[%d]: name is required", i)
		}
		if names[k.Name] {
			return fmt.Errorf("api_keys: duplicate key name %q", k.Name)
		}
		names[k.Name] = true

		if strings.TrimSpace(k.KeyFile) == "" {
			return fmt.Errorf("api_keys[%s]: key_file is required", k.Name)
		}
		if !allowMissingSecrets {
			secret, err := readSecretFile(baseDir, k.KeyFile)
			if err != nil {
				return fmt.Errorf("api_keys[%s]: %w", k.Name, err)
			}
			k.Key = secret
			if other, dup := values[secret]; dup {
				return fmt.Errorf("api_keys[%s]: key value is identical to key %q", k.Name, other)
			}
			values[secret] = k.Name
		}

		if k.Scope != ScopeData && k.Scope != ScopeAdmin {
			return fmt.Errorf("api_keys[%s]: scope %q is invalid (want %q or %q)", k.Name, k.Scope, ScopeData, ScopeAdmin)
		}
		if !validPriority(k.DefaultPriority) {
			return fmt.Errorf("api_keys[%s]: default_priority is required (interactive, agent, or batch)", k.Name)
		}
		if !validPriority(k.MaxPriority) {
			return fmt.Errorf("api_keys[%s]: max_priority is required (interactive, agent, or batch)", k.Name)
		}
		if k.DefaultPriority > k.MaxPriority {
			return fmt.Errorf("api_keys[%s]: default_priority %s exceeds max_priority %s", k.Name, k.DefaultPriority, k.MaxPriority)
		}
		for _, m := range k.AllowedModels {
			if strings.TrimSpace(m) == "" {
				return fmt.Errorf("api_keys[%s]: allowed_models contains an empty entry", k.Name)
			}
		}
		for _, s := range k.AllowedServices {
			if strings.TrimSpace(s) == "" {
				return fmt.Errorf("api_keys[%s]: allowed_services contains an empty entry", k.Name)
			}
		}
		if err := k.RateLimit.Validate(); err != nil {
			return fmt.Errorf("api_keys[%s]: %w", k.Name, err)
		}
	}
	return nil
}

func (s SchedulerConfig) validate() error {
	switch {
	case s.GlobalIdleTTLS < 0:
		return errors.New("global_idle_ttl_s must be >= 0")
	case s.WarmupCooldownS < 0:
		return errors.New("warmup_cooldown_s must be >= 0")
	case s.WarmupUnusedTTLS < 0:
		return errors.New("warmup_unused_ttl_s must be >= 0")
	case s.StickyHysteresisPct < 0 || s.StickyHysteresisPct > 100:
		return errors.New("sticky_hysteresis_pct must be within [0, 100]")
	case s.StickyHysteresisS < 0:
		return errors.New("sticky_hysteresis_s must be >= 0")
	case s.RoutingMode != types.RoutingModeUnset && s.RoutingMode != types.RoutingModeBalanced && s.RoutingMode != types.RoutingModeThroughput:
		return fmt.Errorf("routing_mode %q is invalid (want balanced or throughput)", s.RoutingMode)
	}
	return nil
}

func (cfg *CoordinatorConfig) validateModels() error {
	if len(cfg.Models) == 0 {
		return errors.New("models: at least one model is required")
	}
	// Deterministic error messages: walk model IDs in sorted order.
	ids := make([]string, 0, len(cfg.Models))
	for id := range cfg.Models {
		ids = append(ids, id)
	}
	sort.Strings(ids)

	// owner maps every primary ID and alias to the model that claims it.
	owner := make(map[string]string, len(ids)*2)
	for _, id := range ids {
		if strings.TrimSpace(id) == "" || id != strings.TrimSpace(id) {
			return fmt.Errorf("models: invalid model ID %q", id)
		}
		owner[id] = id
	}
	for _, id := range ids {
		m := cfg.Models[id]
		m.ID = id
		if m.Guaranteed.Context <= 0 {
			return fmt.Errorf("models[%s]: guaranteed.context must be > 0", id)
		}
		if len(m.QualityOrder) == 0 {
			return fmt.Errorf("models[%s]: quality_order must list at least one recipe", id)
		}
		seen := make(map[string]bool, len(m.QualityOrder))
		for _, r := range m.QualityOrder {
			if strings.TrimSpace(r) == "" {
				return fmt.Errorf("models[%s]: quality_order contains an empty recipe name", id)
			}
			if seen[r] {
				return fmt.Errorf("models[%s]: quality_order lists recipe %q twice", id, r)
			}
			seen[r] = true
		}

		aliases := make([]string, 0, len(m.Aliases))
		for a := range m.Aliases {
			aliases = append(aliases, a)
		}
		sort.Strings(aliases)
		for _, a := range aliases {
			if strings.TrimSpace(a) == "" || a != strings.TrimSpace(a) {
				return fmt.Errorf("models[%s]: invalid alias name %q", id, a)
			}
			if prev, taken := owner[a]; taken {
				if prev == a {
					return fmt.Errorf("models[%s]: alias %q collides with model ID %q", id, a, a)
				}
				return fmt.Errorf("models[%s]: alias %q is already an alias of model %q", id, a, prev)
			}
			owner[a] = id
			al := m.Aliases[a]
			if al.ContextOverride < 0 {
				return fmt.Errorf("models[%s].aliases[%s]: context_override must be >= 0", id, a)
			}
			for _, r := range al.ExtraRecipes {
				if strings.TrimSpace(r) == "" {
					return fmt.Errorf("models[%s].aliases[%s]: extra_recipes contains an empty name", id, a)
				}
			}
		}
		cfg.Models[id] = m
	}
	if err := cfg.validateClientHints(ids, owner); err != nil {
		return err
	}
	if err := cfg.validateClientConfig(owner); err != nil {
		return err
	}
	return cfg.validateFallbacks(ids, owner)
}

func (cfg *CoordinatorConfig) validateClientHints(ids []string, owner map[string]string) error {
	for _, id := range ids {
		m := cfg.Models[id]
		if err := validateOneClientHints(fmt.Sprintf("models[%s].client", id), m.Client, owner); err != nil {
			return err
		}
		aliases := make([]string, 0, len(m.Aliases))
		for a := range m.Aliases {
			aliases = append(aliases, a)
		}
		sort.Strings(aliases)
		for _, a := range aliases {
			al := m.Aliases[a]
			if err := validateOneClientHints(fmt.Sprintf("models[%s].aliases[%s].client", id, a), al.Client, owner); err != nil {
				return err
			}
		}
	}
	return nil
}

func validateOneClientHints(where string, h *types.ClientHints, owner map[string]string) error {
	if h == nil {
		return nil
	}
	if h.MaxOutputTokens < 0 {
		return fmt.Errorf("%s: max_output_tokens must be >= 0", where)
	}
	if h.AutoCompactWindow < 0 {
		return fmt.Errorf("%s: auto_compact_window must be >= 0", where)
	}
	if h.CompactionReserveTokens < 0 {
		return fmt.Errorf("%s: compaction_reserve_tokens must be >= 0", where)
	}
	switch h.DefaultThinkingLevel {
	case "", "off", "minimal", "low", "medium", "high", "xhigh":
	default:
		return fmt.Errorf("%s: default_thinking_level %q is invalid (want off, minimal, low, medium, high, or xhigh)", where, h.DefaultThinkingLevel)
	}
	switch h.ThinkingFormat {
	case "", "openai", "chat-template":
	default:
		return fmt.Errorf("%s: thinking_format %q is invalid (want \"openai\" or \"chat-template\")", where, h.ThinkingFormat)
	}
	if h.HaikuModel != "" {
		if _, ok := owner[h.HaikuModel]; !ok {
			return fmt.Errorf("%s: haiku_model %q is not a defined model or alias", where, h.HaikuModel)
		}
	}
	seen := make(map[string]bool, len(h.Surfaces))
	for _, s := range h.Surfaces {
		switch s {
		case "pi", "t3", "claude":
		default:
			return fmt.Errorf("%s: unknown surface %q (want pi, t3, or claude)", where, s)
		}
		if seen[s] {
			return fmt.Errorf("%s: duplicate surface %q", where, s)
		}
		seen[s] = true
	}
	return nil
}

func (cfg *CoordinatorConfig) validateClientConfig(owner map[string]string) error {
	if cfg.Client == nil || cfg.Client.Pi == nil {
		return nil
	}
	dm := strings.TrimSpace(cfg.Client.Pi.DefaultModel)
	cfg.Client.Pi.DefaultModel = dm
	if dm != "" {
		if _, ok := owner[dm]; !ok {
			return fmt.Errorf("client.pi.default_model %q is not a defined model or alias", dm)
		}
	}
	return nil
}

// validateFallbacks checks fallback_models once every model ID and alias is known:
// each entry must name another model (ID or alias), appear once, and the
// fallback graph over primary model IDs must be acyclic.
func (cfg *CoordinatorConfig) validateFallbacks(ids []string, owner map[string]string) error {
	edges := make(map[string][]string, len(ids))
	for _, id := range ids {
		seen := make(map[string]bool)
		for _, fb := range cfg.Models[id].FallbackModels {
			if strings.TrimSpace(fb) == "" || fb != strings.TrimSpace(fb) {
				return fmt.Errorf("models[%s]: fallback_models contains an invalid entry %q", id, fb)
			}
			target, ok := owner[fb]
			if !ok {
				return fmt.Errorf("models[%s]: fallback_models entry %q is not a defined model or alias", id, fb)
			}
			if target == id {
				return fmt.Errorf("models[%s]: fallback_models entry %q refers to the model itself", id, fb)
			}
			if seen[fb] {
				return fmt.Errorf("models[%s]: fallback_models lists %q twice", id, fb)
			}
			seen[fb] = true
			edges[id] = append(edges[id], target)
		}
	}

	const (
		unvisited = iota
		visiting
		done
	)
	state := make(map[string]int, len(ids))
	var stack []string
	var visit func(id string) error
	visit = func(id string) error {
		state[id] = visiting
		stack = append(stack, id)
		for _, next := range edges[id] {
			switch state[next] {
			case visiting:
				start := 0
				for i, s := range stack {
					if s == next {
						start = i
						break
					}
				}
				cycle := append(append([]string{}, stack[start:]...), next)
				return fmt.Errorf("models: fallback_models cycle detected: %s", strings.Join(cycle, " -> "))
			case unvisited:
				if err := visit(next); err != nil {
					return err
				}
			}
		}
		stack = stack[:len(stack)-1]
		state[id] = done
		return nil
	}
	for _, id := range ids {
		if state[id] == unvisited {
			if err := visit(id); err != nil {
				return err
			}
		}
	}
	return nil
}
