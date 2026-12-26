package types

import (
	"fmt"
	"strings"
	"time"

	"gopkg.in/yaml.v3"
)

// Priority represents request QoS priority (v1: 3 levels).
type Priority int

const (
	PriorityUnset       Priority = 0
	PriorityBatch       Priority = 20
	PriorityAgent       Priority = 70
	PriorityInteractive Priority = 100
)

func (p Priority) String() string {
	switch p {
	case PriorityBatch:
		return "batch"
	case PriorityAgent:
		return "agent"
	case PriorityInteractive:
		return "interactive"
	default:
		return "unset"
	}
}

func ParsePriority(s string) (Priority, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", "unset":
		return PriorityUnset, nil
	case "batch":
		return PriorityBatch, nil
	case "agent":
		return PriorityAgent, nil
	case "interactive":
		return PriorityInteractive, nil
	default:
		return PriorityUnset, fmt.Errorf("unknown priority %q (want interactive, agent, or batch)", s)
	}
}

func (p *Priority) UnmarshalYAML(value *yaml.Node) error {
	var s string
	if err := value.Decode(&s); err != nil {
		return err
	}
	parsed, err := ParsePriority(s)
	if err != nil {
		return err
	}
	*p = parsed
	return nil
}

// RoutingMode controls how Decide() balances quant quality against multi-node fleet throughput.
type RoutingMode string

const (
	RoutingModeUnset      RoutingMode = ""
	RoutingModeBalanced   RoutingMode = "balanced"
	RoutingModeThroughput RoutingMode = "throughput"
)

func ParseRoutingMode(s string) (RoutingMode, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "":
		return RoutingModeUnset, nil
	case "balanced", "quality":
		return RoutingModeBalanced, nil
	case "throughput", "max-tps", "max_tps", "spread":
		return RoutingModeThroughput, nil
	default:
		return RoutingModeUnset, fmt.Errorf("unknown routing_mode %q (want balanced or throughput)", s)
	}
}

func (m *RoutingMode) UnmarshalYAML(value *yaml.Node) error {
	var s string
	if err := value.Decode(&s); err != nil {
		return err
	}
	parsed, err := ParseRoutingMode(s)
	if err != nil {
		return err
	}
	*m = parsed
	return nil
}

// ProtocolKind identifies the inbound data-plane API protocol.
type ProtocolKind string

const (
	ProtocolOpenAIChat           ProtocolKind = "openai-chat"
	ProtocolOpenAICompletions    ProtocolKind = "openai-completions"
	ProtocolOpenAIEmbeddings     ProtocolKind = "openai-embeddings"
	ProtocolOpenAIResponses      ProtocolKind = "openai-responses"
	ProtocolAnthropicMessages    ProtocolKind = "anthropic-messages"
	ProtocolAnthropicCountTokens ProtocolKind = "anthropic-count-tokens"
	ProtocolHTTPPassthrough      ProtocolKind = "http-passthrough"
)

// NodeHealth tracks the 2-step heartbeat liveness state.
type NodeHealth string

const (
	NodeHealthy  NodeHealth = "healthy"
	NodeSuspect  NodeHealth = "suspect"
	NodeOffline  NodeHealth = "offline"
	NodeDraining NodeHealth = "draining"
)

// InstanceStatus tracks the lifecycle state of a running recipe on a node.
type InstanceStatus string

const (
	InstanceStarting InstanceStatus = "starting"
	InstanceReady    InstanceStatus = "ready"
	InstanceDraining InstanceStatus = "draining"
	InstanceFailed   InstanceStatus = "failed"
)

// Envelope declares guaranteed or recipe-specific model capabilities.
type Envelope struct {
	Context int  `yaml:"context" json:"context"`
	Vision  bool `yaml:"vision" json:"vision"`
	Tools   bool `yaml:"tools" json:"tools"`
}

// ClientHints carries optional client-surface hints (Pi, Claude Code, T3,
// inventory exports) that cannot be derived purely from guaranteed envelopes.
// Every field is optional; omitted fields fall back to automatic derivation.
type ClientHints struct {
	Reasoning               *bool              `yaml:"reasoning,omitempty" json:"reasoning,omitempty"`
	MaxOutputTokens         int                `yaml:"max_output_tokens,omitempty" json:"max_output_tokens,omitempty"`
	AutoCompactWindow       int                `yaml:"auto_compact_window,omitempty" json:"auto_compact_window,omitempty"`
	ThinkingFormat          string             `yaml:"thinking_format,omitempty" json:"thinking_format,omitempty"`
	ChatTemplateKwargs      map[string]any     `yaml:"chat_template_kwargs,omitempty" json:"chat_template_kwargs,omitempty"`
	ThinkingLevelMap        map[string]*string `yaml:"thinking_level_map,omitempty" json:"thinking_level_map,omitempty"`
	DefaultThinkingLevel    string             `yaml:"default_thinking_level,omitempty" json:"default_thinking_level,omitempty"`
	CompactionReserveTokens int                `yaml:"compaction_reserve_tokens,omitempty" json:"compaction_reserve_tokens,omitempty"`
	HaikuModel              string             `yaml:"haiku_model,omitempty" json:"haiku_model,omitempty"`
	Order                   int                `yaml:"order,omitempty" json:"order,omitempty"`
	Surfaces                []string           `yaml:"surfaces,omitempty" json:"surfaces,omitempty"`
	Note                    string             `yaml:"note,omitempty" json:"note,omitempty"`
}

// PiClientDefaults holds optional fleet-level default preferences for Pi clients.
type PiClientDefaults struct {
	DefaultModel string `yaml:"default_model,omitempty" json:"default_model,omitempty"`
}

// ClientConfig holds optional fleet-level defaults exported to synced clients.
type ClientConfig struct {
	Pi *PiClientDefaults `yaml:"pi,omitempty" json:"pi,omitempty"`
}

// AliasSpec maps a backwards-compatible or specialized model ID onto a logical model.
type AliasSpec struct {
	DisplayName      string       `yaml:"display_name,omitempty" json:"display_name,omitempty"`
	PinRecipe        string       `yaml:"pin_recipe,omitempty" json:"pin_recipe,omitempty"`
	ContextOverride  int          `yaml:"context_override,omitempty" json:"context_override,omitempty"`
	PriorityOverride Priority     `yaml:"priority_override,omitempty" json:"priority_override,omitempty"`
	RoutingMode      RoutingMode  `yaml:"routing_mode,omitempty" json:"routing_mode,omitempty"`
	ExtraRecipes     []string     `yaml:"extra_recipes,omitempty" json:"extra_recipes,omitempty"`
	Client           *ClientHints `yaml:"client,omitempty" json:"client,omitempty"`
}

// ModelSpec defines a logical model in coordinator.yaml.
type ModelSpec struct {
	ID           string               `yaml:"-" json:"id"`
	DisplayName  string               `yaml:"display_name" json:"display_name"`
	Listed       bool                 `yaml:"listed" json:"listed"`
	Guaranteed   Envelope             `yaml:"guaranteed" json:"guaranteed"`
	QualityOrder []string             `yaml:"quality_order" json:"quality_order"`
	RoutingMode  RoutingMode          `yaml:"routing_mode,omitempty" json:"routing_mode,omitempty"`
	Aliases      map[string]AliasSpec `yaml:"aliases,omitempty" json:"aliases,omitempty"`
	// FallbackModels lists other models (primary IDs or aliases), in order, that the
	// proxy may cascade to when this model cannot be scheduled or fails before the
	// first byte reaches the client.
	FallbackModels []string     `yaml:"fallback_models,omitempty" json:"fallback_models,omitempty"`
	Client         *ClientHints `yaml:"client,omitempty" json:"client,omitempty"`
}

// RecipeCapabilities describes what one concrete placement recipe can serve.
type RecipeCapabilities struct {
	Context                  int    `yaml:"context" json:"context"`
	MaxPoolContext           int    `yaml:"max_pool_context,omitempty" json:"max_pool_context,omitempty"`
	Vision                   bool   `yaml:"vision" json:"vision"`
	Tools                    bool   `yaml:"tools" json:"tools"`
	Slots                    int    `yaml:"slots" json:"slots"`
	CacheSessions            int    `yaml:"cache_sessions,omitempty" json:"cache_sessions,omitempty"`
	InteractiveReservedSlots int    `yaml:"interactive_reserved_slots,omitempty" json:"interactive_reserved_slots,omitempty"`
	TemplateFingerprint      string `yaml:"template_fingerprint,omitempty" json:"template_fingerprint,omitempty"`
}

func (c RecipeCapabilities) EffectiveSlots() int {
	if c.Slots <= 0 {
		return 1
	}
	return c.Slots
}

func (c RecipeCapabilities) EffectiveCacheSessions() int {
	if c.CacheSessions > 0 {
		return c.CacheSessions
	}
	return c.EffectiveSlots()
}

func (c RecipeCapabilities) EffectiveMaxPoolContext() int {
	if c.MaxPoolContext > 0 {
		return c.MaxPoolContext
	}
	return c.Context * c.EffectiveSlots()
}

// RecipeRequires declares whole-card GPU + host RAM + local weight requirements.
type RecipeRequires struct {
	Devices       []string `yaml:"devices,omitempty" json:"devices,omitempty"`
	GPUCount      int      `yaml:"gpu_count,omitempty" json:"gpu_count,omitempty"`
	Backend       string   `yaml:"backend,omitempty" json:"backend,omitempty"`
	MinFreeVRAMGB float64  `yaml:"min_free_vram_gb,omitempty" json:"min_free_vram_gb,omitempty"`
	RAMGB         float64  `yaml:"ram_gb,omitempty" json:"ram_gb,omitempty"`
	Files         []string `yaml:"files,omitempty" json:"files,omitempty"`
}

// RecipePriors seeds cold-start ETA estimates before live EWMA telemetry calibrates.
type RecipePriors struct {
	ColdLoadS  float64 `yaml:"cold_load_s" json:"cold_load_s"`
	PrefillTPS float64 `yaml:"prefill_tps" json:"prefill_tps"`
	DecodeTPS  float64 `yaml:"decode_tps" json:"decode_tps"`
}

// LifecycleSpec configures how the node agent starts/stops a recipe.
type LifecycleSpec struct {
	Driver         string            `yaml:"driver" json:"driver"` // systemd-scope | systemd-unit | process | external
	Command        []string          `yaml:"command,omitempty" json:"command,omitempty"`
	WorkingDir     string            `yaml:"working_dir,omitempty" json:"working_dir,omitempty"`
	Unit           string            `yaml:"unit,omitempty" json:"unit,omitempty"`
	Env            map[string]string `yaml:"env,omitempty" json:"env,omitempty"`
	SystemdProps   []string          `yaml:"systemd_props,omitempty" json:"systemd_props,omitempty"`
	StartupRetries int               `yaml:"startup_retries,omitempty" json:"startup_retries,omitempty"`
	HealthURL      string            `yaml:"health_url,omitempty" json:"health_url,omitempty"`
	HealthTimeoutS int               `yaml:"health_timeout_s,omitempty" json:"health_timeout_s,omitempty"`
	StopTimeoutS   int               `yaml:"stop_timeout_s,omitempty" json:"stop_timeout_s,omitempty"`
	TTLS           *int              `yaml:"ttl_s,omitempty" json:"ttl_s,omitempty"`
	KeepWarm       bool              `yaml:"keep_warm,omitempty" json:"keep_warm,omitempty"`
}

// TelemetrySpec configures how the node agent scrapes live engine metrics.
type TelemetrySpec struct {
	Adapter  string `yaml:"adapter" json:"adapter"` // llamacpp | json-metrics | comfyui-queue | proxy-only
	URL      string `yaml:"url,omitempty" json:"url,omitempty"`
	SlotsURL string `yaml:"slots_url,omitempty" json:"slots_url,omitempty"`
}

// ProtocolSpec configures how the coordinator proxies traffic to the recipe.
type ProtocolSpec struct {
	Adapter         string `yaml:"adapter" json:"adapter"` // llm-api | http-passthrough
	Upstream        string `yaml:"upstream,omitempty" json:"upstream,omitempty"`
	UpstreamKeyFile string `yaml:"upstream_key_file,omitempty" json:"upstream_key_file,omitempty"`
}

// RecipeSpec is a node-local recipe advertised by name to the coordinator.
type RecipeSpec struct {
	Name         string             `yaml:"recipe" json:"recipe"`
	Model        string             `yaml:"model,omitempty" json:"model,omitempty"`
	Service      string             `yaml:"service,omitempty" json:"service,omitempty"`
	Capabilities RecipeCapabilities `yaml:"capabilities" json:"capabilities"`
	Requires     RecipeRequires     `yaml:"requires" json:"requires"`
	Priors       RecipePriors       `yaml:"priors" json:"priors"`
	Lifecycle    LifecycleSpec      `yaml:"lifecycle" json:"lifecycle"`
	Telemetry    TelemetrySpec      `yaml:"telemetry" json:"telemetry"`
	Protocol     ProtocolSpec       `yaml:"protocol" json:"protocol"`
}

// GPUState is one physical card keyed by stable PCI bus address / UUID.
type GPUState struct {
	PCIAddr         string  `json:"pci_addr"`
	UUID            string  `json:"uuid,omitempty"`
	BackendIndex    int     `json:"backend_index"`
	Name            string  `json:"name"`
	Backend         string  `json:"backend"` // rocm | cuda | metal | cpu
	VRAMTotalGB     float64 `json:"vram_total_gb"`
	VRAMUsedGB      float64 `json:"vram_used_gb"`
	VRAMUnmanagedGB float64 `json:"vram_unmanaged_gb"`
	ForeignBusy     bool    `json:"foreign_busy"`
	UtilPct         int     `json:"util_pct"`
	TempC           float64 `json:"temp_c"`
	PowerW          float64 `json:"power_w"`
	PCIeGen         int     `json:"pcie_gen"`
	PCIeMaxGen      int     `json:"pcie_max_gen"`
}

func (g GPUState) FreeVRAMGB() float64 {
	free := g.VRAMTotalGB - g.VRAMUsedGB
	if free < 0 {
		return 0
	}
	return free
}

// HostState tracks non-GPU host resources.
type HostState struct {
	RAMTotalGB    float64 `json:"ram_total_gb"`
	RAMAvailGB    float64 `json:"ram_avail_gb"`
	RAMHeadroomGB float64 `json:"ram_headroom_gb"`
	Load1m        float64 `json:"load_1m"`
	CPUCores      int     `json:"cpu_cores"`
}

// ConcurrencyBucket maps active slot concurrency into EWMA rate buckets (1, 2, or 3+).
func ConcurrencyBucket(activeSlots int) int {
	switch {
	case activeSlots <= 1:
		return 1
	case activeSlots == 2:
		return 2
	default:
		return 3
	}
}

// RateEWMA holds concurrency-bucketed prefill/decode rates and observed cold load time.
type RateEWMA struct {
	PrefillTPS map[int]float64 `json:"prefill_tps,omitempty"`
	DecodeTPS  map[int]float64 `json:"decode_tps,omitempty"`
	ColdLoadS  float64         `json:"cold_load_s,omitempty"`
}

// SessionCacheEntry tracks one session's warm KV state inside an instance's LRU.
type SessionCacheEntry struct {
	SessionKey   string    `json:"session_key"`
	PrefixHashes []string  `json:"prefix_hashes,omitempty"`
	CachedTokens int       `json:"cached_tokens"`
	LastUsed     time.Time `json:"last_used"`
}

// InFlightTurn records live timing for one active request on an instance so queue-wait
// estimation accounts for elapsed time and long-running reasoning turns.
type InFlightTurn struct {
	RequestID string    `json:"request_id"`
	StartedAt time.Time `json:"started_at"`
	EstTotalS float64   `json:"est_total_s"`
}

// InstanceState combines agent-reported lifecycle telemetry with coordinator-owned admission counts.
type InstanceState struct {
	ID                       string              `json:"id"`
	NodeID                   string              `json:"node_id"`
	Recipe                   string              `json:"recipe"`
	Model                    string              `json:"model,omitempty"`
	Service                  string              `json:"service,omitempty"`
	Status                   InstanceStatus      `json:"status"`
	Port                     int                 `json:"port,omitempty"`
	UpstreamURL              string              `json:"upstream_url,omitempty"`
	AllocatedGPUs            []string            `json:"allocated_gpus"`
	AllocatedRAMGB           float64             `json:"allocated_ram_gb"`
	Uptime                   time.Duration       `json:"uptime"`
	IdleFor                  time.Duration       `json:"idle_for"`
	LoadedAt                 time.Time           `json:"loaded_at"`
	LastUsed                 time.Time           `json:"last_used"`
	InFlight                 int                 `json:"in_flight"`
	InFlightCtxTokens        int                 `json:"in_flight_ctx_tokens"`
	InFlightEstRemainingS    []float64           `json:"in_flight_est_remaining_s,omitempty"`
	InFlightTurns            []InFlightTurn      `json:"in_flight_turns,omitempty"`
	QueuedWaiting            int                 `json:"queued_waiting,omitempty"`
	SlotsTotal               int                 `json:"slots_total"`
	InteractiveReservedSlots int                 `json:"interactive_reserved_slots"`
	Rates                    RateEWMA            `json:"rates"`
	SessionLRU               []SessionCacheEntry `json:"session_lru,omitempty"`
	SpeculativeUnused        bool                `json:"speculative_unused"`
	ConsecutiveFailures      int                 `json:"consecutive_failures"`
	QuarantinedUntil         time.Time           `json:"quarantined_until,omitempty"`
	LastError                string              `json:"last_error,omitempty"`
}

// StartFailure records a recent recipe startup error so the scheduler can fail fast
// and avoid immediate retry storms while surfacing the root cause to operators.
type StartFailure struct {
	Recipe   string    `json:"recipe"`
	Error    string    `json:"error,omitempty"`
	FailedAt time.Time `json:"failed_at"`
	Until    time.Time `json:"until"`
}

// LeaseState tracks an active, non-preemptible GPU/RAM lease on a node.
type LeaseState struct {
	ID              string        `json:"id"`
	NodeID          string        `json:"node_id"`
	Owner           string        `json:"owner"`
	Purpose         string        `json:"purpose"`
	AllocatedGPUs   []string      `json:"allocated_gpus"`
	AllocatedRAMGB  float64       `json:"allocated_ram_gb"`
	Active          bool          `json:"active"`
	EstRemaining    time.Duration `json:"est_remaining"`
	ExpiresAt       time.Time     `json:"expires_at,omitempty"`
	RestorePrevious bool          `json:"restore_previous"`
}

// Reservation holds coordinator-owned pending GPU/RAM commitments between decision and start.
type Reservation struct {
	ID             string    `json:"id"`
	NodeID         string    `json:"node_id"`
	Recipe         string    `json:"recipe"`
	GPUs           []string  `json:"gpus"`
	RAMGB          float64   `json:"ram_gb"`
	EvictInstances []string  `json:"evict_instances,omitempty"`
	Speculative    bool      `json:"speculative"`
	CreatedAt      time.Time `json:"created_at"`
	QueuedWaiting  int       `json:"queued_waiting,omitempty"`
}

// NodeState is the coordinator's merged view of one machine.
type NodeState struct {
	ID                  string                    `json:"id"`
	Health              NodeHealth                `json:"health"`
	DataAddr            string                    `json:"data_addr"`
	LastHeartbeat       time.Time                 `json:"last_heartbeat"`
	Host                HostState                 `json:"host"`
	GPUs                []GPUState                `json:"gpus"`
	AvailableRecipes    map[string]RecipeSpec     `json:"available_recipes"`
	Instances           map[string]*InstanceState `json:"instances"`
	Leases              map[string]*LeaseState    `json:"leases"`
	PendingReservations map[string]*Reservation   `json:"pending_reservations,omitempty"`
	StartFailures       map[string]StartFailure   `json:"start_failures,omitempty"`
}

// Request is the sanitized metadata envelope extracted from an inbound API request.
type Request struct {
	ID              string        `json:"id"`
	Arrival         time.Time     `json:"arrival"`
	Protocol        ProtocolKind  `json:"protocol"`
	RequestedModel  string        `json:"requested_model"`
	APIKeyName      string        `json:"api_key_name"`
	Priority        Priority      `json:"priority"`
	SessionKey      string        `json:"session_key"`
	PrefixHashes    []string      `json:"prefix_hashes,omitempty"`
	EstPromptTokens int           `json:"est_prompt_tokens"`
	EstOutputTokens int           `json:"est_output_tokens,omitempty"`
	MaxTokens       int           `json:"max_tokens,omitempty"`
	HasImage        bool          `json:"has_image"`
	HasTools        bool          `json:"has_tools"`
	PinNode         string        `json:"pin_node,omitempty"`
	PinRecipe       string        `json:"pin_recipe,omitempty"`
	RoutingMode     RoutingMode   `json:"routing_mode,omitempty"`
	MaxWait         time.Duration `json:"max_wait,omitempty"`
}

// DecisionAction is the top-level scheduling outcome.
type DecisionAction string

const (
	ActionRoute         DecisionAction = "route"
	ActionStartAndRoute DecisionAction = "start_and_route"
	ActionQueue         DecisionAction = "queue"
	ActionReject        DecisionAction = "reject"
)

// CandidateExplain records the exact filter & scoring math for `tarmac explain`.
type CandidateExplain struct {
	NodeID         string   `json:"node_id"`
	Recipe         string   `json:"recipe"`
	InstanceID     string   `json:"instance_id,omitempty"`
	Eligible       bool     `json:"eligible"`
	RejectReason   string   `json:"reject_reason,omitempty"`
	Warm           bool     `json:"warm"`
	Busy           bool     `json:"busy"`
	StickyHit      bool     `json:"sticky_hit"`
	CachedTokens   int      `json:"cached_tokens"`
	UncachedTokens int      `json:"uncached_tokens"`
	QueueWaitS     float64  `json:"queue_wait_s"`
	LoadS          float64  `json:"load_s"`
	PrefillS       float64  `json:"prefill_s"`
	DecodeS        float64  `json:"decode_s"`
	ContentionS    float64  `json:"contention_s,omitempty"`
	EvictCostS     float64  `json:"evict_cost_s"`
	QualityBonusS  float64  `json:"quality_bonus_s"`
	TotalScoreS    float64  `json:"total_score_s"`
	EvictVictims   []string `json:"evict_victims,omitempty"`
	AssignedGPUs   []string `json:"assigned_gpus,omitempty"`
}

// ExplainRecord captures the full decision trace for a request.
type ExplainRecord struct {
	RequestID     string             `json:"request_id"`
	ResolvedModel string             `json:"resolved_model"`
	Priority      Priority           `json:"priority"`
	RoutingMode   RoutingMode        `json:"routing_mode,omitempty"`
	Action        DecisionAction     `json:"action"`
	ChosenNode    string             `json:"chosen_node,omitempty"`
	ChosenRecipe  string             `json:"chosen_recipe,omitempty"`
	StickyKept    bool               `json:"sticky_kept"`
	Reason        string             `json:"reason"`
	Candidates    []CandidateExplain `json:"candidates"`
}

// WarmupPlan describes a safe, free-capacity-only background start.
type WarmupPlan struct {
	NodeID       string   `json:"node_id"`
	Recipe       string   `json:"recipe"`
	AssignedGPUs []string `json:"assigned_gpus"`
	RAMGB        float64  `json:"ram_gb"`
}

// Plan is the pure-function output of Decide(FleetState, Request).
type Plan struct {
	RequestID         string         `json:"request_id"`
	Action            DecisionAction `json:"action"`
	TargetNodeID      string         `json:"target_node_id,omitempty"`
	TargetRecipe      string         `json:"target_recipe,omitempty"`
	TargetInstanceID  string         `json:"target_instance_id,omitempty"`
	AssignedGPUs      []string       `json:"assigned_gpus,omitempty"`
	AssignedRAMGB     float64        `json:"assigned_ram_gb,omitempty"`
	EvictInstances    []string       `json:"evict_instances,omitempty"`
	SpeculativeWarmup *WarmupPlan    `json:"speculative_warmup,omitempty"`
	RejectCode        int            `json:"reject_code,omitempty"`
	RejectReason      string         `json:"reject_reason,omitempty"`
	Explain           ExplainRecord  `json:"explain"`
}
