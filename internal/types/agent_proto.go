package types

// DesiredInstance is one engine instance the coordinator wants a node agent to run.
type DesiredInstance struct {
	InstanceID  string   `json:"instance_id"`
	Recipe      string   `json:"recipe"`
	Port        int      `json:"port"`
	GPUs        []string `json:"gpus,omitempty"`
	RAMGB       float64  `json:"ram_gb,omitempty"`
	Speculative bool     `json:"speculative,omitempty"`
}

// DesiredLease is one GPU/RAM lease granted by the coordinator for a node agent to enforce.
type DesiredLease struct {
	LeaseID         string   `json:"lease_id"`
	Owner           string   `json:"owner"`
	Purpose         string   `json:"purpose"`
	GPUs            []string `json:"gpus,omitempty"`
	RAMGB           float64  `json:"ram_gb,omitempty"`
	TTLSeconds      int      `json:"ttl_seconds,omitempty"`
	RestorePrevious bool     `json:"restore_previous,omitempty"`
}

// DesiredState is the revisioned, idempotent target state for one node.
// Epoch fences stale coordinators; Revision increases monotonically per mutation.
type DesiredState struct {
	NodeID    string            `json:"node_id"`
	Epoch     int64             `json:"epoch"`
	Revision  int64             `json:"revision"`
	Instances []DesiredInstance `json:"instances"`
	Leases    []DesiredLease    `json:"leases"`
}

// ObservedInstance is the agent's live observation of a running/starting/failed recipe.
type ObservedInstance struct {
	InstanceID  string         `json:"instance_id"`
	Recipe      string         `json:"recipe"`
	Model       string         `json:"model,omitempty"`
	Service     string         `json:"service,omitempty"`
	Status      InstanceStatus `json:"status"`
	Port        int            `json:"port,omitempty"`
	UpstreamURL string         `json:"upstream_url,omitempty"`
	GPUs        []string       `json:"gpus,omitempty"`
	RAMGB       float64        `json:"ram_gb,omitempty"`
	UptimeMS    int64          `json:"uptime_ms,omitempty"`
	IdleMS      int64          `json:"idle_ms,omitempty"`
	SlotsTotal  int            `json:"slots_total,omitempty"`
	SlotsBusy   int            `json:"slots_busy,omitempty"`
	DecodeTPS   float64        `json:"decode_tps,omitempty"`
	PrefillTPS  float64        `json:"prefill_tps,omitempty"`
	LastError   string         `json:"last_error,omitempty"`
}

// ObservedLease is the agent's live local observation of an enforced hardware lease.
type ObservedLease struct {
	LeaseID        string   `json:"lease_id"`
	Owner          string   `json:"owner"`
	Purpose        string   `json:"purpose"`
	GPUs           []string `json:"gpus,omitempty"`
	RAMGB          float64  `json:"ram_gb,omitempty"`
	Active         bool     `json:"active"`
	UnitName       string   `json:"unit_name,omitempty"`
	EstRemainingMS int64    `json:"est_remaining_ms,omitempty"`
}

// AgentHeartbeat is pushed by a node agent every ~1s (using durations, never wall clocks).
type AgentHeartbeat struct {
	NodeID            string                `json:"node_id"`
	DataAddr          string                `json:"data_addr,omitempty"`
	LastRevision      int64                 `json:"last_revision"`
	Host              HostState             `json:"host"`
	GPUs              []GPUState            `json:"gpus,omitempty"`
	AvailableRecipes  map[string]RecipeSpec `json:"available_recipes,omitempty"`
	ObservedInstances []ObservedInstance    `json:"observed_instances,omitempty"`
	ObservedLeases    []ObservedLease       `json:"observed_leases,omitempty"`
}
