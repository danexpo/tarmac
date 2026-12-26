package agent

import (
	"bytes"
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/danexpo/tarmac/internal/config"
	"github.com/danexpo/tarmac/internal/hwprobe"
	"github.com/danexpo/tarmac/internal/lifecycle"
	"github.com/danexpo/tarmac/internal/telemetry"
	"github.com/danexpo/tarmac/internal/types"
)

const HeaderClusterSecret = "X-Tarmac-Cluster-Secret"

// Config configures one Tarmac node agent.
type Config struct {
	NodeID            string
	CoordinatorURL    string
	ClusterSecret     []byte
	DataAddr          string // URL coordinator dials to reach this agent's /proxy/<inst> endpoint
	ListenAddr        string
	RecipesDir        string
	StatePath         string
	HeartbeatInterval time.Duration
	ProbeConfig       hwprobe.ProbeConfig
	Manager           *lifecycle.Manager
	HTTPClient        *http.Client
	Logger            *log.Logger
}

type managedInstance struct {
	handle      lifecycle.Handle
	recipe      types.RecipeSpec
	status      types.InstanceStatus
	lastErr     string
	cancelStart context.CancelFunc
	jsonPrev    telemetry.JSONDelta
	llamaPrev   telemetry.LlamaCppDelta
}

// Agent runs on each GPU host: probes local hardware, reconciles coordinator DesiredState
// via lifecycle drivers, serves an authenticated local data-plane reverse proxy, and
// pushes 1 Hz heartbeats with live telemetry.
type Agent struct {
	cfg        Config
	mgr        *lifecycle.Manager
	stateStore *lifecycle.StateStore
	httpClient *http.Client
	proxyTrans *http.Transport
	logger     *log.Logger

	mu           sync.Mutex
	recipes      map[string]types.RecipeSpec
	instances    map[string]*managedInstance
	leases       map[string]types.ObservedLease
	stoppingGPUs map[string]stoppingGPUState // PCI -> active stop count + post-stop VRAM-drain grace deadline
	lastGPUs     []types.GPUState
	lastHost     types.HostState
	lastEpoch    int64
	lastRevision int64

	hbTrigger chan struct{}
}

type stoppingGPUState struct {
	active int
	until  time.Time
}

const stopVRAMGraceWindow = 5 * time.Second

// New constructs an Agent (call Start/Run to begin heartbeat, watch, and proxy loops).
func New(cfg Config) (*Agent, error) {
	if strings.TrimSpace(cfg.NodeID) == "" {
		host, _ := os.Hostname()
		cfg.NodeID = strings.ToLower(strings.TrimSpace(host))
	}
	if cfg.NodeID == "" {
		return nil, fmt.Errorf("agent: node_id is required")
	}
	if cfg.HeartbeatInterval <= 0 {
		cfg.HeartbeatInterval = time.Second
	}
	if cfg.Logger == nil {
		cfg.Logger = log.New(os.Stderr, "[tarmac-agent] ", log.LstdFlags)
	}
	mgr := cfg.Manager
	if mgr == nil {
		logDir := ""
		if cfg.StatePath != "" {
			logDir = filepath.Join(filepath.Dir(cfg.StatePath), "logs")
		}
		mgr = lifecycle.NewManager(&lifecycle.ExecRunner{LogDir: logDir})
	}
	var ss *lifecycle.StateStore
	if cfg.StatePath != "" {
		ss = lifecycle.NewStateStore(cfg.StatePath)
	}
	client := cfg.HTTPClient
	if client == nil {
		client = &http.Client{Timeout: 35 * time.Second}
	}
	proxyTrans := &http.Transport{
		DialContext: (&net.Dialer{
			Timeout:   5 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		MaxIdleConns:          64,
		MaxIdleConnsPerHost:   16,
		IdleConnTimeout:       90 * time.Second,
		ResponseHeaderTimeout: 0, // support long prefills without timeout
	}

	a := &Agent{
		cfg:        cfg,
		mgr:        mgr,
		stateStore: ss,
		httpClient: client,
		proxyTrans: proxyTrans,
		logger:     cfg.Logger,
		recipes:      make(map[string]types.RecipeSpec),
		instances:    make(map[string]*managedInstance),
		leases:       make(map[string]types.ObservedLease),
		stoppingGPUs: make(map[string]stoppingGPUState),
		hbTrigger:    make(chan struct{}, 1),
	}
	if err := a.loadRecipes(); err != nil {
		return nil, err
	}
	return a, nil
}

func (a *Agent) loadRecipes() error {
	if a.cfg.RecipesDir == "" {
		return nil
	}
	raw, err := config.LoadRecipesDir(a.cfg.RecipesDir)
	if err != nil {
		return err
	}
	avail := hwprobe.FilterAvailableRecipes(raw)
	a.mu.Lock()
	a.recipes = avail
	a.mu.Unlock()
	return nil
}

// reconcileHandleFromRecipe refreshes URL/GPU metadata on a persisted handle
// against the current recipe so legacy state files (missing upstream_url,
// health_url, or telemetry_url) and updated external recipes heal on startup.
func reconcileHandleFromRecipe(h lifecycle.Handle, rec types.RecipeSpec) (lifecycle.Handle, bool) {
	changed := false
	if h.Driver == lifecycle.DriverExternal {
		if h.Port != 0 {
			h.Port = 0
			changed = true
		}
		if h.UpstreamURL != rec.Protocol.Upstream {
			h.UpstreamURL = rec.Protocol.Upstream
			changed = true
		}
		if h.HealthURL != rec.Lifecycle.HealthURL {
			h.HealthURL = rec.Lifecycle.HealthURL
			changed = true
		}
		if h.TelemetryURL != rec.Telemetry.URL {
			h.TelemetryURL = rec.Telemetry.URL
			changed = true
		}
		if !stringSliceEqual(h.GPUs, rec.Requires.Devices) {
			h.GPUs = append([]string(nil), rec.Requires.Devices...)
			changed = true
		}
		return h, changed
	}
	if h.Port > 0 && (h.UpstreamURL == "" || h.HealthURL == "" || h.TelemetryURL == "") {
		expanded := lifecycle.ExpandRecipe(rec, h.Port, nil)
		if h.UpstreamURL == "" && expanded.Protocol.Upstream != "" {
			h.UpstreamURL = expanded.Protocol.Upstream
			changed = true
		}
		if h.HealthURL == "" && expanded.Lifecycle.HealthURL != "" {
			h.HealthURL = expanded.Lifecycle.HealthURL
			changed = true
		}
		if h.TelemetryURL == "" && expanded.Telemetry.URL != "" {
			h.TelemetryURL = expanded.Telemetry.URL
			changed = true
		}
	}
	return h, changed
}

func stringSliceEqual(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// ReAdopt recovers any running engine scopes and local leases persisted before an agent restart.
func (a *Agent) ReAdopt(ctx context.Context) error {
	if a.stateStore == nil {
		return nil
	}
	st, err := a.stateStore.ReAdopt(ctx, a.mgr)
	if err != nil {
		return err
	}
	a.mu.Lock()
	stateDirty := false
	healed := make(map[string]lifecycle.Handle, len(st.Instances))
	for id, h := range st.Instances {
		rec, exists := a.recipes[h.Recipe]
		if !exists || rec.Lifecycle.Driver != h.Driver {
			stateDirty = true
			continue // drop stale handles when a recipe is removed or migrated (e.g. external -> systemd-scope)
		}
		if (h.Driver == lifecycle.DriverSystemdScope || h.Driver == lifecycle.DriverSystemdUnit) && h.UnitName == "" {
			stateDirty = true
			continue // never re-adopt an unbound starting handle as ready
		}
		if h.Driver == lifecycle.DriverProcess && h.PID <= 0 {
			stateDirty = true
			continue
		}
		reconciled, changed := reconcileHandleFromRecipe(h, rec)
		if changed {
			stateDirty = true
		}
		healed[id] = reconciled
		a.instances[id] = &managedInstance{
			handle: reconciled,
			recipe: rec,
			status: types.InstanceReady,
		}
	}
	for id, l := range st.Leases {
		a.leases[id] = types.ObservedLease{
			LeaseID:  id,
			Owner:    l.Owner,
			Purpose:  l.Purpose,
			GPUs:     append([]string(nil), l.GPUs...),
			RAMGB:    l.RAMGB,
			Active:   true,
			UnitName: l.UnitName,
		}
	}
	adoptedCount := len(healed)
	leaseCount := len(st.Leases)
	a.mu.Unlock()

	if stateDirty {
		if err := a.stateStore.Update(func(s *lifecycle.PersistedState) {
			s.Instances = healed
		}); err != nil {
			a.logger.Printf("re-adopt state heal warning: %v", err)
		}
	}
	if adoptedCount > 0 || leaseCount > 0 {
		a.logger.Printf("re-adopted %d running instance(s) and %d lease(s)", adoptedCount, leaseCount)
	}
	return nil
}

// Handler returns the agent's local HTTP mux serving /health and authenticated /proxy/<inst-id>/*.
func (a *Agent) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"status":"ok"}`))
	})
	mux.HandleFunc("/proxy/", a.handleDataProxy)
	return mux
}

func (a *Agent) verifyClusterSecret(r *http.Request) bool {
	if len(a.cfg.ClusterSecret) == 0 {
		return false
	}
	got := strings.TrimSpace(r.Header.Get(HeaderClusterSecret))
	if got == "" {
		return false
	}
	wantHash := sha256.Sum256(a.cfg.ClusterSecret)
	gotHash := sha256.Sum256([]byte(got))
	return subtle.ConstantTimeCompare(wantHash[:], gotHash[:]) == 1
}

func (a *Agent) handleDataProxy(w http.ResponseWriter, r *http.Request) {
	if !a.verifyClusterSecret(r) {
		http.Error(w, "unauthorized", http.StatusUnauthorized)
		return
	}
	rest := strings.TrimPrefix(r.URL.Path, "/proxy/")
	slash := strings.IndexByte(rest, '/')
	var instID, forwardPath string
	if slash < 0 {
		instID = rest
		forwardPath = "/"
	} else {
		instID = rest[:slash]
		forwardPath = rest[slash:]
	}

	a.mu.Lock()
	mi, ok := a.instances[instID]
	var upstreamStr, upstreamKeyFile string
	if ok && mi.status == types.InstanceReady {
		upstreamStr = mi.handle.UpstreamURL
		if upstreamStr == "" {
			if mi.handle.Driver == lifecycle.DriverExternal {
				upstreamStr = mi.recipe.Protocol.Upstream
			} else if mi.handle.Port > 0 {
				upstreamStr = lifecycle.ExpandRecipe(mi.recipe, mi.handle.Port, nil).Protocol.Upstream
			}
		}
		upstreamKeyFile = mi.recipe.Protocol.UpstreamKeyFile
	}
	a.mu.Unlock()

	if upstreamStr == "" {
		http.Error(w, "instance not ready", http.StatusServiceUnavailable)
		return
	}
	target, err := url.Parse(upstreamStr)
	if err != nil {
		http.Error(w, "bad upstream url", http.StatusBadGateway)
		return
	}
	var upstreamBearer string
	if upstreamKeyFile != "" {
		if raw, rerr := os.ReadFile(upstreamKeyFile); rerr == nil {
			upstreamBearer = strings.TrimSpace(string(raw))
		}
	}

	rp := &httputil.ReverseProxy{
		Transport:     a.proxyTrans,
		FlushInterval: -1, // flush SSE tokens immediately
		Director: func(req *http.Request) {
			req.URL.Scheme = target.Scheme
			req.URL.Host = target.Host
			req.URL.Path = strings.TrimRight(target.Path, "/") + forwardPath
			req.URL.RawQuery = r.URL.RawQuery
			req.Host = target.Host
			req.Header.Del(HeaderClusterSecret)
			if upstreamBearer != "" {
				req.Header.Set("Authorization", "Bearer "+upstreamBearer)
			}
		},
	}
	rp.ServeHTTP(w, r)
}

// Run executes the heartbeat and long-poll desired-state loops until ctx is cancelled.
func (a *Agent) Run(ctx context.Context) {
	// Initial probe + heartbeat immediately on boot.
	a.probeHardware(ctx)
	a.sendHeartbeatAndReconcile(ctx)

	go a.watchLoop(ctx)

	ticker := time.NewTicker(a.cfg.HeartbeatInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			a.probeHardware(ctx)
			a.sendHeartbeatAndReconcile(ctx)
		case <-a.hbTrigger:
			a.sendHeartbeatAndReconcile(ctx)
		}
	}
}

// probeExternalRecipes attaches already-running `driver: external` local services
// automatically so pre-existing systemd services (like external engine units)
// appear immediately as ready in coordinator status and budget without waiting for a cold start.
func (a *Agent) probeExternalRecipes(ctx context.Context) {
	a.mu.Lock()
	var externals []types.RecipeSpec
	for _, r := range a.recipes {
		if r.Lifecycle.Driver == lifecycle.DriverExternal && r.Lifecycle.HealthURL != "" {
			externals = append(externals, r)
		}
	}
	a.mu.Unlock()

	for _, r := range externals {
		instID := "inst_" + r.Name
		reqCtx, cancel := context.WithTimeout(ctx, 1200*time.Millisecond)
		req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, r.Lifecycle.HealthURL, nil)
		alive := false
		if err == nil {
			if r.Protocol.UpstreamKeyFile != "" {
				if raw, rerr := os.ReadFile(r.Protocol.UpstreamKeyFile); rerr == nil {
					if tok := strings.TrimSpace(string(raw)); tok != "" {
						req.Header.Set("Authorization", "Bearer "+tok)
					}
				}
			}
			if resp, derr := a.httpClient.Do(req); derr == nil {
				alive = resp.StatusCode >= 200 && resp.StatusCode < 300
				_ = resp.Body.Close()
			}
		}
		cancel()

		a.mu.Lock()
		existing, ok := a.instances[instID]
		var persistHandle *lifecycle.Handle
		if alive {
			if !ok {
				h := lifecycle.Handle{
					InstanceID:   instID,
					Recipe:       r.Name,
					Driver:       lifecycle.DriverExternal,
					GPUs:         append([]string(nil), r.Requires.Devices...),
					StartedAt:    time.Now(),
					UpstreamURL:  r.Protocol.Upstream,
					HealthURL:    r.Lifecycle.HealthURL,
					TelemetryURL: r.Telemetry.URL,
				}
				a.instances[instID] = &managedInstance{
					handle: h,
					recipe: r,
					status: types.InstanceReady,
				}
			} else if existing.handle.Driver == lifecycle.DriverExternal {
				existing.recipe = r
				existing.status = types.InstanceReady
				existing.lastErr = ""
				if reconciled, changed := reconcileHandleFromRecipe(existing.handle, r); changed {
					existing.handle = reconciled
					hCopy := reconciled
					persistHandle = &hCopy
				}
			}
		} else if ok && existing.handle.Driver == lifecycle.DriverExternal {
			delete(a.instances, instID)
		}
		a.mu.Unlock()

		if persistHandle != nil && a.stateStore != nil {
			_ = a.stateStore.Update(func(s *lifecycle.PersistedState) {
				s.Instances[instID] = *persistHandle
			})
		}
	}
}

func (a *Agent) triggerHeartbeat() {
	select {
	case a.hbTrigger <- struct{}{}:
	default:
	}
}

func (a *Agent) probeHardware(ctx context.Context) {
	a.probeExternalRecipes(ctx)

	host, err := hwprobe.ProbeHost(a.cfg.ProbeConfig)
	if err != nil {
		a.logger.Printf("host probe warning: %v", err)
	}
	gpus, err := hwprobe.ProbeAllGPUs(ctx, a.cfg.ProbeConfig)
	if err != nil {
		a.logger.Printf("gpu probe warning: %v", err)
	}

	a.mu.Lock()
	now := time.Now()
	managedPCI := make(map[string]bool)
	for _, mi := range a.instances {
		if mi.status == types.InstanceReady || mi.status == types.InstanceStarting {
			for _, pci := range mi.handle.GPUs {
				managedPCI[pci] = true
			}
		}
	}
	for _, l := range a.leases {
		if l.Active {
			for _, pci := range l.GPUs {
				managedPCI[pci] = true
			}
		}
	}
	for pci, st := range a.stoppingGPUs {
		if st.active > 0 || now.Before(st.until) {
			managedPCI[pci] = true
		} else {
			delete(a.stoppingGPUs, pci)
		}
	}
	threshold := a.cfg.ProbeConfig.ForeignBusyThresholdGB
	if threshold <= 0 {
		threshold = hwprobe.DefaultForeignBusyThresholdGB
	}
	gpus = hwprobe.ApplyForeignBusy(gpus, managedPCI, threshold)
	a.lastHost = host
	a.lastGPUs = gpus
	a.mu.Unlock()
}

// BuildHeartbeat assembles the current AgentHeartbeat payload (with live engine telemetry).
func (a *Agent) BuildHeartbeat(ctx context.Context) types.AgentHeartbeat {
	a.mu.Lock()
	hb := types.AgentHeartbeat{
		NodeID:           a.cfg.NodeID,
		DataAddr:         strings.TrimRight(a.cfg.DataAddr, "/"),
		LastRevision:     a.lastRevision,
		Host:             a.lastHost,
		GPUs:             append([]types.GPUState(nil), a.lastGPUs...),
		AvailableRecipes: make(map[string]types.RecipeSpec, len(a.recipes)),
	}
	for k, v := range a.recipes {
		hb.AvailableRecipes[k] = v
	}
	instSnap := make([]*managedInstance, 0, len(a.instances))
	for _, mi := range a.instances {
		instSnap = append(instSnap, mi)
	}
	for _, l := range a.leases {
		hb.ObservedLeases = append(hb.ObservedLeases, l)
	}
	a.mu.Unlock()

	sort.Slice(instSnap, func(i, j int) bool { return instSnap[i].handle.InstanceID < instSnap[j].handle.InstanceID })
	now := time.Now()

	for _, mi := range instSnap {
		a.mu.Lock()
		h := mi.handle
		rec := mi.recipe
		status := mi.status
		lastErr := mi.lastErr
		a.mu.Unlock()

		var uptimeMS int64
		if !h.StartedAt.IsZero() && now.After(h.StartedAt) {
			uptimeMS = now.Sub(h.StartedAt).Milliseconds()
		}

		proxyURL := ""
		if a.cfg.DataAddr != "" && status == types.InstanceReady {
			proxyURL = strings.TrimRight(a.cfg.DataAddr, "/") + "/proxy/" + h.InstanceID
		} else if status == types.InstanceReady {
			proxyURL = h.UpstreamURL
		}

		obs := types.ObservedInstance{
			InstanceID:  h.InstanceID,
			Recipe:      h.Recipe,
			Model:       rec.Model,
			Service:     rec.Service,
			Status:      status,
			Port:        h.Port,
			UpstreamURL: proxyURL,
			GPUs:        append([]string(nil), h.GPUs...),
			RAMGB:       rec.Requires.RAMGB,
			UptimeMS:    uptimeMS,
			SlotsTotal:  rec.Capabilities.EffectiveSlots(),
			LastError:   lastErr,
		}

		if status == types.InstanceReady && h.TelemetryURL != "" && rec.Telemetry.Adapter != telemetry.AdapterProxyOnly {
			if snap, ok := a.scrapeLocalTelemetry(ctx, mi, h.TelemetryURL, rec.Telemetry.Adapter); ok {
				if snap.SlotsTotal > 0 {
					obs.SlotsTotal = snap.SlotsTotal
				}
				obs.SlotsBusy = snap.SlotsBusy
				obs.DecodeTPS = snap.DecodeTPS
				obs.PrefillTPS = snap.PrefillTPS
			}
		}

		hb.ObservedInstances = append(hb.ObservedInstances, obs)
	}
	return hb
}

func (a *Agent) scrapeLocalTelemetry(ctx context.Context, mi *managedInstance, metricsURL, adapter string) (telemetry.Snapshot, bool) {
	reqCtx, cancel := context.WithTimeout(ctx, 1200*time.Millisecond)
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, metricsURL, nil)
	if err != nil {
		return telemetry.Snapshot{}, false
	}
	resp, err := a.httpClient.Do(req)
	if err != nil {
		return telemetry.Snapshot{}, false
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return telemetry.Snapshot{}, false
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return telemetry.Snapshot{}, false
	}

	a.mu.Lock()
	defer a.mu.Unlock()
	switch adapter {
	case telemetry.AdapterJSONMetrics:
		snap, err := telemetry.ParseJSONMetrics(body, &mi.jsonPrev)
		return snap, err == nil
	case telemetry.AdapterLlamaCpp:
		snap, err := telemetry.ParseLlamaCppMetrics(string(body), nil, &mi.llamaPrev, time.Now())
		return snap, err == nil
	case telemetry.AdapterComfyUIQueue:
		snap, err := telemetry.ParseComfyUIQueue(body)
		return snap, err == nil
	default:
		return telemetry.Snapshot{}, false
	}
}

func (a *Agent) sendHeartbeatAndReconcile(ctx context.Context) {
	if a.cfg.CoordinatorURL == "" {
		return
	}
	hb := a.BuildHeartbeat(ctx)
	payload, err := json.Marshal(hb)
	if err != nil {
		return
	}

	hbCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	urlStr := strings.TrimRight(a.cfg.CoordinatorURL, "/") + "/v1/tarmac/agent/heartbeat"
	req, err := http.NewRequestWithContext(hbCtx, http.MethodPost, urlStr, bytes.NewReader(payload))
	if err != nil {
		return
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set(HeaderClusterSecret, string(a.cfg.ClusterSecret))

	resp, err := a.httpClient.Do(req)
	if err != nil {
		return
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return
	}
	var desired types.DesiredState
	if err := json.NewDecoder(resp.Body).Decode(&desired); err != nil {
		return
	}
	a.Reconcile(ctx, desired)
}

func (a *Agent) watchLoop(ctx context.Context) {
	if a.cfg.CoordinatorURL == "" {
		return
	}
	for {
		if ctx.Err() != nil {
			return
		}
		a.mu.Lock()
		since := a.lastRevision
		a.mu.Unlock()

		urlStr := fmt.Sprintf("%s/v1/tarmac/agent/watch?node=%s&since_rev=%d&timeout_ms=25000",
			strings.TrimRight(a.cfg.CoordinatorURL, "/"), url.QueryEscape(a.cfg.NodeID), since)
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, urlStr, nil)
		if err != nil {
			return
		}
		req.Header.Set(HeaderClusterSecret, string(a.cfg.ClusterSecret))

		resp, err := a.httpClient.Do(req)
		if err != nil {
			select {
			case <-ctx.Done():
				return
			case <-time.After(time.Second):
				continue
			}
		}
		if resp.StatusCode == http.StatusOK {
			var desired types.DesiredState
			if err := json.NewDecoder(resp.Body).Decode(&desired); err == nil {
				resp.Body.Close()
				a.Reconcile(ctx, desired)
				continue
			}
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusNoContent {
			select {
			case <-ctx.Done():
				return
			case <-time.After(time.Second):
			}
		}
	}
}

// Reconcile idempotently converges local engines & leases toward coordinator DesiredState.
func (a *Agent) Reconcile(ctx context.Context, desired types.DesiredState) {
	a.mu.Lock()
	if desired.Epoch < a.lastEpoch {
		a.mu.Unlock()
		return // fenced stale coordinator
	}
	if desired.Epoch == a.lastEpoch && desired.Revision <= a.lastRevision {
		a.mu.Unlock()
		return // already applied
	}
	a.lastEpoch = desired.Epoch
	a.lastRevision = desired.Revision

	// Sync coordinator-granted leases into local awareness.
	newLeases := make(map[string]types.ObservedLease, len(desired.Leases))
	for _, dl := range desired.Leases {
		if existing, ok := a.leases[dl.LeaseID]; ok {
			newLeases[dl.LeaseID] = existing
		} else {
			newLeases[dl.LeaseID] = types.ObservedLease{
				LeaseID: dl.LeaseID,
				Owner:   dl.Owner,
				Purpose: dl.Purpose,
				GPUs:    append([]string(nil), dl.GPUs...),
				RAMGB:   dl.RAMGB,
				Active:  true,
			}
		}
	}
	a.leases = newLeases

	wantByID := make(map[string]types.DesiredInstance, len(desired.Instances))
	for _, di := range desired.Instances {
		wantByID[di.InstanceID] = di
	}

	var toStop []lifecycle.Handle
	var toCancel []context.CancelFunc
	for id, mi := range a.instances {
		if mi.handle.Driver == lifecycle.DriverExternal {
			continue // external services are discovered & tracked by probeExternalRecipes
		}
		if _, wanted := wantByID[id]; !wanted {
			if mi.cancelStart != nil {
				toCancel = append(toCancel, mi.cancelStart)
			}
			// Only enqueue Stop for handles that have actually bound a PID or systemd unit;
			// in-flight starts are stopped via context cancellation and post-Start cleanup below.
			if mi.status != types.InstanceStarting || mi.handle.PID > 0 || mi.handle.UnitName != "" {
				toStop = append(toStop, mi.handle)
				a.beginStoppingGPUsLocked(mi.handle.GPUs)
			} else if len(mi.handle.GPUs) > 0 {
				a.markStoppingGraceLocked(mi.handle.GPUs)
			}
			delete(a.instances, id)
		}
	}

	type startJob struct {
		di         types.DesiredInstance
		rec        types.RecipeSpec
		gpuIndices []int
		startCtx   context.Context
		cancel     context.CancelFunc
	}
	var toStart []startJob
	gpuIndexByPCI := make(map[string]int, len(a.lastGPUs))
	for _, g := range a.lastGPUs {
		gpuIndexByPCI[g.PCIAddr] = g.BackendIndex
	}

	for _, di := range desired.Instances {
		if existing, ok := a.instances[di.InstanceID]; ok && existing.status != types.InstanceFailed {
			continue
		}
		rec, ok := a.recipes[di.Recipe]
		if !ok {
			a.logger.Printf("desired recipe %q not available locally on %s", di.Recipe, a.cfg.NodeID)
			continue
		}
		indices := make([]int, 0, len(di.GPUs))
		for _, pci := range di.GPUs {
			if idx, ok := gpuIndexByPCI[pci]; ok && idx >= 0 {
				indices = append(indices, idx)
			}
		}
		startCtx, startCancel := context.WithCancel(ctx)
		a.instances[di.InstanceID] = &managedInstance{
			handle: lifecycle.Handle{
				InstanceID:   di.InstanceID,
				Recipe:       di.Recipe,
				Driver:       rec.Lifecycle.Driver,
				Port:         di.Port,
				GPUs:         append([]string(nil), di.GPUs...),
				StartedAt:    time.Now(),
				StopTimeoutS: rec.Lifecycle.StopTimeoutS,
			},
			recipe:      rec,
			status:      types.InstanceStarting,
			cancelStart: startCancel,
		}
		toStart = append(toStart, startJob{di: di, rec: rec, gpuIndices: indices, startCtx: startCtx, cancel: startCancel})
	}
	a.persistStateLocked()
	a.mu.Unlock()

	for _, cancel := range toCancel {
		cancel()
	}

	// Stop unwanted instances synchronously before launching replacements so VRAM is released cleanly.
	blockedGPUs := make(map[string]bool)
	for _, h := range toStop {
		stopTimeout := 30 * time.Second
		if h.StopTimeoutS > 0 {
			if custom := time.Duration(h.StopTimeoutS)*time.Second + 15*time.Second; custom > stopTimeout {
				stopTimeout = custom
			}
		}
		stopCtx, cancel := context.WithTimeout(ctx, stopTimeout)
		stopErr := a.mgr.Stop(stopCtx, h)
		cancel()
		stillAlive := false
		if stopErr != nil {
			a.logger.Printf("stop %s (%s): %v", h.InstanceID, h.Recipe, stopErr)
			checkCtx, checkCancel := context.WithTimeout(ctx, 5*time.Second)
			stillAlive = a.mgr.UnitActive(checkCtx, h)
			checkCancel()
		}
		a.mu.Lock()
		if stillAlive {
			// Keep the still-running instance tracked as draining so the next reconcile retries
			// stopping it, and block any replacement from launching onto its GPUs.
			if rec, ok := a.recipes[h.Recipe]; ok {
				a.instances[h.InstanceID] = &managedInstance{
					handle:  h,
					recipe:  rec,
					status:  types.InstanceDraining,
					lastErr: stopErr.Error(),
				}
			}
			for _, pci := range h.GPUs {
				blockedGPUs[pci] = true
			}
		}
		a.endStoppingGPUsLocked(h.GPUs)
		if stillAlive {
			a.persistStateLocked()
		}
		a.mu.Unlock()
	}
	if len(toStop) > 0 || len(toCancel) > 0 {
		a.triggerHeartbeat()
	}

	// Start newly desired instances asynchronously so heartbeat loop never blocks on slow loads.
	for _, job := range toStart {
		job := job
		blocked := false
		for _, pci := range job.di.GPUs {
			if blockedGPUs[pci] {
				blocked = true
				break
			}
		}
		if blocked {
			job.cancel()
			a.mu.Lock()
			if mi, ok := a.instances[job.di.InstanceID]; ok && mi.status == types.InstanceStarting {
				delete(a.instances, job.di.InstanceID)
				a.persistStateLocked()
			}
			a.mu.Unlock()
			a.logger.Printf("defer start %s (%s): previous occupant still active on target GPU(s)", job.di.InstanceID, job.di.Recipe)
			continue
		}
		go func() {
			defer job.cancel()
			spec := lifecycle.StartSpec{
				InstanceID: job.di.InstanceID,
				Recipe:     job.rec,
				Port:       job.di.Port,
				GPUs:       job.di.GPUs,
				GPUIndices: job.gpuIndices,
			}
			handle, err := a.mgr.Start(job.startCtx, spec)
			a.mu.Lock()
			mi, stillTracked := a.instances[job.di.InstanceID]
			if stillTracked {
				mi.cancelStart = nil
				if err != nil {
					mi.status = types.InstanceFailed
					mi.lastErr = err.Error()
					a.markStoppingGraceLocked(mi.handle.GPUs)
					a.logger.Printf("start %s (%s) failed: %v", job.di.InstanceID, job.di.Recipe, err)
				} else {
					mi.handle = handle
					mi.status = types.InstanceReady
					mi.lastErr = ""
					a.logger.Printf("instance %s (%s) ready on port %d", job.di.InstanceID, job.di.Recipe, handle.Port)
				}
				a.persistStateLocked()
			}
			if !stillTracked && err == nil {
				a.beginStoppingGPUsLocked(handle.GPUs)
			}
			a.mu.Unlock()
			// If the instance was removed while Start was finishing, stop the engine immediately so it is never orphaned.
			if !stillTracked && err == nil {
				stopCtx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
				if serr := a.mgr.Stop(stopCtx, handle); serr != nil {
					a.logger.Printf("stop orphaned %s (%s): %v", handle.InstanceID, handle.Recipe, serr)
				}
				cancel()
				a.mu.Lock()
				a.endStoppingGPUsLocked(handle.GPUs)
				a.mu.Unlock()
			}
			a.triggerHeartbeat()
		}()
	}
}

func (a *Agent) beginStoppingGPUsLocked(gpus []string) {
	for _, pci := range gpus {
		st := a.stoppingGPUs[pci]
		st.active++
		a.stoppingGPUs[pci] = st
	}
}

func (a *Agent) endStoppingGPUsLocked(gpus []string) {
	until := time.Now().Add(stopVRAMGraceWindow)
	for _, pci := range gpus {
		st := a.stoppingGPUs[pci]
		if st.active > 0 {
			st.active--
		}
		if until.After(st.until) {
			st.until = until
		}
		a.stoppingGPUs[pci] = st
	}
}

func (a *Agent) markStoppingGraceLocked(gpus []string) {
	until := time.Now().Add(stopVRAMGraceWindow)
	for _, pci := range gpus {
		st := a.stoppingGPUs[pci]
		if until.After(st.until) {
			st.until = until
		}
		a.stoppingGPUs[pci] = st
	}
}

func (a *Agent) persistStateLocked() {
	if a.stateStore == nil {
		return
	}
	st := lifecycle.EmptyState()
	for id, mi := range a.instances {
		if mi.status == types.InstanceReady {
			st.Instances[id] = mi.handle
		} else if (mi.status == types.InstanceStarting || mi.status == types.InstanceDraining) &&
			(mi.handle.Driver == lifecycle.DriverExternal || mi.handle.UnitName != "" || mi.handle.PID > 0) {
			st.Instances[id] = mi.handle
		}
	}
	for id, l := range a.leases {
		if l.Active {
			st.Leases[id] = lifecycle.LeaseRecord{
				ID:       l.LeaseID,
				UnitName: l.UnitName,
				Owner:    l.Owner,
				Purpose:  l.Purpose,
				GPUs:     append([]string(nil), l.GPUs...),
				RAMGB:    l.RAMGB,
			}
		}
	}
	if err := a.stateStore.Save(st); err != nil {
		a.logger.Printf("persist agent state: %v", err)
	}
}
