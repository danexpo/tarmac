package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"sort"
	"strings"
	"syscall"
	"time"

	"github.com/danexpo/tarmac/internal/config"
	"github.com/danexpo/tarmac/internal/discovery"
	"github.com/danexpo/tarmac/internal/envelope"
	"github.com/danexpo/tarmac/internal/persist"
	"github.com/danexpo/tarmac/internal/proxy"
	"github.com/danexpo/tarmac/internal/scheduler"
	"github.com/danexpo/tarmac/internal/server"
	"github.com/danexpo/tarmac/internal/telemetry"
	"github.com/danexpo/tarmac/internal/types"
)

type coordinatorApp struct {
	cfgPath     string
	recipesDir  string
	store       *config.Store
	engine      *scheduler.Engine
	proxy       *proxy.Handler
	server      *server.Server
	poller      *telemetry.Poller
	saver       *persist.DebouncedSaver
	recipeCache *persist.RecipeCache
	logger      *log.Logger
}

func newCoordinatorApp(cfgPath, recipesDir string, pollInterval time.Duration, logger *log.Logger) (*coordinatorApp, error) {
	if logger == nil {
		logger = log.New(os.Stderr, "[tarmac] ", log.LstdFlags)
	}
	cfg, err := config.LoadCoordinatorConfig(cfgPath)
	if err != nil {
		return nil, err
	}

	nodeRecipes, allRecipes, err := loadNodeRecipes(recipesDir)
	if err != nil {
		return nil, err
	}
	if len(allRecipes) > 0 {
		warnings, verr := config.VerifyGuaranteedEnvelopes(cfg, allRecipes)
		if verr != nil {
			return nil, verr
		}
		for _, w := range warnings {
			logger.Printf("envelope warning: %s", w)
		}
	}

	store := config.NewStore(cfg)
	st := scheduler.NewFleetState(time.Now())
	st.Models = cfg.Models
	eng := scheduler.NewEngine(st, policyFromConfig(cfg.Scheduler))
	eng.UseRealClock(true)

	// Restore persisted sticky session hashes + per-session output EWMAs if state_dir is configured.
	var saver *persist.DebouncedSaver
	if cfg.StateDir != "" {
		stickyPath := filepath.Join(cfg.StateDir, "sticky.json")
		var ps persist.StickyStore
		loaded, loadErr := ps.Load(stickyPath)
		if loadErr != nil {
			logger.Printf("warning: %v (starting with empty sticky table)", loadErr)
		} else if len(loaded.Sticky) > 0 || len(loaded.SessionOutEWMA) > 0 {
			converted := make(map[string]scheduler.StickyBinding, len(loaded.Sticky))
			for k, v := range loaded.Sticky {
				converted[k] = scheduler.StickyBinding{
					NodeID:     v.NodeID,
					InstanceID: v.InstanceID,
					Recipe:     v.Recipe,
					LastUsed:   v.LastUsed,
				}
			}
			eng.ImportSticky(converted, loaded.SessionOutEWMA)
			logger.Printf("restored %d sticky sessions from %s", len(converted), stickyPath)
		}
		saver = persist.NewDebouncedSaver(
			stickyPath,
			5*time.Second,
			func() persist.StickyState {
				sticky, ewma := eng.ExportSticky()
				out := persist.Empty()
				out.UpdatedAt = time.Now()
				for k, v := range sticky {
					out.Sticky[k] = persist.StickyEntry{
						NodeID:     v.NodeID,
						InstanceID: v.InstanceID,
						Recipe:     v.Recipe,
						LastUsed:   v.LastUsed,
					}
				}
				out.SessionOutEWMA = ewma
				return out
			},
			func(err error) {
				logger.Printf("sticky persist error: %v", err)
			},
		)
	}

	recipesPath := ""
	if cfg.StateDir != "" {
		recipesPath = filepath.Join(cfg.StateDir, "known-recipes.json")
	}
	recipeCache, rcErr := persist.NewRecipeCache(recipesPath, func(err error) {
		logger.Printf("recipes persist error: %v", err)
	})
	if rcErr != nil {
		logger.Printf("warning: %v (starting with empty recipe cache)", rcErr)
	}
	if len(nodeRecipes) > 0 {
		recipeCache.MergeAll(nodeRecipes)
	}

	app := &coordinatorApp{
		cfgPath:     cfgPath,
		recipesDir:  recipesDir,
		store:       store,
		engine:      eng,
		saver:       saver,
		recipeCache: recipeCache,
		logger:      logger,
	}

	prx := proxy.NewHandler(store, eng, envelope.NewRatioCalibrator())
	if saver != nil {
		prx.OnStickyDirty = saver.MarkDirty
	}
	app.proxy = prx
	app.server = server.New(store, eng, prx, app.Reload)
	app.server.KnownRecipes = recipeCache.Snapshot
	app.server.OnNodeRecipes = recipeCache.Update

	// Seed nodes + external poller targets from loaded recipes.
	targets := app.syncNodesAndTargets(nodeRecipes)

	pollerCfg := telemetry.PollerConfig{
		Interval: pollInterval,
		OnUpdate: func(targetID string, health types.NodeHealth, snap telemetry.Snapshot) {
			nodeID, recipeName, ok := splitTargetID(targetID)
			if !ok {
				return
			}
			eng.SyncExternalInstance(scheduler.ExternalSync{
				NodeID:     nodeID,
				InstanceID: "ext_" + recipeName,
				RecipeName: recipeName,
				Healthy:    snap.Healthy,
				NodeHealth: health,
				SlotsTotal: snap.SlotsTotal,
				SlotsBusy:  snap.SlotsBusy,
				DecodeTPS:  snap.DecodeTPS,
				PrefillTPS: snap.PrefillTPS,
				LastPrompt: snap.LastPromptTokens,
				LastReused: snap.LastReusedTokens,
				GPUs:       snap.GPUs,
			})
		},
		OnError: func(targetID string, err error) {
			// Keep logs quiet on expected down/idle targets; only surface unexpected parse errors.
			if strings.Contains(err.Error(), "parse") {
				logger.Printf("telemetry %s: %v", targetID, err)
			}
		},
	}
	app.poller = telemetry.NewPoller(pollerCfg, targets)
	return app, nil
}

func (a *coordinatorApp) Start(ctx context.Context) {
	a.poller.Start(ctx)
	go a.runHousekeeping(ctx)
}

func (a *coordinatorApp) runHousekeeping(ctx context.Context) {
	ticker := time.NewTicker(5 * time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			cfg := a.store.Get()
			if cfg != nil && cfg.Scheduler.GlobalIdleTTLS > 0 {
				if reaped := a.engine.ReapIdle(float64(cfg.Scheduler.GlobalIdleTTLS)); len(reaped) > 0 {
					a.logger.Printf("reaped idle instances: %v", reaped)
				}
			}
			if expired := a.engine.ReapExpiredLeases(); len(expired) > 0 {
				a.logger.Printf("expired standalone leases: %v", expired)
			}
			if warmed := a.engine.ReconcileKeepWarm(); len(warmed) > 0 {
				names := make([]string, 0, len(warmed))
				for _, wp := range warmed {
					names = append(names, wp.NodeID+"/"+wp.Recipe)
				}
				a.logger.Printf("keep_warm starting: %v", names)
			}
			a.engine.SweepStaleAgents(telemetry.DefaultSuspectAfter, telemetry.DefaultOfflineAfter)
		}
	}
}

func (a *coordinatorApp) Close() {
	a.poller.Stop()
	if a.saver != nil {
		if err := a.saver.Flush(); err != nil {
			a.logger.Printf("sticky flush on shutdown failed: %v", err)
		}
		a.saver.Close()
	}
}

func (a *coordinatorApp) Reload() error {
	cfg, err := a.store.ReloadFromFile(a.cfgPath)
	if err != nil {
		return err
	}
	nodeRecipes, allRecipes, err := loadNodeRecipes(a.recipesDir)
	if err != nil {
		return err
	}
	if len(allRecipes) > 0 {
		warnings, verr := config.VerifyGuaranteedEnvelopes(cfg, allRecipes)
		if verr != nil {
			return verr
		}
		for _, w := range warnings {
			a.logger.Printf("reload envelope warning: %s", w)
		}
	}
	a.engine.UpdateModels(cfg.Models)
	a.engine.SetPolicy(policyFromConfig(cfg.Scheduler))
	if a.recipeCache != nil && len(nodeRecipes) > 0 {
		a.recipeCache.MergeAll(nodeRecipes)
	}
	targets := a.syncNodesAndTargets(nodeRecipes)
	a.poller.UpdateTargets(targets)
	a.logger.Printf("config reloaded: %d models, %d external targets", len(cfg.Models), len(targets))
	return nil
}

func (a *coordinatorApp) syncNodesAndTargets(nodeRecipes map[string]map[string]types.RecipeSpec) []telemetry.ExternalTarget {
	nodeIDs := make([]string, 0, len(nodeRecipes))
	for id := range nodeRecipes {
		nodeIDs = append(nodeIDs, id)
	}
	sort.Strings(nodeIDs)

	var targets []telemetry.ExternalTarget
	now := time.Now()
	for _, nodeID := range nodeIDs {
		recs := nodeRecipes[nodeID]
		a.engine.UpsertNode(&types.NodeState{
			ID:               nodeID,
			Health:           "", // brand-new nodes start offline; existing nodes keep live health across hot-reload
			LastHeartbeat:    now,
			AvailableRecipes: recs,
		})
		rNames := make([]string, 0, len(recs))
		for rn := range recs {
			rNames = append(rNames, rn)
		}
		sort.Strings(rNames)

		for _, rn := range rNames {
			r := recs[rn]
			if r.Lifecycle.Driver != config.DriverExternal {
				continue
			}
			bearer := ""
			if r.Protocol.UpstreamKeyFile != "" {
				if raw, err := os.ReadFile(r.Protocol.UpstreamKeyFile); err == nil {
					bearer = strings.TrimSpace(string(raw))
				}
			}
			targets = append(targets, telemetry.ExternalTarget{
				ID:          nodeID + "/" + r.Name,
				HealthURL:   r.Lifecycle.HealthURL,
				MetricsURL:  r.Telemetry.URL,
				SlotsURL:    r.Telemetry.SlotsURL,
				Adapter:     r.Telemetry.Adapter,
				BearerToken: bearer,
			})
		}
	}
	return targets
}

// loadNodeRecipes supports both:
//   - flat single-node dir:  recipes/*.yaml -> node "local"
//   - multi-node subdirs:    recipes/<node-id>/*.yaml -> node "<node-id>"
func loadNodeRecipes(dir string) (byNode map[string]map[string]types.RecipeSpec, all map[string]types.RecipeSpec, err error) {
	byNode = make(map[string]map[string]types.RecipeSpec)
	all = make(map[string]types.RecipeSpec)
	if dir == "" {
		return byNode, all, nil
	}

	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, nil, fmt.Errorf("read recipes dir %s: %w", dir, err)
	}

	// Check flat YAML files in root dir -> node "local".
	flat, err := config.LoadRecipesDir(dir)
	if err != nil {
		return nil, nil, err
	}
	if len(flat) > 0 {
		byNode["local"] = flat
		for k, v := range flat {
			all[k] = v
		}
	}

	// Check subdirectories -> each subdir is a node ID.
	for _, e := range entries {
		if !e.IsDir() || strings.HasPrefix(e.Name(), ".") {
			continue
		}
		nodeID := e.Name()
		subPath := filepath.Join(dir, nodeID)
		recs, err := config.LoadRecipesDir(subPath)
		if err != nil {
			return nil, nil, err
		}
		if len(recs) == 0 {
			continue
		}
		byNode[nodeID] = recs
		for k, v := range recs {
			if _, dup := all[k]; dup {
				return nil, nil, fmt.Errorf("duplicate recipe name %q across nodes (seen again in %s)", k, subPath)
			}
			all[k] = v
		}
	}
	return byNode, all, nil
}

func splitTargetID(id string) (nodeID, recipe string, ok bool) {
	i := strings.IndexByte(id, '/')
	if i <= 0 || i+1 >= len(id) {
		return "", "", false
	}
	return id[:i], id[i+1:], true
}

func policyFromConfig(sc config.SchedulerConfig) scheduler.Policy {
	pol := scheduler.DefaultPolicy()
	pol.SpeculativeWarmup = sc.SpeculativeWarmup
	if sc.WarmupCooldownS > 0 {
		pol.WarmupCooldownS = float64(sc.WarmupCooldownS)
	}
	if sc.WarmupUnusedTTLS > 0 {
		pol.WarmupUnusedTTLS = float64(sc.WarmupUnusedTTLS)
	}
	if sc.StickyHysteresisPct > 0 {
		pol.StickyHysteresisPct = sc.StickyHysteresisPct / 100.0
	}
	if sc.StickyHysteresisS > 0 {
		pol.StickyHysteresisS = sc.StickyHysteresisS
	}
	if sc.RoutingMode != types.RoutingModeUnset {
		pol.RoutingMode = sc.RoutingMode
	}
	return pol
}

func runCoordinator(args []string) error {
	fs := flag.NewFlagSet("coordinator", flag.ContinueOnError)
	cfgPath := fs.String("config", "", "path to coordinator.yaml")
	recipesDir := fs.String("recipes", "", "path to recipes directory (flat or <node-id>/*.yaml)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *cfgPath == "" {
		return fmt.Errorf("--config is required")
	}

	logger := log.New(os.Stderr, "[tarmac] ", log.LstdFlags)
	app, err := newCoordinatorApp(*cfgPath, *recipesDir, telemetry.DefaultPollInterval, logger)
	if err != nil {
		return err
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	app.Start(ctx)
	defer app.Close()

	// Hot-reload on SIGHUP without dropping active streams.
	hup := make(chan os.Signal, 1)
	signal.Notify(hup, syscall.SIGHUP)
	go func() {
		for {
			select {
			case <-hup:
				if err := app.Reload(); err != nil {
					logger.Printf("SIGHUP reload failed (kept existing config): %v", err)
				}
			case <-ctx.Done():
				return
			}
		}
	}()

	cfg := app.store.Get()
	if adv := startDiscoveryAdvertiser(ctx, app, logger); adv != nil {
		defer adv.Close()
	}

	mainSrv := &http.Server{
		Addr:              cfg.Listen,
		Handler:           app.server.Handler(),
		ReadHeaderTimeout: 15 * time.Second,
	}

	var statsSrv *http.Server
	if cfg.StatsListen != "" && cfg.StatsListen != cfg.Listen {
		sseCtx, sseCancel := context.WithCancel(context.Background())
		statsSrv = &http.Server{
			Addr:              cfg.StatsListen,
			Handler:           app.server.StatsHandler(),
			ReadHeaderTimeout: 10 * time.Second,
			BaseContext:       func(net.Listener) context.Context { return sseCtx },
		}
		statsSrv.RegisterOnShutdown(sseCancel)
		go func() {
			logger.Printf("stats listening on %s", statsSrv.Addr)
			if err := statsSrv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
				logger.Printf("stats server error: %v", err)
			}
		}()
	}

	errCh := make(chan error, 1)
	go func() {
		logger.Printf("coordinator listening on %s", mainSrv.Addr)
		if err := mainSrv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			errCh <- err
		}
		close(errCh)
	}()

	select {
	case err := <-errCh:
		return err
	case <-ctx.Done():
		logger.Printf("shutting down gracefully...")
		shutCtx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		_ = mainSrv.Shutdown(shutCtx)
		if statsSrv != nil {
			_ = statsSrv.Shutdown(shutCtx)
		}
		return nil
	}
}

func startDiscoveryAdvertiser(ctx context.Context, app *coordinatorApp, logger *log.Logger) *discovery.Advertiser {
	if strings.TrimSpace(os.Getenv("TARMAC_NO_DISCOVERY")) == "1" {
		return nil
	}
	cfg := app.store.Get()
	if cfg == nil {
		return nil
	}
	// Never advertise a loopback-only coordinator onto the LAN: remote joiners
	// would dial their own localhost.
	if host, _, err := net.SplitHostPort(cfg.Listen); err == nil {
		h := strings.ToLower(strings.TrimSpace(host))
		if h == "localhost" {
			return nil
		}
		if ip := net.ParseIP(h); ip != nil && ip.IsLoopback() {
			return nil
		}
	}
	adv, err := discovery.NewAdvertiser(discovery.AdvertiserConfig{
		SecretFunc: func() string {
			if cur := app.store.Get(); cur != nil {
				return string(cur.ClusterSecret)
			}
			return string(cfg.ClusterSecret)
		},
		Logger: logger,
		Info: func() discovery.Announcement {
			cur := app.store.Get()
			if cur == nil {
				cur = cfg
			}
			statsURL := ""
			if cur.StatsListen != "" {
				statsURL = discovery.URLFromListen(cur.StatsListen) + "/"
			}
			snap := app.engine.DashboardSnapshot()
			return discovery.Announcement{
				Version:   version,
				URL:       discovery.URLFromListen(cur.Listen),
				StatsURL:  statsURL,
				NodeCount: snap.Summary.NodesTotal,
			}
		},
	})
	if err != nil {
		logger.Printf("discovery advertiser disabled: %v", err)
		return nil
	}
	if err := adv.Start(ctx); err != nil {
		logger.Printf("discovery advertiser disabled: %v", err)
		return nil
	}
	return adv
}
