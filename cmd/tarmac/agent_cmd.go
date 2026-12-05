package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/danexpo/tarmac/internal/agent"
	"github.com/danexpo/tarmac/internal/config"
	"github.com/danexpo/tarmac/internal/lifecycle"
	"github.com/danexpo/tarmac/internal/scheduler"
	"github.com/danexpo/tarmac/internal/telemetry"
	"github.com/danexpo/tarmac/internal/types"
)

func runAgent(args []string) error {
	fs := flag.NewFlagSet("agent", flag.ContinueOnError)
	nodeID := fs.String("node", "", "node ID (default: lowercase hostname)")
	coordURL := fs.String("coordinator", "http://127.0.0.1:8092", "coordinator base URL")
	clusterKeyFile := fs.String("cluster-key", "", "path to cluster secret file")
	recipesDir := fs.String("recipes", "", "directory of node-local recipe YAML files")
	listenAddr := fs.String("listen", "127.0.0.1:8190", "agent data-plane proxy listen address")
	dataAddr := fs.String("data-addr", "", "advertised URL coordinator dials to reach /proxy/* (default http://<listen>)")
	statePath := fs.String("state", "", "local durable state JSON path")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *clusterKeyFile == "" {
		return fmt.Errorf("--cluster-key is required")
	}
	secretBytes, err := os.ReadFile(*clusterKeyFile)
	if err != nil {
		return fmt.Errorf("read cluster key: %w", err)
	}
	secret := []byte(strings.TrimSpace(string(secretBytes)))
	if len(secret) == 0 {
		return fmt.Errorf("cluster key file %s is empty", *clusterKeyFile)
	}

	if *nodeID == "" {
		h, _ := os.Hostname()
		*nodeID = strings.ToLower(strings.TrimSpace(h))
	}
	if *dataAddr == "" {
		*dataAddr = "http://" + *listenAddr
	}
	if *statePath == "" {
		home, _ := os.UserHomeDir()
		*statePath = filepath.Join(home, ".local", "state", "tarmac", "agent-"+*nodeID+".json")
	}

	logger := log.New(os.Stderr, fmt.Sprintf("[tarmac-agent:%s] ", *nodeID), log.LstdFlags)
	ag, err := agent.New(agent.Config{
		NodeID:         *nodeID,
		CoordinatorURL: *coordURL,
		ClusterSecret:  secret,
		DataAddr:       *dataAddr,
		ListenAddr:     *listenAddr,
		RecipesDir:     *recipesDir,
		StatePath:      *statePath,
		Logger:         logger,
	})
	if err != nil {
		return err
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	if err := ag.ReAdopt(ctx); err != nil {
		logger.Printf("re-adopt warning: %v", err)
	}

	srv := &http.Server{
		Addr:              *listenAddr,
		Handler:           ag.Handler(),
		ReadHeaderTimeout: 15 * time.Second,
	}
	errCh := make(chan error, 1)
	go func() {
		logger.Printf("agent proxy listening on %s (coordinator=%s)", *listenAddr, *coordURL)
		if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			errCh <- err
		}
		close(errCh)
	}()

	go ag.Run(ctx)

	select {
	case err := <-errCh:
		return err
	case <-ctx.Done():
		logger.Printf("agent shutting down (running engine scopes stay alive for re-adoption)...")
		shutCtx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutCtx)
		return nil
	}
}

// runUp runs coordinator + embedded local node agent in one process (60-second single-node mode).
func runUp(args []string) error {
	fs := flag.NewFlagSet("up", flag.ContinueOnError)
	cfgPath := fs.String("config", "", "path to coordinator.yaml")
	recipesDir := fs.String("recipes", "", "directory of local recipe YAML files")
	nodeID := fs.String("node", "", "local node ID (default: lowercase hostname)")
	agentListen := fs.String("agent-listen", "127.0.0.1:8190", "embedded agent proxy listen address")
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
	if *nodeID == "" {
		h, _ := os.Hostname()
		*nodeID = strings.ToLower(strings.TrimSpace(h))
	}

	logger := log.New(os.Stderr, "[tarmac] ", log.LstdFlags)
	// Start coordinator without loading recipes as external targets — the embedded agent advertises them.
	app, err := newCoordinatorApp(*cfgPath, "", telemetry.DefaultPollInterval, logger)
	if err != nil {
		return err
	}

	statePath := ""
	if cfg.StateDir != "" {
		statePath = filepath.Join(cfg.StateDir, "agent-"+*nodeID+".json")
	}
	localCoordURL := "http://" + cfg.Listen
	if strings.HasPrefix(cfg.Listen, "0.0.0.0:") {
		localCoordURL = "http://127.0.0.1:" + strings.TrimPrefix(cfg.Listen, "0.0.0.0:")
	} else if strings.HasPrefix(cfg.Listen, ":") {
		localCoordURL = "http://127.0.0.1" + cfg.Listen
	}

	ag, err := agent.New(agent.Config{
		NodeID:         *nodeID,
		CoordinatorURL: localCoordURL,
		ClusterSecret:  cfg.ClusterSecret,
		DataAddr:       "http://" + *agentListen,
		ListenAddr:     *agentListen,
		RecipesDir:     *recipesDir,
		StatePath:      statePath,
		Logger:         log.New(os.Stderr, fmt.Sprintf("[tarmac-agent:%s] ", *nodeID), log.LstdFlags),
	})
	if err != nil {
		return err
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	if err := ag.ReAdopt(ctx); err != nil {
		logger.Printf("re-adopt warning: %v", err)
	}
	app.Start(ctx)
	defer app.Close()

	hup := make(chan os.Signal, 1)
	signal.Notify(hup, syscall.SIGHUP)
	go func() {
		for {
			select {
			case <-hup:
				if err := app.Reload(); err != nil {
					logger.Printf("SIGHUP reload failed: %v", err)
				}
			case <-ctx.Done():
				return
			}
		}
	}()

	if adv := startDiscoveryAdvertiser(ctx, app, logger); adv != nil {
		defer adv.Close()
	}

	mainSrv := &http.Server{Addr: cfg.Listen, Handler: app.server.Handler(), ReadHeaderTimeout: 15 * time.Second}
	agentSrv := &http.Server{Addr: *agentListen, Handler: ag.Handler(), ReadHeaderTimeout: 15 * time.Second}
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

	errCh := make(chan error, 2)
	go func() {
		logger.Printf("tarmac up: coordinator=%s agent=%s node=%s", cfg.Listen, *agentListen, *nodeID)
		if err := mainSrv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			errCh <- err
		}
	}()
	go func() {
		if err := agentSrv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			errCh <- err
		}
	}()

	// Give coordinator socket a moment to bind before first embedded agent heartbeat.
	time.Sleep(100 * time.Millisecond)
	go ag.Run(ctx)

	select {
	case err := <-errCh:
		return err
	case <-ctx.Done():
		logger.Printf("shutting down gracefully...")
		shutCtx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		_ = mainSrv.Shutdown(shutCtx)
		_ = agentSrv.Shutdown(shutCtx)
		if statsSrv != nil {
			_ = statsSrv.Shutdown(shutCtx)
		}
		return nil
	}
}

func runLeases(args []string) error {
	fs := flag.NewFlagSet("leases", flag.ContinueOnError)
	u := fs.String("url", "", "coordinator URL")
	kf := fs.String("key-file", "", "admin API key file")
	if err := fs.Parse(args); err != nil {
		return err
	}
	c, err := newCLIClient(*u, *kf)
	if err != nil {
		return err
	}
	var resp struct {
		Leases []types.LeaseState `json:"leases"`
	}
	if err := c.doJSON(http.MethodGet, "/v1/tarmac/leases", nil, &resp); err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(resp.Leases)
}

func runLease(args []string) error {
	// Split optional `-- <cmd...>` before flag parsing.
	var flagArgs, cmdArgs []string
	for i, a := range args {
		if a == "--" {
			flagArgs = args[:i]
			cmdArgs = args[i+1:]
			break
		}
	}
	if cmdArgs == nil {
		flagArgs = args
	}

	fs := flag.NewFlagSet("lease", flag.ContinueOnError)
	u := fs.String("url", "", "coordinator URL")
	kf := fs.String("key-file", "", "admin API key file")
	nodeID := fs.String("node", "", "target node ID")
	purpose := fs.String("for", "cli-lease", "short purpose label (e.g. eval, artgen, bench)")
	owner := fs.String("owner", os.Getenv("USER"), "lease owner")
	allGPUs := fs.Bool("all-gpus", false, "lease all GPUs on the node")
	gpuCount := fs.Int("gpu-count", 0, "number of GPUs to lease")
	gpuPCI := fs.String("gpu", "", "comma-separated explicit GPU PCI addresses")
	ramGB := fs.Float64("ram", 0, "host RAM to reserve in GB")
	ttlS := fs.Int("ttl", -1, "auto-expiry TTL in seconds (default: 0 for command-scoped, 3600 for standalone)")
	restore := fs.Bool("restore", false, "re-warm previously resident models after release")
	useScope := fs.Bool("scope", false, "run command inside a local systemd user scope (tarmac-lease-<id>.scope)")
	if err := fs.Parse(flagArgs); err != nil {
		return err
	}
	if len(cmdArgs) == 0 && fs.NArg() > 0 {
		cmdArgs = fs.Args()
	}
	effectiveTTL := *ttlS
	if effectiveTTL < 0 {
		if len(cmdArgs) == 0 {
			effectiveTTL = 3600 // standalone leases auto-expire after 1h unless --ttl overrides
		} else {
			effectiveTTL = 0 // command-scoped leases live until command exits
		}
	}
	if *nodeID == "" {
		h, _ := os.Hostname()
		*nodeID = strings.ToLower(strings.TrimSpace(h))
	}

	var explicitGPUs []string
	if *gpuPCI != "" {
		for _, p := range strings.Split(*gpuPCI, ",") {
			if p = strings.TrimSpace(p); p != "" {
				explicitGPUs = append(explicitGPUs, p)
			}
		}
	}

	c, err := newCLIClient(*u, *kf)
	if err != nil {
		return err
	}
	var grant scheduler.LeaseGrant
	err = c.doJSON(http.MethodPost, "/v1/tarmac/leases", scheduler.LeaseRequest{
		NodeID:          *nodeID,
		Owner:           *owner,
		Purpose:         *purpose,
		AllGPUs:         *allGPUs,
		GPUCount:        *gpuCount,
		GPUs:            explicitGPUs,
		RAMGB:           *ramGB,
		TTLSeconds:      effectiveTTL,
		RestorePrevious: *restore,
	}, &grant)
	if err != nil {
		return err
	}

	// If no command provided, print grant JSON (for programmatic scripts that will DELETE /v1/tarmac/leases/<id>).
	if len(cmdArgs) == 0 {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(grant)
	}

	// Always release the lease on exit (normal, non-zero exit code, error, or Ctrl-C).
	var releaseOnce sync.Once
	releaseLease := func() {
		releaseOnce.Do(func() {
			if delErr := c.doJSON(http.MethodDelete, "/v1/tarmac/leases/"+grant.LeaseID, nil, nil); delErr != nil {
				fmt.Fprintf(os.Stderr, "tarmac lease: release %s failed: %v\n", grant.LeaseID, delErr)
			}
		})
	}
	defer releaseLease()

	// Wait cleanly if overlapping busy instances are draining (Invariant 1).
	if !grant.Ready && len(grant.DrainingInstances) > 0 {
		fmt.Fprintf(os.Stderr, "tarmac lease %s: waiting for draining instance(s) %v...\n", grant.LeaseID, grant.DrainingInstances)
		drainSet := make(map[string]bool, len(grant.DrainingInstances))
		for _, id := range grant.DrainingInstances {
			drainSet[id] = true
		}
		for {
			var snap scheduler.StatusSnapshot
			if err := c.doJSON(http.MethodGet, "/v1/tarmac/status", nil, &snap); err == nil {
				stillBusy := false
				for _, n := range snap.Nodes {
					if n.ID != grant.NodeID {
						continue
					}
					for _, inst := range n.Instances {
						if drainSet[inst.ID] && inst.InFlight > 0 {
							stillBusy = true
						}
					}
				}
				if !stillBusy {
					break
				}
			}
			time.Sleep(500 * time.Millisecond)
		}
	}

	envMap := map[string]string{
		"TARMAC_LEASE_ID":   grant.LeaseID,
		"TARMAC_LEASE_GPUS": strings.Join(grant.AllocatedGPUs, ","),
	}
	if len(grant.GPUIndices) > 0 {
		idxStrs := make([]string, len(grant.GPUIndices))
		for i, idx := range grant.GPUIndices {
			idxStrs[i] = strconv.Itoa(idx)
		}
		joined := strings.Join(idxStrs, ",")
		switch grant.Backend {
		case "rocm":
			envMap["ROCR_VISIBLE_DEVICES"] = joined
		case "cuda":
			envMap["CUDA_VISIBLE_DEVICES"] = joined
			envMap["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
		}
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	if *useScope {
		mgr := lifecycle.NewManager(&lifecycle.ExecRunner{})
		var props []string
		if *ramGB > 0 {
			props = append(props, fmt.Sprintf("MemoryMax=%dG", int(*ramGB)))
		}
		_, code, runErr := mgr.RunLeaseScope(ctx, grant.LeaseID, props, envMap, cmdArgs)
		if runErr != nil {
			return runErr
		}
		if code != 0 {
			releaseLease()
			os.Exit(code)
		}
		return nil
	}

	cmd := exec.CommandContext(ctx, cmdArgs[0], cmdArgs[1:]...)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	cmd.Env = os.Environ()
	for k, v := range envMap {
		cmd.Env = append(cmd.Env, k+"="+v)
	}
	if err := cmd.Run(); err != nil {
		if exitErr, ok := err.(*exec.ExitError); ok {
			releaseLease()
			os.Exit(exitErr.ExitCode())
		}
		return err
	}
	return nil
}

func runUnlease(args []string) error {
	fs := flag.NewFlagSet("unlease", flag.ContinueOnError)
	u := fs.String("url", "", "coordinator URL")
	kf := fs.String("key-file", "", "admin API key file")
	all := fs.Bool("all", false, "release all active leases")
	if err := fs.Parse(args); err != nil {
		return err
	}
	c, err := newCLIClient(*u, *kf)
	if err != nil {
		return err
	}
	if *all {
		var resp struct {
			Leases []types.LeaseState `json:"leases"`
		}
		if err := c.doJSON(http.MethodGet, "/v1/tarmac/leases", nil, &resp); err != nil {
			return err
		}
		if len(resp.Leases) == 0 {
			fmt.Println("no active leases")
			return nil
		}
		for _, l := range resp.Leases {
			if err := c.doJSON(http.MethodDelete, "/v1/tarmac/leases/"+l.ID, nil, nil); err != nil {
				return err
			}
			fmt.Printf("released %s (%s on %s)\n", l.ID, l.Purpose, l.NodeID)
		}
		return nil
	}
	if fs.NArg() < 1 {
		return fmt.Errorf("usage: tarmac unlease <lease-id> | tarmac unlease --all")
	}
	id := fs.Arg(0)
	var out map[string]any
	if err := c.doJSON(http.MethodDelete, "/v1/tarmac/leases/"+id, nil, &out); err != nil {
		return err
	}
	fmt.Printf("released %s\n", id)
	return nil
}
