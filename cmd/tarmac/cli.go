package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/danexpo/tarmac/internal/config"
	"github.com/danexpo/tarmac/internal/envelope"
	"github.com/danexpo/tarmac/internal/export"
	"github.com/danexpo/tarmac/internal/scheduler"
	"github.com/danexpo/tarmac/internal/types"
)

type cliClient struct {
	baseURL string
	token   string
	http    *http.Client
}

func newCLIClient(rawURL, keyFile string) (*cliClient, error) {
	if rawURL == "" {
		rawURL = os.Getenv("TARMAC_URL")
	}
	if rawURL == "" {
		rawURL = "http://127.0.0.1:8092"
	}
	rawURL = strings.TrimRight(rawURL, "/")

	token := strings.TrimSpace(os.Getenv("TARMAC_KEY"))
	if keyFile != "" {
		b, err := os.ReadFile(keyFile)
		if err != nil {
			return nil, fmt.Errorf("read key file: %w", err)
		}
		token = strings.TrimSpace(string(b))
	} else if kf := os.Getenv("TARMAC_KEY_FILE"); token == "" && kf != "" {
		b, err := os.ReadFile(kf)
		if err != nil {
			return nil, fmt.Errorf("read TARMAC_KEY_FILE: %w", err)
		}
		token = strings.TrimSpace(string(b))
	}

	return &cliClient{
		baseURL: rawURL,
		token:   token,
		http:    &http.Client{Timeout: 10 * time.Second},
	}, nil
}

func (c *cliClient) doJSON(method, path string, reqBody any, dst any) error {
	var bodyReader io.Reader
	if reqBody != nil {
		b, err := json.Marshal(reqBody)
		if err != nil {
			return err
		}
		bodyReader = bytes.NewReader(b)
	}
	req, err := http.NewRequest(method, c.baseURL+path, bodyReader)
	if err != nil {
		return err
	}
	if reqBody != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if c.token != "" {
		req.Header.Set("Authorization", "Bearer "+c.token)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return err
	}
	if resp.StatusCode >= 300 {
		return fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(data)))
	}
	if dst != nil {
		return json.Unmarshal(data, dst)
	}
	return nil
}

func runStatus(args []string) error {
	fs := flag.NewFlagSet("status", flag.ContinueOnError)
	u := fs.String("url", "", "coordinator URL (default $TARMAC_URL or http://127.0.0.1:8092)")
	kf := fs.String("key-file", "", "API key file (default $TARMAC_KEY_FILE)")
	asJSON := fs.Bool("json", false, "output raw JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	c, err := newCLIClient(*u, *kf)
	if err != nil {
		return err
	}
	var snap scheduler.StatusSnapshot
	if err := c.doJSON(http.MethodGet, "/v1/tarmac/status", nil, &snap); err != nil {
		return err
	}
	if *asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(snap)
	}

	writeStatus(os.Stdout, snap)
	return nil
}

func instanceAggregateDecodeTPS(inst scheduler.InstanceStatusSummary) float64 {
	if inst.InFlight <= 0 {
		return 0
	}
	if inst.AggregateDecodeTPS > 0 {
		return inst.AggregateDecodeTPS
	}
	return inst.DecodeTPS * float64(inst.InFlight)
}

func nodeAggregateDecodeTPS(n scheduler.NodeStatusSummary) float64 {
	if n.TotalDecodeTPS > 0 {
		return n.TotalDecodeTPS
	}
	total := 0.0
	for _, inst := range n.Instances {
		total += instanceAggregateDecodeTPS(inst)
	}
	return total
}

func nodeActiveSlots(n scheduler.NodeStatusSummary) int {
	slots := 0
	for _, inst := range n.Instances {
		if inst.InFlight > 0 {
			slots += inst.InFlight
		}
	}
	return slots
}

func snapshotAggregateDecodeTPS(snap scheduler.StatusSnapshot) float64 {
	if snap.TotalDecodeTPS > 0 {
		return snap.TotalDecodeTPS
	}
	total := 0.0
	for _, n := range snap.Nodes {
		total += nodeAggregateDecodeTPS(n)
	}
	return total
}

func formatInstanceDecodeTPS(inst scheduler.InstanceStatusSummary) string {
	if inst.InFlight > 1 {
		agg := instanceAggregateDecodeTPS(inst)
		if agg > 0 || inst.DecodeTPS > 0 {
			return fmt.Sprintf("%.1f (%.1f/slot)", agg, inst.DecodeTPS)
		}
	}
	return fmt.Sprintf("%.1f", inst.DecodeTPS)
}

func writeStatus(w io.Writer, snap scheduler.StatusSnapshot) {
	fleetDec := snapshotAggregateDecodeTPS(snap)
	fmt.Fprintf(w, "tarmac  active=%d  queued=%d  nodes=%d", snap.Active, snap.QueueLen, len(snap.Nodes))
	if fleetDec > 0 {
		fmt.Fprintf(w, "  decode=%.1f t/s", fleetDec)
	}
	fmt.Fprintln(w)
	if len(snap.Pins) > 0 {
		fmt.Fprint(w, "pins:")
		for m, p := range snap.Pins {
			fmt.Fprintf(w, "  %s->%s@%s", m, p.Recipe, p.NodeID)
		}
		fmt.Fprintln(w)
	}
	for _, n := range snap.Nodes {
		fmt.Fprintf(w, "\n== %s [%s]", n.ID, n.Health)
		if n.Host.RAMTotalGB > 0 {
			fmt.Fprintf(w, "  RAM %.1f/%.1f GB avail", n.Host.RAMAvailGB, n.Host.RAMTotalGB)
		}
		if nodeDec := nodeAggregateDecodeTPS(n); nodeDec > 0 {
			if nodeActiveSlots(n) > 1 {
				fmt.Fprintf(w, "  DEC %.1f t/s total", nodeDec)
			} else {
				fmt.Fprintf(w, "  DEC %.1f t/s", nodeDec)
			}
		}
		fmt.Fprintln(w)
		for _, g := range n.GPUs {
			extra := ""
			if g.ForeignBusy {
				extra = " FOREIGN-BUSY"
			}
			fmt.Fprintf(w, "  GPU %-12s %-14s VRAM %4.1f/%4.1f GB  %3d%%  %4.0fC  %4.0fW%s\n",
				g.PCIAddr, g.Name, g.VRAMUsedGB, g.VRAMTotalGB, g.UtilPct, g.TempC, g.PowerW, extra)
		}
		if len(n.Instances) == 0 {
			fmt.Fprintln(w, "  (no running instances)")
		} else {
			tw := tabwriter.NewWriter(w, 2, 2, 2, ' ', 0)
			fmt.Fprintln(tw, "  RECIPE\tMODEL\tSTATE\tSLOTS\tDEC t/s\tPRE t/s\tCACHE")
			for _, inst := range n.Instances {
				state := string(inst.Status)
				if inst.Quarantined {
					state += "!"
				}
				fmt.Fprintf(tw, "  %s\t%s\t%s\t%d/%d\t%s\t%.0f\t%d\n",
					inst.Recipe, inst.Model, state, inst.InFlight, inst.SlotsTotal, formatInstanceDecodeTPS(inst), inst.PrefillTPS, inst.CachedSessions)
			}
			_ = tw.Flush()
		}
		shownErr := make(map[string]bool)
		for _, inst := range n.Instances {
			if inst.LastError != "" {
				fmt.Fprintf(w, "  ERROR %s: %s\n", inst.Recipe, inst.LastError)
				shownErr[inst.Recipe] = true
			}
		}
		for _, sf := range n.StartFailures {
			if !shownErr[sf.Recipe] {
				msg := sf.Error
				if msg == "" {
					msg = "startup failed"
				}
				fmt.Fprintf(w, "  START-FAIL %s: %s\n", sf.Recipe, msg)
			}
		}
		for _, l := range n.Leases {
			fmt.Fprintf(w, "  LEASE %s (%s) owner=%s gpus=%v\n", l.ID, l.Purpose, l.Owner, l.AllocatedGPUs)
		}
	}
}

func runExplain(args []string) error {
	fs := flag.NewFlagSet("explain", flag.ContinueOnError)
	u := fs.String("url", "", "coordinator URL")
	kf := fs.String("key-file", "", "API key file")
	asJSON := fs.Bool("json", false, "output raw JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() < 1 {
		return fmt.Errorf("usage: tarmac explain <req-id>")
	}
	c, err := newCLIClient(*u, *kf)
	if err != nil {
		return err
	}
	var rec types.ExplainRecord
	if err := c.doJSON(http.MethodGet, "/v1/tarmac/explain/"+url.PathEscape(fs.Arg(0)), nil, &rec); err != nil {
		return err
	}
	if *asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(rec)
	}
	fmt.Printf("request=%s model=%s priority=%s action=%s chosen=%s/%s sticky_kept=%v\n",
		rec.RequestID, rec.ResolvedModel, rec.Priority, rec.Action, rec.ChosenNode, rec.ChosenRecipe, rec.StickyKept)
	fmt.Printf("reason: %s\n\n", rec.Reason)

	tw := tabwriter.NewWriter(os.Stdout, 2, 2, 2, ' ', 0)
	fmt.Fprintln(tw, "NODE\tRECIPE\tELIG\tWARM\tCACHED\tQUEUE\tLOAD\tPRE\tDEC\tEVICT\tSCORE\tNOTE")
	for _, cand := range rec.Candidates {
		note := cand.RejectReason
		if note == "" && len(cand.EvictVictims) > 0 {
			note = fmt.Sprintf("evict=%v", cand.EvictVictims)
		}
		fmt.Fprintf(tw, "%s\t%s\t%v\t%v\t%d\t%.1fs\t%.1fs\t%.1fs\t%.1fs\t%.1fs\t%.1fs\t%s\n",
			cand.NodeID, cand.Recipe, cand.Eligible, cand.Warm, cand.CachedTokens,
			cand.QueueWaitS, cand.LoadS, cand.PrefillS, cand.DecodeS, cand.EvictCostS, cand.TotalScoreS, note)
	}
	return tw.Flush()
}

func runBudget(args []string) error {
	fs := flag.NewFlagSet("budget", flag.ContinueOnError)
	u := fs.String("url", "", "coordinator URL")
	kf := fs.String("key-file", "", "API key file")
	model := fs.String("model", "", "logical model ID")
	prio := fs.String("priority", "agent", "priority class (batch|agent|interactive)")
	minCtx := fs.Int("min-context", 0, "minimum required context length in tokens (0 = all lanes)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *model == "" && fs.NArg() > 0 {
		*model = fs.Arg(0)
	}
	if *model == "" {
		return fmt.Errorf("usage: tarmac budget --model <id> [--priority agent|batch|interactive] [--min-context N]")
	}
	c, err := newCLIClient(*u, *kf)
	if err != nil {
		return err
	}
	var rep scheduler.BudgetReport
	q := fmt.Sprintf("/v1/tarmac/budget?model=%s&priority=%s", url.QueryEscape(*model), url.QueryEscape(*prio))
	if *minCtx > 0 {
		q += fmt.Sprintf("&min_context=%d", *minCtx)
	}
	if err := c.doJSON(http.MethodGet, q, nil, &rep); err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(rep)
}

func runPin(args []string, unpin bool) error {
	name := "pin"
	if unpin {
		name = "unpin"
	}
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	u := fs.String("url", "", "coordinator URL")
	kf := fs.String("key-file", "", "API key file")
	if err := fs.Parse(args); err != nil {
		return err
	}
	c, err := newCLIClient(*u, *kf)
	if err != nil {
		return err
	}
	if unpin {
		if fs.NArg() < 1 {
			return fmt.Errorf("usage: tarmac unpin <model>")
		}
		return c.doJSON(http.MethodDelete, "/v1/tarmac/pins/"+url.PathEscape(fs.Arg(0)), nil, nil)
	}
	if fs.NArg() < 2 {
		return fmt.Errorf("usage: tarmac pin <model> <recipe|@node|recipe@node>")
	}
	node, recipe, err := envelope.ParsePin(fs.Arg(1))
	if err != nil {
		return err
	}
	return c.doJSON(http.MethodPost, "/v1/tarmac/pins", map[string]string{
		"model":  fs.Arg(0),
		"node":   node,
		"recipe": recipe,
	}, nil)
}

func runDrain(args []string, undrain bool) error {
	name := "drain"
	action := "drain"
	if undrain {
		name = "undrain"
		action = "undrain"
	}
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	u := fs.String("url", "", "coordinator URL")
	kf := fs.String("key-file", "", "API key file")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() < 1 {
		return fmt.Errorf("usage: tarmac %s <node-id>", name)
	}
	c, err := newCLIClient(*u, *kf)
	if err != nil {
		return err
	}
	return c.doJSON(http.MethodPost, fmt.Sprintf("/v1/tarmac/nodes/%s/%s", url.PathEscape(fs.Arg(0)), action), nil, nil)
}

func runReload(args []string) error {
	fs := flag.NewFlagSet("reload", flag.ContinueOnError)
	u := fs.String("url", "", "coordinator URL")
	kf := fs.String("key-file", "", "API key file")
	if err := fs.Parse(args); err != nil {
		return err
	}
	c, err := newCLIClient(*u, *kf)
	if err != nil {
		return err
	}
	return c.doJSON(http.MethodPost, "/v1/tarmac/reload", nil, nil)
}

// runEnv outputs shell environment exports for coding agents
// (e.g., `eval "$(tarmac env claude --config ... --model qwen4)"` or
// `eval "$(tarmac env claude --url http://coordinator:8092 --model qwen4)"`)
// derived from the logical model's guaranteed envelope and optional client hints.
func runEnv(args []string) error {
	if len(args) < 1 || args[0] != "claude" {
		return fmt.Errorf("usage: tarmac env claude (--config <coordinator.yaml> | --url <URL>) (--model <id> | --list)")
	}
	fs := flag.NewFlagSet("env claude", flag.ContinueOnError)
	cfgPath := fs.String("config", "", "path to coordinator.yaml")
	rawURL := fs.String("url", "", "coordinator URL (queries GET /v1/tarmac/catalog when --config is omitted)")
	keyFile := fs.String("key-file", "", "API key file for --url mode (default $TARMAC_KEY_FILE)")
	model := fs.String("model", "", "logical model ID or alias")
	listOnly := fs.Bool("list", false, "print allowed model IDs one per line")
	if err := fs.Parse(args[1:]); err != nil {
		return err
	}

	var manifest export.ClaudeManifest
	if *cfgPath != "" {
		cfg, err := config.LoadCoordinatorConfigWithOptions(*cfgPath, config.LoadOptions{AllowMissingSecrets: true})
		if err != nil {
			return err
		}
		manifest = export.BuildClaudeManifest(cfg)
	} else {
		c, err := newCLIClient(*rawURL, *keyFile)
		if err != nil {
			return err
		}
		if err := c.doJSON(http.MethodGet, "/v1/tarmac/catalog", nil, &manifest); err != nil {
			return err
		}
	}

	if *listOnly {
		for _, id := range manifest.AllowedModels {
			fmt.Println(id)
		}
		return nil
	}
	if *model == "" {
		return fmt.Errorf("--model or --list is required")
	}
	entry, ok := manifest.Models[*model]
	if !ok {
		return fmt.Errorf("unknown model %q (allowed: %s)", *model, strings.Join(manifest.AllowedModels, ", "))
	}
	fmt.Print(export.FormatClaudeEnv(entry))
	return nil
}
