package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/danexpo/tarmac/internal/config"
	"github.com/danexpo/tarmac/internal/discovery"
	"github.com/danexpo/tarmac/internal/hwprobe"
	"github.com/danexpo/tarmac/internal/types"
)

const (
	joinDefaultDir     = "./tarmac-agent"
	joinHTTPTimeout    = 15 * time.Second
	joinMaxSecretLen   = 4096
	joinMaxRespBytes   = 64 << 10
	joinAgentListen    = "0.0.0.0:8190"
	joinAgentDataPort  = "8190"
	joinTokenPath      = "/v1/tarmac/join-token"
	joinRedeemPath     = "/v1/tarmac/join"
	discoverDefaultOut = "No Tarmac coordinators answered"
)

// discoverFunc is discovery.Discover; tests may swap in a fake.
type discoverFunc func(ctx context.Context, opts discovery.Options) ([]discovery.Peer, error)

// joinOptions is the parsed `tarmac join` command line.
type joinOptions struct {
	// --mint mode (run where an admin key is available).
	Mint    bool
	TTL     time.Duration
	Uses    int
	URL     string
	KeyFile string

	// --token mode (run on the new GPU host).
	Token           string
	Coordinator     string
	Dir             string
	Node            string
	Fingerprint     string
	Force           bool
	DiscoveryAddr   string
	DiscoverTimeout time.Duration
}

// --- tarmac discover -------------------------------------------------------------

type discoverOptions struct {
	Timeout     time.Duration
	Addr        string
	Fingerprint string
	First       bool
	JSON        bool
}

func runDiscover(args []string) error {
	fs := flag.NewFlagSet("discover", flag.ContinueOnError)
	timeout := fs.Duration("timeout", discovery.DefaultTimeout, "how long to listen for coordinators")
	addr := fs.String("addr", discovery.DefaultAddr, "discovery multicast group:port (or a unicast host:port)")
	fp := fs.String("fingerprint", "", "only show coordinators whose cluster-key fingerprint starts with this")
	first := fs.Bool("first", false, "stop at the first coordinator that answers")
	asJSON := fs.Bool("json", false, "output JSON")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() > 0 {
		return fmt.Errorf("unexpected argument %q", fs.Arg(0))
	}
	return runDiscoverWith(context.Background(), discoverOptions{
		Timeout: *timeout, Addr: *addr, Fingerprint: *fp, First: *first, JSON: *asJSON,
	}, os.Stdout, discovery.Discover)
}

func runDiscoverWith(ctx context.Context, o discoverOptions, out io.Writer, disc discoverFunc) error {
	peers, err := disc(ctx, discovery.Options{Addr: o.Addr, Timeout: o.Timeout, Fingerprint: o.Fingerprint, FirstMatch: o.First})
	if err != nil {
		return err
	}
	if o.JSON {
		if peers == nil {
			peers = []discovery.Peer{}
		}
		enc := json.NewEncoder(out)
		enc.SetIndent("", "  ")
		return enc.Encode(peers)
	}
	if len(peers) == 0 {
		fmt.Fprintf(out, "%s within %s on %s.\n", discoverDefaultOut, o.Timeout, orDefault(o.Addr, discovery.DefaultAddr))
		fmt.Fprintln(out, "  Is LAN discovery enabled on the coordinator, and is UDP "+discoveryPort(o.Addr)+" allowed by both hosts' firewalls?")
		fmt.Fprintln(out, "  You can always skip discovery: tarmac join --token <tok> --coordinator http://<host>:8092")
		return nil
	}
	tw := tabwriter.NewWriter(out, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "URL\tDASHBOARD\tFINGERPRINT\tNODES\tVERSION")
	for _, p := range peers {
		fmt.Fprintf(tw, "%s\t%s\t%s\t%d\t%s\n", p.URL, orDefault(p.StatsURL, "-"), orDefault(p.Fingerprint, "-"), p.NodeCount, orDefault(p.Version, "-"))
	}
	return tw.Flush()
}

func orDefault(s, def string) string {
	if strings.TrimSpace(s) == "" {
		return def
	}
	return s
}

func discoveryPort(addr string) string {
	if _, port, err := net.SplitHostPort(orDefault(addr, discovery.DefaultAddr)); err == nil {
		return port
	}
	return "8093"
}

// --- tarmac join -------------------------------------------------------------------

func runJoin(args []string) error {
	opts, err := parseJoinFlags(args)
	if err != nil {
		return err
	}
	probe := func(ctx context.Context) ([]types.GPUState, error) {
		return hwprobe.ProbeAllGPUs(ctx, hwprobe.ProbeConfig{})
	}
	return runJoinWith(context.Background(), opts, os.Stdout, probe, discovery.Discover)
}

func parseJoinFlags(args []string) (joinOptions, error) {
	fs := flag.NewFlagSet("join", flag.ContinueOnError)
	var o joinOptions
	fs.BoolVar(&o.Mint, "mint", false, "mint a one-time join token on the coordinator (needs an admin key)")
	fs.DurationVar(&o.TTL, "ttl", discovery.DefaultJoinTTL, "--mint: token lifetime (max 24h)")
	fs.IntVar(&o.Uses, "uses", discovery.DefaultMaxUses, "--mint: how many hosts may join with the token")
	fs.StringVar(&o.URL, "url", "", "--mint: coordinator URL (default $TARMAC_URL or http://127.0.0.1:8092)")
	fs.StringVar(&o.KeyFile, "key-file", "", "--mint: admin API key file (default $TARMAC_KEY_FILE)")

	fs.StringVar(&o.Token, "token", "", "join token (tmj_...) from `tarmac join --mint`")
	fs.StringVar(&o.Coordinator, "coordinator", "", "coordinator URL (default: auto-discover on the LAN)")
	fs.StringVar(&o.Dir, "dir", joinDefaultDir, "directory to write the agent config into")
	fs.StringVar(&o.Node, "node", "", "node ID for this machine (default: sanitized hostname)")
	fs.StringVar(&o.Fingerprint, "fingerprint", "", "expected cluster-key fingerprint (printed by --mint); refuses any other coordinator")
	fs.BoolVar(&o.Force, "force", false, "overwrite an existing cluster.key and starter recipe in --dir")
	fs.StringVar(&o.DiscoveryAddr, "discovery-addr", discovery.DefaultAddr, "LAN discovery multicast group:port (or unicast host:port)")
	fs.DurationVar(&o.DiscoverTimeout, "discover-timeout", discovery.DefaultTimeout, "how long to search the LAN when --coordinator is omitted")
	if err := fs.Parse(args); err != nil {
		return joinOptions{}, err
	}
	if fs.NArg() > 0 {
		return joinOptions{}, fmt.Errorf("unexpected argument %q", fs.Arg(0))
	}
	if err := o.validate(); err != nil {
		return joinOptions{}, err
	}
	return o, nil
}

func (o *joinOptions) validate() error {
	o.Token = strings.TrimSpace(o.Token)
	o.Coordinator = strings.TrimRight(strings.TrimSpace(o.Coordinator), "/")
	o.Fingerprint = strings.ToLower(strings.TrimSpace(o.Fingerprint))
	switch {
	case o.Mint && o.Token != "":
		return errors.New("use either --mint (on the coordinator side) or --token (on the new host), not both")
	case !o.Mint && o.Token == "":
		return errors.New("missing mode: run `tarmac join --mint` where you have the admin key, " +
			"then `tarmac join --token <tmj_...>` on the new GPU host")
	}
	if o.Mint {
		if o.TTL <= 0 || o.TTL > discovery.MaxJoinTTL {
			return fmt.Errorf("--ttl %s is out of range (1s..%s)", o.TTL, discovery.MaxJoinTTL)
		}
		if o.Uses < 1 || o.Uses > discovery.MaxJoinUses {
			return fmt.Errorf("--uses %d is out of range (1..%d)", o.Uses, discovery.MaxJoinUses)
		}
		return nil
	}
	if !discovery.ValidToken(o.Token) {
		return fmt.Errorf("--token %q is malformed (want tmj_ followed by 32 lowercase hex characters)", o.Token)
	}
	if strings.TrimSpace(o.Dir) == "" {
		return errors.New("--dir must not be empty")
	}
	if o.Node == "" {
		h, _ := os.Hostname()
		o.Node = sanitizeNodeID(h)
	} else if s := sanitizeNodeID(o.Node); s != o.Node || !discovery.ValidNodeID(o.Node) {
		return fmt.Errorf("--node %q is invalid: use lowercase letters, digits, '.', '_' or '-' (e.g. %q)", o.Node, s)
	}
	if o.Coordinator != "" {
		if err := checkHTTPURL(o.Coordinator); err != nil {
			return fmt.Errorf("--coordinator: %w", err)
		}
	}
	if o.Fingerprint != "" && (len(o.Fingerprint) < 8 || strings.Trim(o.Fingerprint, "0123456789abcdef") != "") {
		return fmt.Errorf("--fingerprint %q is invalid (want at least 8 hex characters)", o.Fingerprint)
	}
	if o.DiscoverTimeout <= 0 {
		o.DiscoverTimeout = discovery.DefaultTimeout
	}
	return nil
}

func checkHTTPURL(raw string) error {
	u, err := url.Parse(raw)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return fmt.Errorf("%q is not a valid URL (want e.g. http://coordinator-host:8092)", raw)
	}
	return nil
}

func runJoinWith(ctx context.Context, o joinOptions, out io.Writer, probe gpuProber, disc discoverFunc) error {
	if err := o.validate(); err != nil {
		return err
	}
	if o.Mint {
		return runJoinMint(o, out)
	}
	return runJoinToken(ctx, o, out, probe, disc)
}

// --- --mint ------------------------------------------------------------------------

func runJoinMint(o joinOptions, out io.Writer) error {
	c, err := newCLIClient(o.URL, o.KeyFile)
	if err != nil {
		return err
	}
	var resp discovery.MintResponse
	req := discovery.MintRequest{TTLSeconds: int((o.TTL + time.Second - 1) / time.Second), MaxUses: o.Uses}
	if err := c.doJSON(http.MethodPost, joinTokenPath, req, &resp); err != nil {
		return fmt.Errorf("mint join token at %s: %w", c.baseURL, err)
	}
	if !discovery.ValidToken(resp.Token) {
		return fmt.Errorf("coordinator returned a malformed join token")
	}
	coord := joinPublicURL(orDefault(resp.CoordinatorURL, c.baseURL))

	uses := "single use"
	if resp.MaxUses > 1 {
		uses = fmt.Sprintf("up to %d hosts", resp.MaxUses)
	}
	fmt.Fprintf(out, "Join token minted (id %s, %s, expires %s, in %s)\n\n",
		resp.ID, uses, resp.ExpiresAt.Local().Format("15:04:05"), time.Until(resp.ExpiresAt).Round(time.Second))
	fmt.Fprintln(out, "On the new GPU host, run:")
	fmt.Fprintln(out)
	cmd := fmt.Sprintf("  tarmac join --token %s --coordinator %s", resp.Token, coord)
	if resp.Fingerprint != "" {
		cmd += " --fingerprint " + resp.Fingerprint
	}
	fmt.Fprintln(out, cmd)
	fmt.Fprintln(out)
	fmt.Fprintln(out, "Omit --coordinator to find the coordinator on the LAN automatically.")
	if resp.Fingerprint != "" {
		fmt.Fprintf(out, "Cluster key fingerprint: %s (the new host refuses any coordinator that does not match)\n", resp.Fingerprint)
	}
	fmt.Fprintf(out, "Revoke early with: curl -X DELETE -H \"Authorization: Bearer $(cat <admin.key>)\" %s%s/%s\n", c.baseURL, joinTokenPath, resp.ID)
	return nil
}

// joinPublicURL swaps a loopback or unspecified host (the admin minting on the
// coordinator itself) for this machine's hostname, so the printed command works
// when pasted on another host.
func joinPublicURL(raw string) string {
	u, err := url.Parse(raw)
	if err != nil || u.Hostname() == "" {
		return raw
	}
	h := u.Hostname()
	ip := net.ParseIP(h)
	if h != "localhost" && (ip == nil || !(ip.IsLoopback() || ip.IsUnspecified())) {
		return strings.TrimRight(raw, "/")
	}
	name, err := os.Hostname()
	if err != nil || strings.TrimSpace(name) == "" {
		return strings.TrimRight(raw, "/")
	}
	if p := u.Port(); p != "" {
		u.Host = net.JoinHostPort(strings.TrimSpace(name), p)
	} else {
		u.Host = strings.TrimSpace(name)
	}
	return strings.TrimRight(u.String(), "/")
}

// --- --token -----------------------------------------------------------------------

func joinPlannedFiles() []string {
	return []string{
		filepath.Join("secrets", "cluster.key"),
		filepath.Join("recipes", initStarterRecipe+".yaml"),
	}
}

func runJoinToken(ctx context.Context, o joinOptions, out io.Writer, probe gpuProber, disc discoverFunc) error {
	absDir, err := filepath.Abs(o.Dir)
	if err != nil {
		return fmt.Errorf("resolve --dir: %w", err)
	}

	// 1. Refuse to clobber before spending the single-use token.
	if !o.Force {
		var existing []string
		for _, rel := range joinPlannedFiles() {
			if _, err := os.Lstat(filepath.Join(absDir, rel)); err == nil {
				existing = append(existing, rel)
			} else if !errors.Is(err, os.ErrNotExist) {
				return fmt.Errorf("check %s: %w", filepath.Join(absDir, rel), err)
			}
		}
		if len(existing) > 0 {
			return fmt.Errorf("refusing to overwrite existing files in %s: %s\n"+
				"  Re-run with --force to replace them, or pick a fresh directory with --dir <path>.\n"+
				"  (The join token was not used.)", absDir, strings.Join(existing, ", "))
		}
	}

	fmt.Fprintf(out, "tarmac join — GPU agent node %q into %s\n\n", o.Node, absDir)

	// 1b. Prepare target directories BEFORE spending the single-use join token so a
	// permission or read-only filesystem error never burns the token.
	if err := os.MkdirAll(absDir, 0o755); err != nil {
		return fmt.Errorf("create %s: %w (the join token was not used)", absDir, err)
	}
	for _, d := range []string{"secrets", "state"} {
		p := filepath.Join(absDir, d)
		if err := os.MkdirAll(p, 0o700); err != nil {
			return fmt.Errorf("create %s: %w (the join token was not used)", p, err)
		}
		if err := os.Chmod(p, 0o700); err != nil {
			return fmt.Errorf("chmod %s: %w (the join token was not used)", p, err)
		}
	}
	if err := os.MkdirAll(filepath.Join(absDir, "recipes"), 0o755); err != nil {
		return fmt.Errorf("create recipes dir: %w (the join token was not used)", err)
	}

	// 2. Find the coordinator.
	coord, wantFP := o.Coordinator, o.Fingerprint
	if coord == "" {
		peer, err := joinDiscover(ctx, o, out, disc)
		if err != nil {
			return err
		}
		coord = strings.TrimRight(peer.URL, "/")
		if wantFP == "" {
			wantFP = peer.Fingerprint
		}
		if strings.HasPrefix(coord, "http://") {
			fmt.Fprintf(out, "note: discovered %s over plain HTTP — pass --coordinator https://... on untrusted networks\n", coord)
		}
	}

	// 3. Redeem the token.
	resp, err := redeemJoinToken(ctx, coord, o.Token, o.Node)
	if err != nil {
		return err
	}
	secret := strings.TrimSpace(resp.ClusterSecret)
	if secret == "" || len(secret) > joinMaxSecretLen || strings.ContainsAny(secret, " \t\r\n") {
		return fmt.Errorf("coordinator %s returned an unusable cluster secret", coord)
	}
	gotFP := discovery.Fingerprint(secret)
	if wantFP != "" && !discovery.FingerprintMatches(wantFP, gotFP) {
		return fmt.Errorf("coordinator %s returned a cluster key with fingerprint %s, expected %s: refusing to write it "+
			"(wrong coordinator, or something is impersonating it)", coord, gotFP, wantFP)
	}
	agentCoord := coord
	if resp.CoordinatorURL != "" && checkHTTPURL(resp.CoordinatorURL) == nil {
		agentCoord = strings.TrimRight(resp.CoordinatorURL, "/")
	}
	verified := "unverified: pass --fingerprint to pin it"
	if wantFP != "" {
		verified = "matches the expected fingerprint"
	}
	fmt.Fprintf(out, "Joined %s: received cluster key %s (%s)\n\n", coord, gotFP, verified)

	// 4. Hardware -> starter recipe.
	var gpus []types.GPUState
	if probe != nil {
		pctx, cancel := context.WithTimeout(ctx, initProbeTimeout)
		g, perr := probe(pctx)
		cancel()
		gpus = g
		printDetectedHardware(out, gpus, perr)
	}
	profile, recipe := starterRecipe(gpus)

	// 5. Write the key and recipe atomically (directories were verified before redeeming the token).
	keyPath := filepath.Join(absDir, "secrets", "cluster.key")
	if err := writeFileAtomic(keyPath, []byte(secret+"\n"), 0o600); err != nil {
		return err
	}
	recipePath := filepath.Join(absDir, "recipes", initStarterRecipe+".yaml")
	if err := writeFileAtomic(recipePath, recipe, 0o644); err != nil {
		return err
	}

	// 6. Validate exactly as `tarmac agent` will load it.
	recipes, err := config.LoadRecipesDir(filepath.Join(absDir, "recipes"))
	if err != nil {
		return fmt.Errorf("generated recipes failed validation (please report this bug): %w", err)
	}
	if _, ok := recipes[initStarterRecipe]; !ok {
		return fmt.Errorf("recipe %q missing after write (please report this bug)", initStarterRecipe)
	}

	// 7. Next steps.
	p := func(rel string) string { return filepath.Join(absDir, rel) }
	fmt.Fprintf(out, "Created in %s\n", absDir)
	fmt.Fprintf(out, "  %s  (0600)\n", filepath.Join("secrets", "cluster.key"))
	fmt.Fprintf(out, "  %s  (profile: %s, %d recipe(s) validated)\n", filepath.Join("recipes", initStarterRecipe+".yaml"), profile, len(recipes))
	fmt.Fprintln(out, "  secrets/ state/  (0700)")
	fmt.Fprintln(out)
	if hint := strings.TrimSpace(resp.RecipesHint); hint != "" {
		fmt.Fprintf(out, "Recipes hint from the coordinator: %s\n\n", oneLine(hint))
	}
	fmt.Fprintln(out, "Next steps")
	fmt.Fprintf(out, "  1. Edit %s: set the real llama-server and .gguf paths.\n", recipePath)
	dataHost := outboundIPForURL(agentCoord)
	if dataHost == "" {
		dataHost = advertisedHost(o.Node)
	}
	fmt.Fprintf(out, "  2. Start the agent:\n       tarmac agent --node %s --coordinator %s \\\n"+
		"         --cluster-key %s --recipes %s \\\n"+
		"         --listen %s --data-addr http://%s \\\n"+
		"         --state %s\n",
		o.Node, agentCoord, shellQuote(keyPath), shellQuote(p("recipes")),
		joinAgentListen, net.JoinHostPort(dataHost, joinAgentDataPort),
		shellQuote(p(filepath.Join("state", "agent-"+o.Node+".json"))))
	fmt.Fprintf(out, "  3. Dashboard (on the coordinator): %s\n", dashboardURL(agentCoord))
	return nil
}

func joinDiscover(ctx context.Context, o joinOptions, out io.Writer, disc discoverFunc) (discovery.Peer, error) {
	fmt.Fprintf(out, "Searching the LAN for a Tarmac coordinator (%s, up to %s)...\n", o.DiscoveryAddr, o.DiscoverTimeout)
	peers, err := disc(ctx, discovery.Options{
		Addr:        o.DiscoveryAddr,
		Timeout:     o.DiscoverTimeout,
		Fingerprint: o.Fingerprint,
		FirstMatch:  o.Fingerprint != "",
	})
	if err != nil {
		return discovery.Peer{}, fmt.Errorf("LAN discovery: %w (pass --coordinator <url> to skip it)", err)
	}
	switch len(peers) {
	case 0:
		return discovery.Peer{}, fmt.Errorf("no Tarmac coordinator answered on %s within %s.\n"+
			"  Pass --coordinator http://<host>:8092, or allow UDP %s through both firewalls and make sure the coordinator advertises itself.\n"+
			"  (The join token was not used.)", o.DiscoveryAddr, o.DiscoverTimeout, discoveryPort(o.DiscoveryAddr))
	case 1:
		fmt.Fprintf(out, "Found %s (fingerprint %s, %d node(s))\n\n", peers[0].URL, orDefault(peers[0].Fingerprint, "-"), peers[0].NodeCount)
		return peers[0], nil
	}
	var b strings.Builder
	for _, p := range peers {
		fmt.Fprintf(&b, "\n    %s  fingerprint %s", p.URL, orDefault(p.Fingerprint, "-"))
	}
	return discovery.Peer{}, fmt.Errorf("found %d coordinators on the LAN; pick one with --coordinator <url> or --fingerprint <fp>:%s\n"+
		"  (The join token was not used.)", len(peers), b.String())
}

func redeemJoinToken(ctx context.Context, coord, token, node string) (discovery.RedeemResponse, error) {
	var resp discovery.RedeemResponse
	body, _ := json.Marshal(discovery.RedeemRequest{Token: token, NodeID: node})
	rctx, cancel := context.WithTimeout(ctx, joinHTTPTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(rctx, http.MethodPost, coord+joinRedeemPath, bytes.NewReader(body))
	if err != nil {
		return resp, err
	}
	req.Header.Set("Content-Type", "application/json")
	hr, err := http.DefaultClient.Do(req)
	if err != nil {
		return resp, fmt.Errorf("contact coordinator %s: %w", coord, err)
	}
	defer hr.Body.Close()
	data, err := io.ReadAll(io.LimitReader(hr.Body, joinMaxRespBytes))
	if err != nil {
		return resp, fmt.Errorf("read join response: %w", err)
	}
	if hr.StatusCode != http.StatusOK {
		var e discovery.ErrorResponse
		msg := strings.TrimSpace(string(data))
		if json.Unmarshal(data, &e) == nil && e.Error != "" {
			msg = e.Error
		}
		if hr.StatusCode == http.StatusNotFound {
			msg += " (does this coordinator support `tarmac join`? it needs v0.3.0+)"
		}
		return resp, fmt.Errorf("join rejected by %s (HTTP %d): %s", coord, hr.StatusCode, msg)
	}
	if err := json.Unmarshal(data, &resp); err != nil {
		return resp, fmt.Errorf("decode join response: %w", err)
	}
	return resp, nil
}

// outboundIPForURL resolves the local LAN IPv4 address used to reach rawURL's
// host (via a zero-packet UDP route lookup), returning "" for loopback or
// unresolvable targets so the caller can fall back to hostname.
func outboundIPForURL(rawURL string) string {
	u, err := url.Parse(rawURL)
	if err != nil || u.Host == "" {
		return ""
	}
	host := u.Hostname()
	port := u.Port()
	if port == "" {
		port = "8092"
	}
	if ip := net.ParseIP(host); ip != nil && ip.IsLoopback() {
		return ""
	}
	conn, err := net.DialTimeout("udp4", net.JoinHostPort(host, port), 500*time.Millisecond)
	if err != nil {
		return ""
	}
	defer conn.Close()
	if la, ok := conn.LocalAddr().(*net.UDPAddr); ok && la.IP != nil && !la.IP.IsLoopback() {
		return la.IP.String()
	}
	return ""
}
