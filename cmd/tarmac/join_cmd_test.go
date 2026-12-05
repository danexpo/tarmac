package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/danexpo/tarmac/internal/config"
	"github.com/danexpo/tarmac/internal/discovery"
	"github.com/danexpo/tarmac/internal/types"
)

const (
	joinTestSecret = "abcdef0123456789abcdef0123456789abcdef0123456789"
	joinTestAdmin  = "test-admin-key"
)

type mockCoordinator struct {
	srv   *httptest.Server
	store *discovery.JoinStore
}

// newMockCoordinator serves the real discovery.JoinAPI handlers behind a
// bearer-token admin check, as the coordinator wires them.
func newMockCoordinator(t *testing.T) *mockCoordinator {
	t.Helper()
	store := discovery.NewJoinStore()
	api := &discovery.JoinAPI{
		Store:         store,
		ClusterSecret: func() string { return joinTestSecret + "\n" },
		RecipesHint:   "shared recipes live in git@example:recipes",
		Authorize: func(w http.ResponseWriter, r *http.Request) bool {
			if r.Header.Get("Authorization") != "Bearer "+joinTestAdmin {
				w.WriteHeader(http.StatusUnauthorized)
				w.Write([]byte(`{"error":"invalid or missing API key"}`))
				return false
			}
			return true
		},
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/tarmac/join-token", api.HandleToken)
	mux.HandleFunc("/v1/tarmac/join-token/", api.HandleToken)
	mux.HandleFunc("/v1/tarmac/join", api.HandleJoin)
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return &mockCoordinator{srv: srv, store: store}
}

func (m *mockCoordinator) mint(t *testing.T, uses int) string {
	t.Helper()
	tok, err := m.store.Mint(time.Minute, uses)
	if err != nil {
		t.Fatal(err)
	}
	return tok.Token
}

func noDiscover(t *testing.T) discoverFunc {
	return func(context.Context, discovery.Options) ([]discovery.Peer, error) {
		t.Error("discovery must not run when --coordinator is given")
		return nil, nil
	}
}

func tokenOpts(dir, token, coord string) joinOptions {
	return joinOptions{Token: token, Coordinator: coord, Dir: dir, Node: "gpu-box",
		DiscoveryAddr: discovery.DefaultAddr, DiscoverTimeout: time.Second}
}

func TestJoinMintPrintsCommand(t *testing.T) {
	m := newMockCoordinator(t)
	keyFile := filepath.Join(t.TempDir(), "admin.key")
	os.WriteFile(keyFile, []byte(joinTestAdmin+"\n"), 0o600)
	t.Setenv("TARMAC_KEY", "")
	t.Setenv("TARMAC_KEY_FILE", "")

	var out bytes.Buffer
	opts := joinOptions{Mint: true, TTL: 90 * time.Second, Uses: 2, URL: m.srv.URL, KeyFile: keyFile}
	if err := runJoinWith(context.Background(), opts, &out, nil, noDiscover(t)); err != nil {
		t.Fatalf("mint: %v\n%s", err, out.String())
	}
	s := out.String()
	re := regexp.MustCompile(`tarmac join --token (tmj_[0-9a-f]{32}) --coordinator (http://\S+) --fingerprint ([0-9a-f]{16})`)
	mm := re.FindStringSubmatch(s)
	if mm == nil {
		t.Fatalf("no copy-paste command in output:\n%s", s)
	}
	if mm[3] != discovery.Fingerprint(joinTestSecret) {
		t.Errorf("fingerprint %s", mm[3])
	}
	port := m.srv.URL[strings.LastIndex(m.srv.URL, ":"):]
	if !strings.HasSuffix(mm[2], port) || mm[2] != joinPublicURL(m.srv.URL) {
		t.Errorf("coordinator URL in command = %q (server %s)", mm[2], m.srv.URL)
	}
	if !strings.Contains(s, "up to 2 hosts") {
		t.Errorf("uses not reported:\n%s", s)
	}
	list := m.store.List()
	if len(list) != 1 || list[0].MaxUses != 2 || list[0].ExpiresAt.Sub(list[0].CreatedAt) != 90*time.Second {
		t.Fatalf("store = %+v", list)
	}
	// The printed token really works.
	if _, err := m.store.Redeem(mm[1]); err != nil {
		t.Fatalf("printed token does not redeem: %v", err)
	}

	// Wrong admin key.
	os.WriteFile(keyFile, []byte("nope\n"), 0o600)
	err := runJoinWith(context.Background(), opts, &out, nil, noDiscover(t))
	if err == nil || !strings.Contains(err.Error(), "401") {
		t.Fatalf("bad key err = %v", err)
	}
}

func TestJoinTokenEndToEnd(t *testing.T) {
	m := newMockCoordinator(t)
	dir := filepath.Join(t.TempDir(), "agent")
	tok := m.mint(t, 1)

	var out bytes.Buffer
	opts := tokenOpts(dir, tok, m.srv.URL)
	opts.Fingerprint = discovery.Fingerprint(joinTestSecret)[:10]
	if err := runJoinWith(context.Background(), opts, &out, fakeProbe([]types.GPUState{testNvidia}, nil), noDiscover(t)); err != nil {
		t.Fatalf("join: %v\n%s", err, out.String())
	}
	s := out.String()

	keyPath := filepath.Join(dir, "secrets", "cluster.key")
	st, err := os.Stat(keyPath)
	if err != nil {
		t.Fatal(err)
	}
	if st.Mode().Perm() != 0o600 {
		t.Errorf("cluster.key perm %o, want 0600", st.Mode().Perm())
	}
	raw, _ := os.ReadFile(keyPath)
	if string(raw) != joinTestSecret+"\n" {
		t.Errorf("cluster.key = %q", raw)
	}
	assertDirPerm(t, filepath.Join(dir, "secrets"), 0o700)
	assertDirPerm(t, filepath.Join(dir, "state"), 0o700)
	matches, _ := filepath.Glob(filepath.Join(dir, "secrets", ".*tmp*"))
	if len(matches) != 0 {
		t.Errorf("temp files left behind: %v", matches)
	}

	recipes, err := config.LoadRecipesDir(filepath.Join(dir, "recipes"))
	if err != nil {
		t.Fatal(err)
	}
	r, ok := recipes[initStarterRecipe]
	if !ok || r.Requires.Backend != "cuda" || r.Requires.GPUCount != 1 {
		t.Fatalf("starter recipe = %+v", r)
	}

	for _, want := range []string{
		"tarmac agent --node gpu-box --coordinator " + m.srv.URL,
		"--cluster-key " + keyPath,
		"--recipes " + filepath.Join(dir, "recipes"),
		"profile: nvidia-cuda",
		"Tesla V100",
		"matches the expected fingerprint",
		"shared recipes live in git@example:recipes",
	} {
		if !strings.Contains(s, want) {
			t.Errorf("output missing %q:\n%s", want, s)
		}
	}
	if strings.Contains(s, joinTestSecret) {
		t.Error("output must not print the cluster secret")
	}
	if l := m.store.List(); len(l) != 1 || l[0].Uses != 1 || len(l[0].Nodes) != 1 || l[0].Nodes[0] != "gpu-box" {
		t.Errorf("store after join = %+v", l)
	}

	// Replay with the same token is rejected by the coordinator.
	opts2 := tokenOpts(filepath.Join(t.TempDir(), "again"), tok, m.srv.URL)
	err = runJoinWith(context.Background(), opts2, &out, fakeProbe(nil, nil), noDiscover(t))
	if err == nil || !strings.Contains(err.Error(), "already been used") || !strings.Contains(err.Error(), "403") {
		t.Fatalf("replay err = %v", err)
	}
	assertMissing(t, filepath.Join(opts2.Dir, "secrets", "cluster.key"))
}

func TestJoinRefusesOverwriteWithoutForce(t *testing.T) {
	m := newMockCoordinator(t)
	dir := t.TempDir()
	os.MkdirAll(filepath.Join(dir, "secrets"), 0o700)
	keyPath := filepath.Join(dir, "secrets", "cluster.key")
	os.WriteFile(keyPath, []byte("old-key\n"), 0o600)
	tok := m.mint(t, 1)

	var out bytes.Buffer
	err := runJoinWith(context.Background(), tokenOpts(dir, tok, m.srv.URL), &out, fakeProbe(nil, nil), noDiscover(t))
	if err == nil || !strings.Contains(err.Error(), "--force") || !strings.Contains(err.Error(), "not used") {
		t.Fatalf("err = %v", err)
	}
	if raw, _ := os.ReadFile(keyPath); string(raw) != "old-key\n" {
		t.Fatalf("key clobbered: %q", raw)
	}
	if l := m.store.List(); l[0].Uses != 0 {
		t.Fatal("token was spent although nothing was written")
	}

	opts := tokenOpts(dir, tok, m.srv.URL)
	opts.Force = true
	if err := runJoinWith(context.Background(), opts, &out, fakeProbe([]types.GPUState{testAMD}, nil), noDiscover(t)); err != nil {
		t.Fatalf("--force: %v", err)
	}
	if raw, _ := os.ReadFile(keyPath); string(raw) != joinTestSecret+"\n" {
		t.Fatalf("key not replaced: %q", raw)
	}
	recipes, err := config.LoadRecipesDir(filepath.Join(dir, "recipes"))
	if err != nil || recipes[initStarterRecipe].Requires.Backend != "rocm" {
		t.Fatalf("recipe after --force: %v %+v", err, recipes)
	}
}

func TestJoinAutoDiscoversCoordinator(t *testing.T) {
	m := newMockCoordinator(t)
	adv, err := discovery.NewAdvertiser(discovery.AdvertiserConfig{
		Options:  discovery.Options{Addr: "127.0.0.1:0"},
		Interval: -1,
		Secret:   joinTestSecret,
		Info: func() discovery.Announcement {
			return discovery.Announcement{URL: m.srv.URL, NodeCount: 2, Version: "test"}
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := adv.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer adv.Close()

	dir := filepath.Join(t.TempDir(), "agent")
	opts := tokenOpts(dir, m.mint(t, 1), "")
	opts.DiscoveryAddr = adv.Addr().String()
	opts.DiscoverTimeout = time.Second
	var out bytes.Buffer
	if err := runJoinWith(context.Background(), opts, &out, fakeProbe(nil, nil), discovery.Discover); err != nil {
		t.Fatalf("join via discovery: %v\n%s", err, out.String())
	}
	s := out.String()
	if !strings.Contains(s, "Found "+m.srv.URL) || !strings.Contains(s, "--coordinator "+m.srv.URL) ||
		!strings.Contains(s, "profile: cpu") || !strings.Contains(s, "matches the expected fingerprint") {
		t.Fatalf("output:\n%s", s)
	}
	if raw, _ := os.ReadFile(filepath.Join(dir, "secrets", "cluster.key")); string(raw) != joinTestSecret+"\n" {
		t.Fatalf("cluster.key = %q", raw)
	}
}

func TestJoinDiscoveryOutcomes(t *testing.T) {
	m := newMockCoordinator(t)
	peer := func(u, fp string) discovery.Peer {
		return discovery.Peer{Announcement: discovery.Announcement{Service: discovery.ServiceCoordinator, URL: u, Fingerprint: fp}}
	}
	fake := func(p ...discovery.Peer) discoverFunc {
		return func(context.Context, discovery.Options) ([]discovery.Peer, error) { return p, nil }
	}
	tok := m.mint(t, 1)
	var out bytes.Buffer

	err := runJoinWith(context.Background(), tokenOpts(t.TempDir(), tok, ""), &out, nil, fake())
	if err == nil || !strings.Contains(err.Error(), "no Tarmac coordinator") || !strings.Contains(err.Error(), "--coordinator") {
		t.Fatalf("none: %v", err)
	}
	err = runJoinWith(context.Background(), tokenOpts(t.TempDir(), tok, ""), &out, nil,
		fake(peer("http://10.0.0.1:8092", "aaaaaaaaaaaaaaaa"), peer("http://10.0.0.2:8092", "bbbbbbbbbbbbbbbb")))
	if err == nil || !strings.Contains(err.Error(), "found 2 coordinators") || !strings.Contains(err.Error(), "10.0.0.2") {
		t.Fatalf("ambiguous: %v", err)
	}
	if m.store.List()[0].Uses != 0 {
		t.Fatal("token spent by a failed discovery")
	}

	// A discovered peer advertising another fingerprint than the key it hands
	// out (impersonation, or a stale beacon) is refused and nothing is written.
	dir := t.TempDir()
	err = runJoinWith(context.Background(), tokenOpts(dir, tok, ""), &out, nil, fake(peer(m.srv.URL, "deadbeefdeadbeef")))
	if err == nil || !strings.Contains(err.Error(), "refusing to write") {
		t.Fatalf("fingerprint mismatch: %v", err)
	}
	assertMissing(t, filepath.Join(dir, "secrets", "cluster.key"))

	// Same with an explicit --fingerprint and --coordinator.
	opts := tokenOpts(t.TempDir(), m.mint(t, 1), m.srv.URL)
	opts.Fingerprint = "0123456789abcdef"
	if err := runJoinWith(context.Background(), opts, &out, nil, noDiscover(t)); err == nil || !strings.Contains(err.Error(), "refusing to write") {
		t.Fatalf("--fingerprint mismatch: %v", err)
	}

	// Discovery errors surface with a hint.
	failing := func(context.Context, discovery.Options) ([]discovery.Peer, error) { return nil, errors.New("boom") }
	if err := runJoinWith(context.Background(), tokenOpts(t.TempDir(), tok, ""), &out, nil, failing); err == nil || !strings.Contains(err.Error(), "--coordinator") {
		t.Fatalf("discovery error: %v", err)
	}
}

func TestJoinFlagValidation(t *testing.T) {
	valid := "tmj_" + strings.Repeat("a", 32)
	for _, tc := range []struct {
		args []string
		want string
	}{
		{nil, "missing mode"},
		{[]string{"--mint", "--token", valid}, "not both"},
		{[]string{"--token", "tmj_short"}, "malformed"},
		{[]string{"--token", valid, "--node", "Bad Node"}, "--node"},
		{[]string{"--token", valid, "--coordinator", "ftp://x"}, "--coordinator"},
		{[]string{"--token", valid, "--fingerprint", "xyz"}, "--fingerprint"},
		{[]string{"--mint", "--ttl", "48h"}, "--ttl"},
		{[]string{"--mint", "--uses", "0"}, "--uses"},
		{[]string{"--token", valid, "extra"}, "unexpected argument"},
	} {
		_, err := parseJoinFlags(tc.args)
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("parseJoinFlags(%q) err = %v, want %q", tc.args, err, tc.want)
		}
	}
	o, err := parseJoinFlags([]string{"--token", valid, "--coordinator", "http://box:8092/", "--fingerprint", "ABCDEF0123"})
	if err != nil || o.Coordinator != "http://box:8092" || o.Fingerprint != "abcdef0123" || o.Node == "" || o.Dir != joinDefaultDir {
		t.Fatalf("parsed = %+v err = %v", o, err)
	}
	o, err = parseJoinFlags([]string{"--mint"})
	if err != nil || o.TTL != 10*time.Minute || o.Uses != 1 {
		t.Fatalf("mint defaults = %+v err = %v", o, err)
	}
}

func TestJoinRejectsOldCoordinator(t *testing.T) {
	srv := httptest.NewServer(http.NotFoundHandler())
	defer srv.Close()
	var out bytes.Buffer
	err := runJoinWith(context.Background(), tokenOpts(t.TempDir(), "tmj_"+strings.Repeat("b", 32), srv.URL), &out, nil, noDiscover(t))
	if err == nil || !strings.Contains(err.Error(), "v0.3.0") {
		t.Fatalf("err = %v", err)
	}
}

func TestDiscoverCommandOutput(t *testing.T) {
	peers := []discovery.Peer{{Announcement: discovery.Announcement{
		Service: discovery.ServiceCoordinator, Version: "0.3.0", URL: "http://10.0.0.5:8092",
		StatsURL: "http://10.0.0.5:8099/", NodeCount: 3, Fingerprint: "0123456789abcdef"}}}
	var gotOpts discovery.Options
	fake := func(_ context.Context, o discovery.Options) ([]discovery.Peer, error) { gotOpts = o; return peers, nil }

	var out bytes.Buffer
	o := discoverOptions{Timeout: 2 * time.Second, Addr: "239.255.80.92:9999", Fingerprint: "01234567", First: true}
	if err := runDiscoverWith(context.Background(), o, &out, fake); err != nil {
		t.Fatal(err)
	}
	if gotOpts.Addr != o.Addr || gotOpts.Timeout != o.Timeout || !gotOpts.FirstMatch || gotOpts.Fingerprint != "01234567" {
		t.Errorf("options passed = %+v", gotOpts)
	}
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != 2 || !strings.HasPrefix(lines[0], "URL") || !strings.Contains(lines[0], "DASHBOARD") ||
		!strings.Contains(lines[0], "FINGERPRINT") || !strings.Contains(lines[0], "NODES") ||
		!strings.Contains(lines[1], "http://10.0.0.5:8092") || !strings.Contains(lines[1], "0123456789abcdef") {
		t.Fatalf("table:\n%s", out.String())
	}

	out.Reset()
	o.JSON = true
	if err := runDiscoverWith(context.Background(), o, &out, fake); err != nil {
		t.Fatal(err)
	}
	var decoded []map[string]any
	if err := json.Unmarshal(out.Bytes(), &decoded); err != nil || len(decoded) != 1 || decoded[0]["url"] != "http://10.0.0.5:8092" || decoded[0]["node_count"] != float64(3) {
		t.Fatalf("json = %s err=%v", out.String(), err)
	}

	none := func(context.Context, discovery.Options) ([]discovery.Peer, error) { return nil, nil }
	out.Reset()
	if err := runDiscoverWith(context.Background(), o, &out, none); err != nil || strings.TrimSpace(out.String()) != "[]" {
		t.Fatalf("empty json = %q err=%v", out.String(), err)
	}
	out.Reset()
	o.JSON = false
	if err := runDiscoverWith(context.Background(), o, &out, none); err != nil || !strings.Contains(out.String(), "UDP 9999") {
		t.Fatalf("empty table = %q err=%v", out.String(), err)
	}
}

func TestDiscoverCommandLoopback(t *testing.T) {
	adv, err := discovery.NewAdvertiser(discovery.AdvertiserConfig{
		Options: discovery.Options{Addr: "127.0.0.1:0"}, Interval: -1, Secret: joinTestSecret,
		Info: func() discovery.Announcement {
			return discovery.Announcement{URL: "http://0.0.0.0:8092", StatsURL: "http://0.0.0.0:8099/", NodeCount: 1}
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := adv.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	defer adv.Close()
	var out bytes.Buffer
	o := discoverOptions{Timeout: 2 * time.Second, Addr: adv.Addr().String(), First: true}
	if err := runDiscoverWith(context.Background(), o, &out, discovery.Discover); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out.String(), "http://127.0.0.1:8092") || !strings.Contains(out.String(), discovery.Fingerprint(joinTestSecret)) {
		t.Fatalf("output:\n%s", out.String())
	}
}
