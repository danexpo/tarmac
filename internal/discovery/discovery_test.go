package discovery

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

const testSecret = "0123456789abcdef0123456789abcdef0123456789abcdef"

func startAdvertiser(t *testing.T, cfg AdvertiserConfig) *Advertiser {
	t.Helper()
	if cfg.Addr == "" {
		cfg.Addr = "127.0.0.1:0"
	}
	if cfg.Interval == 0 {
		cfg.Interval = -1
	}
	adv, err := NewAdvertiser(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := adv.Start(context.Background()); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { adv.Close() })
	return adv
}

func staticInfo(nodes int) func() Announcement {
	return func() Announcement {
		return Announcement{Version: "0.3.0-test", URL: "http://0.0.0.0:8092", StatsURL: "http://0.0.0.0:8099/", NodeCount: nodes}
	}
}

func TestDiscoverRoundTrip(t *testing.T) {
	adv := startAdvertiser(t, AdvertiserConfig{Info: staticInfo(3), Secret: testSecret})

	start := time.Now()
	peers, err := Discover(context.Background(), Options{Addr: adv.Addr().String(), Timeout: 5 * time.Second, FirstMatch: true})
	if err != nil {
		t.Fatal(err)
	}
	if time.Since(start) > 2*time.Second {
		t.Errorf("FirstMatch took %s", time.Since(start))
	}
	if len(peers) != 1 {
		t.Fatalf("peers = %+v", peers)
	}
	p := peers[0]
	if p.URL != "http://127.0.0.1:8092" || p.StatsURL != "http://127.0.0.1:8099/" {
		t.Errorf("unspecified host not rewritten: url=%q stats=%q", p.URL, p.StatsURL)
	}
	if p.Service != ServiceCoordinator || p.NodeCount != 3 || p.Version != "0.3.0-test" {
		t.Errorf("announcement = %+v", p.Announcement)
	}
	if p.Fingerprint != Fingerprint(testSecret) || len(p.Fingerprint) != FingerprintLen {
		t.Errorf("fingerprint = %q, want %q", p.Fingerprint, Fingerprint(testSecret))
	}
	if !p.Signed || !p.Verify(testSecret) || !p.Verify(testSecret+"\n") {
		t.Error("signature should verify with the cluster secret")
	}
	if p.Verify("not-the-secret") || p.Verify("") {
		t.Error("signature must not verify with a wrong secret")
	}
}

func TestDiscoverNeverSendsSecret(t *testing.T) {
	adv := startAdvertiser(t, AdvertiserConfig{Info: staticInfo(1), Secret: testSecret, AnnounceTo: nil})
	conn, err := net.ListenUDP("udp4", &net.UDPAddr{IP: net.IPv4(127, 0, 0, 1)})
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	q, _ := encodePacket(packet{Type: typeQuery, Nonce: "n1"})
	if _, err := conn.WriteToUDP(q, adv.Addr()); err != nil {
		t.Fatal(err)
	}
	conn.SetReadDeadline(time.Now().Add(3 * time.Second))
	buf := make([]byte, maxPacket)
	n, _, err := conn.ReadFromUDP(buf)
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(buf[:n], []byte(testSecret)) || bytes.Contains(buf[:n], []byte(testSecret[:16])) {
		t.Fatalf("beacon leaks the secret: %s", buf[:n])
	}
	p, ok := decodePacket(buf[:n])
	if !ok || p.Type != typeAnnounce || p.Nonce != "n1" || p.Sig == "" {
		t.Fatalf("reply = %+v ok=%v", p, ok)
	}
}

func TestDiscoverDeduplicatesAndFilters(t *testing.T) {
	var calls atomic.Int32
	adv := startAdvertiser(t, AdvertiserConfig{Secret: testSecret, Info: func() Announcement {
		n := int(calls.Add(1))
		return Announcement{URL: "http://192.0.2.10:8092", NodeCount: n}
	}})
	// No FirstMatch: Discover re-sends its query every 500 ms, so several
	// answers arrive for the same coordinator and must collapse into one peer.
	peers, err := Discover(context.Background(), Options{Addr: adv.Addr().String(), Timeout: 1300 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	if calls.Load() < 2 {
		t.Fatalf("expected several answers, advertiser answered %d times", calls.Load())
	}
	if len(peers) != 1 || peers[0].URL != "http://192.0.2.10:8092" {
		t.Fatalf("peers = %+v", peers)
	}
	if peers[0].NodeCount < 2 {
		t.Errorf("dedup should keep the freshest node count, got %d", peers[0].NodeCount)
	}

	// Fingerprint filter: a short prefix matches, another cluster's does not.
	fp := Fingerprint(testSecret)
	peers, err = Discover(context.Background(), Options{Addr: adv.Addr().String(), Timeout: 2 * time.Second, FirstMatch: true, Fingerprint: strings.ToUpper(fp[:8])})
	if err != nil || len(peers) != 1 {
		t.Fatalf("prefix filter: peers=%+v err=%v", peers, err)
	}
	peers, err = Discover(context.Background(), Options{Addr: adv.Addr().String(), Timeout: 600 * time.Millisecond, Fingerprint: "deadbeefdeadbeef"})
	if err != nil || len(peers) != 0 {
		t.Fatalf("foreign fingerprint: peers=%+v err=%v", peers, err)
	}
	// Service filter.
	peers, err = Discover(context.Background(), Options{Addr: adv.Addr().String(), Timeout: 600 * time.Millisecond, Service: "something-else"})
	if err != nil || len(peers) != 0 {
		t.Fatalf("service filter: peers=%+v err=%v", peers, err)
	}
}

func TestDiscoverContextCancel(t *testing.T) {
	// A socket that swallows queries and never answers.
	sink, err := net.ListenUDP("udp4", &net.UDPAddr{IP: net.IPv4(127, 0, 0, 1)})
	if err != nil {
		t.Fatal(err)
	}
	defer sink.Close()

	ctx, cancel := context.WithCancel(context.Background())
	time.AfterFunc(100*time.Millisecond, cancel)
	start := time.Now()
	peers, err := Discover(ctx, Options{Addr: sink.LocalAddr().String(), Timeout: 30 * time.Second})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	if len(peers) != 0 {
		t.Errorf("peers = %+v", peers)
	}
	if d := time.Since(start); d > 3*time.Second {
		t.Errorf("cancel took %s", d)
	}

	// Plain timeout is not an error.
	peers, err = Discover(context.Background(), Options{Addr: sink.LocalAddr().String(), Timeout: 200 * time.Millisecond})
	if err != nil || len(peers) != 0 {
		t.Fatalf("timeout: peers=%+v err=%v", peers, err)
	}
}

func TestDiscoverPeriodicAnnouncements(t *testing.T) {
	sink, err := net.ListenUDP("udp4", &net.UDPAddr{IP: net.IPv4(127, 0, 0, 1)})
	if err != nil {
		t.Fatal(err)
	}
	defer sink.Close()
	adv := startAdvertiser(t, AdvertiserConfig{Info: staticInfo(2), Secret: testSecret,
		Interval: 50 * time.Millisecond, AnnounceTo: []string{sink.LocalAddr().String()}})

	buf := make([]byte, maxPacket)
	sink.SetReadDeadline(time.Now().Add(3 * time.Second))
	for i := 0; i < 3; i++ {
		n, _, err := sink.ReadFromUDP(buf)
		if err != nil {
			t.Fatalf("announcement %d: %v", i, err)
		}
		p, ok := decodePacket(buf[:n])
		if !ok || p.Type != typeAnnounce || p.Ann.NodeCount != 2 || p.Ann.Fingerprint != Fingerprint(testSecret) {
			t.Fatalf("announcement %d = %+v ok=%v", i, p, ok)
		}
	}
	if err := adv.Close(); err != nil {
		t.Fatal(err)
	}
	if err := adv.Close(); err != nil { // idempotent
		t.Fatal(err)
	}
	if err := adv.Start(context.Background()); err == nil {
		t.Fatal("Start after Close should fail")
	}
}

func TestDiscoverAdvertiserStopsWithContext(t *testing.T) {
	adv, err := NewAdvertiser(AdvertiserConfig{Options: Options{Addr: "127.0.0.1:0"}, Interval: -1, Info: staticInfo(1)})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	if err := adv.Start(ctx); err != nil {
		t.Fatal(err)
	}
	addr := adv.Addr().String()
	cancel()
	done := make(chan struct{})
	go func() { adv.Close(); close(done) }()
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		t.Fatal("Close hung after ctx cancel")
	}
	peers, _ := Discover(context.Background(), Options{Addr: addr, Timeout: 300 * time.Millisecond})
	if len(peers) != 0 {
		t.Fatalf("stopped advertiser still answered: %+v", peers)
	}
}

// TestDiscoverMulticast exercises the real multicast path on an ephemeral
// port. Hosts without a multicast route (CI sandboxes) skip rather than flake.
func TestDiscoverMulticast(t *testing.T) {
	if testing.Short() {
		t.Skip("multicast test skipped in -short mode")
	}
	probe, err := net.ListenUDP("udp4", &net.UDPAddr{})
	if err != nil {
		t.Skip(err)
	}
	port := probe.LocalAddr().(*net.UDPAddr).Port
	probe.Close()
	group := net.JoinHostPort("239.255.80.92", itoa(port))

	adv, err := NewAdvertiser(AdvertiserConfig{Options: Options{Addr: group, NoBroadcast: true}, Interval: -1, Info: staticInfo(4), Secret: testSecret})
	if err != nil {
		t.Fatal(err)
	}
	if err := adv.Start(context.Background()); err != nil {
		t.Skipf("multicast unavailable: %v", err)
	}
	defer adv.Close()
	peers, err := Discover(context.Background(), Options{Addr: group, NoBroadcast: true, Timeout: 1500 * time.Millisecond, FirstMatch: true})
	if err != nil {
		t.Skipf("multicast send unavailable: %v", err)
	}
	if len(peers) == 0 {
		t.Skip("no multicast loopback on this host")
	}
	if peers[0].NodeCount != 4 || peers[0].Fingerprint != Fingerprint(testSecret) || strings.Contains(peers[0].URL, "0.0.0.0") {
		t.Fatalf("peer = %+v", peers[0])
	}
}

func itoa(n int) string { b, _ := json.Marshal(n); return string(b) }

func TestDiscoverPacketValidation(t *testing.T) {
	good, _ := encodePacket(packet{Type: typeAnnounce, Ann: &Announcement{Service: ServiceCoordinator, URL: "http://h:1"}})
	if _, ok := decodePacket(good); !ok {
		t.Fatal("valid packet rejected")
	}
	bad := [][]byte{
		nil,
		[]byte("not json"),
		[]byte(`{"proto":"other","v":1,"type":"query"}`),
		[]byte(`{"proto":"tarmac-discovery","v":0,"type":"query"}`),
		[]byte(`{"proto":"tarmac-discovery","v":1,"type":"announce"}`),
		[]byte(`{"proto":"tarmac-discovery","v":1,"type":"announce","ann":{"service":"x","url":"ftp://h"}}`),
		[]byte(`{"proto":"tarmac-discovery","v":1,"type":"announce","ann":{"service":"x","url":"http://h","node_count":-1}}`),
		[]byte(`{"proto":"tarmac-discovery","v":1,"type":"bogus"}`),
		bytes.Repeat([]byte(" "), maxPacket+1),
	}
	for i, b := range bad {
		if _, ok := decodePacket(b); ok {
			t.Errorf("case %d accepted: %q", i, b)
		}
	}
	for in, want := range map[string]string{
		"0.0.0.0:8092": "http://0.0.0.0:8092", ":8092": "http://0.0.0.0:8092",
		"10.0.0.5:8092": "http://10.0.0.5:8092", "https://x:1/": "https://x:1", "": "",
	} {
		if got := URLFromListen(in); got != want {
			t.Errorf("URLFromListen(%q) = %q, want %q", in, got, want)
		}
	}
	src := net.IPv4(10, 1, 2, 3)
	for in, want := range map[string]string{
		"http://0.0.0.0:8092":     "http://10.1.2.3:8092",
		"http://[::]:8092/x":      "http://10.1.2.3:8092/x",
		"http://box.lan:8092":     "http://box.lan:8092",
		"http://192.168.1.9:8092": "http://192.168.1.9:8092",
	} {
		if got := rewriteHost(in, src); got != want {
			t.Errorf("rewriteHost(%q) = %q, want %q", in, got, want)
		}
	}
	if !FingerprintMatches("", "abc") || FingerprintMatches("abc", "abcdef0123") || !FingerprintMatches("ABCDEF01", "abcdef0123") {
		t.Error("FingerprintMatches")
	}
}

// --- join tokens -------------------------------------------------------------

type fakeClock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *fakeClock) now() time.Time { c.mu.Lock(); defer c.mu.Unlock(); return c.t }
func (c *fakeClock) add(d time.Duration) {
	c.mu.Lock()
	c.t = c.t.Add(d)
	c.mu.Unlock()
}

func newTestStore() (*JoinStore, *fakeClock) {
	clk := &fakeClock{t: time.Date(2026, 12, 5, 12, 0, 0, 0, time.UTC)}
	s := NewJoinStore()
	s.now = clk.now
	return s, clk
}

func TestJoinMintDefaults(t *testing.T) {
	s, clk := newTestStore()
	tok, err := s.Mint(0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !ValidToken(tok.Token) || !strings.HasPrefix(tok.Token, TokenPrefix) || len(tok.Token) != len(TokenPrefix)+32 {
		t.Fatalf("token %q", tok.Token)
	}
	if tok.MaxUses != 1 || !tok.ExpiresAt.Equal(clk.now().Add(DefaultJoinTTL)) || len(tok.ID) != tokenIDLen {
		t.Fatalf("token = %+v", tok)
	}
	if strings.Contains(tok.Token, tok.ID) {
		t.Error("public ID must not be a substring of the token")
	}
	tok2, _ := s.Mint(time.Minute, 3)
	if tok2.Token == tok.Token || tok2.ID == tok.ID {
		t.Fatal("tokens must be unique")
	}
	if _, err := s.Mint(MaxJoinTTL+time.Second, 1); err == nil {
		t.Error("TTL above max accepted")
	}
	if _, err := s.Mint(time.Minute, MaxJoinUses+1); err == nil {
		t.Error("uses above max accepted")
	}
}

func TestJoinSingleUseAndReplay(t *testing.T) {
	s, _ := newTestStore()
	tok, _ := s.Mint(time.Minute, 1)
	rec, err := s.RedeemNode(tok.Token, "gpu-1")
	if err != nil {
		t.Fatal(err)
	}
	if rec.ID != tok.ID || rec.Use != 1 || rec.RemainingUses != 0 || rec.NodeID != "gpu-1" {
		t.Fatalf("record = %+v", rec)
	}
	if _, err := s.Redeem(tok.Token); !errors.Is(err, ErrTokenSpent) {
		t.Fatalf("replay err = %v, want ErrTokenSpent", err)
	}
	if _, err := s.Redeem("tmj_" + strings.Repeat("0", 32)); !errors.Is(err, ErrTokenUnknown) {
		t.Fatalf("unknown err = %v", err)
	}
	for _, bad := range []string{"", "tmj_", "tmj_XYZ", tok.Token + "0", strings.ToUpper(tok.Token)} {
		if _, err := s.Redeem(bad); !errors.Is(err, ErrTokenMalformed) {
			t.Errorf("Redeem(%q) err = %v, want ErrTokenMalformed", bad, err)
		}
	}

	multi, _ := s.Mint(time.Minute, 3)
	for i := 1; i <= 3; i++ {
		rec, err := s.Redeem(" " + multi.Token + "\n")
		if err != nil || rec.Use != i || rec.RemainingUses != 3-i {
			t.Fatalf("use %d: rec=%+v err=%v", i, rec, err)
		}
	}
	if _, err := s.Redeem(multi.Token); !errors.Is(err, ErrTokenSpent) {
		t.Fatalf("4th use err = %v", err)
	}
}

func TestJoinConcurrentRedeemExactlyOnce(t *testing.T) {
	s, _ := newTestStore()
	for round := 0; round < 20; round++ {
		tok, _ := s.Mint(time.Minute, 1)
		var wins, spent atomic.Int32
		var wg sync.WaitGroup
		start := make(chan struct{})
		for i := 0; i < 20; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				<-start
				_, err := s.Redeem(tok.Token)
				switch {
				case err == nil:
					wins.Add(1)
				case errors.Is(err, ErrTokenSpent):
					spent.Add(1)
				default:
					t.Errorf("unexpected err %v", err)
				}
			}()
		}
		close(start)
		wg.Wait()
		if wins.Load() != 1 || spent.Load() != 19 {
			t.Fatalf("round %d: %d successes, %d spent; want exactly 1 and 19", round, wins.Load(), spent.Load())
		}
	}
}

func TestJoinExpiryAndPrune(t *testing.T) {
	s, clk := newTestStore()
	tok, _ := s.Mint(time.Minute, 1)
	clk.add(59 * time.Second)
	keep, _ := s.Mint(time.Hour, 2)
	clk.add(time.Second) // exactly at expiry
	if _, err := s.Redeem(tok.Token); !errors.Is(err, ErrTokenExpired) {
		t.Fatalf("err = %v, want ErrTokenExpired", err)
	}
	if l := s.List(); len(l) != 2 || l[1].ID != tok.ID || l[1].State != "expired" || l[0].State != "active" {
		t.Fatalf("list = %+v", l)
	}
	clk.add(spentRetention + time.Second)
	if _, err := s.Redeem(tok.Token); !errors.Is(err, ErrTokenUnknown) {
		// Redeem does not prune; List/Mint do. Either answer refuses the token.
		if !errors.Is(err, ErrTokenExpired) {
			t.Fatalf("err = %v", err)
		}
	}
	if l := s.List(); len(l) != 1 || l[0].ID != keep.ID {
		t.Fatalf("expired token not pruned: %+v", l)
	}
	if _, err := s.Redeem(tok.Token); !errors.Is(err, ErrTokenUnknown) {
		t.Fatalf("after prune err = %v", err)
	}
}

func TestJoinListRevoke(t *testing.T) {
	s, clk := newTestStore()
	a, _ := s.Mint(time.Minute, 2)
	clk.add(time.Second)
	b, _ := s.Mint(time.Minute, 1)
	if _, err := s.RedeemNode(a.Token, "node-a"); err != nil {
		t.Fatal(err)
	}
	l := s.List()
	if len(l) != 2 || l[0].ID != b.ID || l[1].ID != a.ID || l[1].Uses != 1 || len(l[1].Nodes) != 1 || l[1].Nodes[0] != "node-a" {
		t.Fatalf("list = %+v", l)
	}
	js, _ := json.Marshal(l)
	if strings.Contains(string(js), a.Token) || strings.Contains(string(js), b.Token) || strings.Contains(string(js), a.Token[4:]) {
		t.Fatalf("List exposes a token: %s", js)
	}

	if s.Revoke("zz") || s.Revoke("") || s.Revoke("ffffffff") {
		t.Fatal("bogus revoke succeeded")
	}
	if !s.Revoke(a.ID[:5]) { // unique prefix
		t.Fatal("prefix revoke failed")
	}
	if _, err := s.Redeem(a.Token); !errors.Is(err, ErrTokenUnknown) {
		t.Fatalf("revoked token err = %v", err)
	}
	if !s.Revoke(b.Token) { // full token also accepted
		t.Fatal("revoke by token failed")
	}
	if len(s.List()) != 0 {
		t.Fatal("store not empty")
	}
}

func TestJoinStoreLimit(t *testing.T) {
	s, _ := newTestStore()
	for i := 0; i < MaxJoinTokens; i++ {
		if _, err := s.Mint(time.Minute, 1); err != nil {
			t.Fatalf("mint %d: %v", i, err)
		}
	}
	if _, err := s.Mint(time.Minute, 1); !errors.Is(err, ErrTooManyTokens) {
		t.Fatalf("err = %v, want ErrTooManyTokens", err)
	}
}

func TestJoinHTTPAPI(t *testing.T) {
	store := NewJoinStore()
	const adminKey = "admin-key"
	var redeemed atomic.Int32
	api := &JoinAPI{
		Store:         store,
		ClusterSecret: func() string { return testSecret + "\n" },
		RecipesHint:   "see wiki",
		Authorize: func(w http.ResponseWriter, r *http.Request) bool {
			if r.Header.Get("Authorization") != "Bearer "+adminKey {
				writeJoinJSON(w, http.StatusUnauthorized, ErrorResponse{"invalid or missing API key"})
				return false
			}
			return true
		},
		OnRedeem: func(JoinRecord, string) { redeemed.Add(1) },
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/tarmac/join-token", api.HandleToken)
	mux.HandleFunc("/v1/tarmac/join-token/", api.HandleToken)
	mux.HandleFunc("/v1/tarmac/join", api.HandleJoin)
	srv := httptest.NewServer(mux)
	defer srv.Close()

	do := func(method, path, auth string, body any) (int, []byte) {
		var rd *bytes.Reader
		if body != nil {
			b, _ := json.Marshal(body)
			rd = bytes.NewReader(b)
		} else {
			rd = bytes.NewReader(nil)
		}
		req, _ := http.NewRequest(method, srv.URL+path, rd)
		if auth != "" {
			req.Header.Set("Authorization", "Bearer "+auth)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		var buf bytes.Buffer
		buf.ReadFrom(resp.Body)
		return resp.StatusCode, buf.Bytes()
	}

	if code, _ := do("POST", "/v1/tarmac/join-token", "", MintRequest{}); code != 401 {
		t.Fatalf("unauthenticated mint = %d", code)
	}
	code, body := do("POST", "/v1/tarmac/join-token", adminKey, MintRequest{TTLSeconds: 120, MaxUses: 1})
	if code != 201 {
		t.Fatalf("mint = %d %s", code, body)
	}
	var mint MintResponse
	json.Unmarshal(body, &mint)
	if !ValidToken(mint.Token) || mint.Fingerprint != Fingerprint(testSecret) || mint.CoordinatorURL != srv.URL || mint.MaxUses != 1 {
		t.Fatalf("mint resp = %+v", mint)
	}

	code, body = do("GET", "/v1/tarmac/join-token", adminKey, nil)
	if code != 200 || strings.Contains(string(body), mint.Token) || !strings.Contains(string(body), mint.ID) {
		t.Fatalf("list = %d %s", code, body)
	}

	if code, _ := do("GET", "/v1/tarmac/join", "", nil); code != 405 {
		t.Fatalf("GET join = %d", code)
	}
	if code, _ := do("POST", "/v1/tarmac/join", "", RedeemRequest{Token: mint.Token, NodeID: "Bad Node"}); code != 400 {
		t.Fatalf("bad node id = %d", code)
	}
	code, body = do("POST", "/v1/tarmac/join", "", RedeemRequest{Token: mint.Token, NodeID: "gpu-7"})
	if code != 200 {
		t.Fatalf("join = %d %s", code, body)
	}
	var red RedeemResponse
	json.Unmarshal(body, &red)
	if red.ClusterSecret != testSecret || red.CoordinatorURL != srv.URL || red.NodeID != "gpu-7" || red.RecipesHint != "see wiki" || red.Fingerprint != Fingerprint(testSecret) {
		t.Fatalf("redeem resp = %+v", red)
	}
	code, body = do("POST", "/v1/tarmac/join", "", RedeemRequest{Token: mint.Token})
	if code != 403 || strings.Contains(string(body), testSecret) || !strings.Contains(string(body), "already been used") {
		t.Fatalf("replay = %d %s", code, body)
	}
	if redeemed.Load() != 1 {
		t.Errorf("OnRedeem calls = %d", redeemed.Load())
	}

	_, body = do("POST", "/v1/tarmac/join-token", adminKey, nil) // empty body = defaults
	json.Unmarshal(body, &mint)
	if code, _ := do("DELETE", "/v1/tarmac/join-token/"+mint.ID, adminKey, nil); code != 200 {
		t.Fatalf("revoke = %d", code)
	}
	if code, _ := do("DELETE", "/v1/tarmac/join-token?id="+mint.ID, adminKey, nil); code != 404 {
		t.Fatalf("second revoke = %d", code)
	}
	if code, _ := do("POST", "/v1/tarmac/join", "", RedeemRequest{Token: mint.Token}); code != 403 {
		t.Fatalf("revoked join = %d", code)
	}

	// Fail closed without an authorizer.
	closed := &JoinAPI{Store: store, ClusterSecret: func() string { return testSecret }}
	rr := httptest.NewRecorder()
	closed.HandleToken(rr, httptest.NewRequest("POST", "/v1/tarmac/join-token", nil))
	if rr.Code != http.StatusForbidden {
		t.Fatalf("nil Authorize = %d", rr.Code)
	}
}
