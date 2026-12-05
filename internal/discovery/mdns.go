// Package discovery finds Tarmac coordinators on the local network and hands
// new GPU hosts the cluster secret through short-lived, single-use join tokens.
//
// LAN discovery is a tiny versioned JSON-over-UDP beacon protocol, not DNS-SD:
// it uses its own administratively scoped multicast group (239.255.80.92:8093)
// so it never collides with Avahi, mDNSResponder or systemd-resolved on :5353,
// and it needs nothing beyond the Go standard library on Linux, macOS and
// Windows. A limited-broadcast fallback covers networks that drop multicast.
//
// Packets never carry the cluster secret. They carry its fingerprint (a SHA-256
// prefix) and, optionally, an HMAC keyed by it, so hosts that already hold the
// secret can verify a beacon and hosts that do not can match the fingerprint an
// operator read to them (`tarmac join --fingerprint`).
package discovery

import (
	"context"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net"
	"net/url"
	"sort"
	"strings"
	"sync"
	"time"
)

// Protocol constants.
const (
	// ServiceCoordinator is the only service type announced today.
	ServiceCoordinator = "tarmac-coordinator"
	// DefaultAddr is the multicast group and port used for discovery.
	DefaultAddr = "239.255.80.92:8093"
	// DefaultInterval is how often an Advertiser announces unprompted.
	DefaultInterval = 2 * time.Second
	// DefaultTimeout is how long Discover listens for answers.
	DefaultTimeout = 3 * time.Second
	// FingerprintLen is the number of hex characters in a fingerprint.
	FingerprintLen = 16

	protoName     = "tarmac-discovery"
	protoVersion  = 1
	typeQuery     = "query"
	typeAnnounce  = "announce"
	maxPacket     = 2048
	queryResend   = 500 * time.Millisecond
	sigDomain     = "tarmac-discovery/v1\n"
	broadcastIPv4 = "255.255.255.255"
	maxFieldLen   = 512
)

// Announcement is what a coordinator advertises. It never contains secrets.
type Announcement struct {
	Service     string `json:"service"`
	Version     string `json:"version,omitempty"`
	Name        string `json:"name,omitempty"`
	URL         string `json:"url"`
	StatsURL    string `json:"stats_url,omitempty"`
	NodeCount   int    `json:"node_count"`
	Fingerprint string `json:"fingerprint,omitempty"`
}

// Peer is a coordinator found by Discover.
type Peer struct {
	Announcement
	// Source is the UDP address the answer came from.
	Source string `json:"source"`
	// SeenAt is when the first answer from this peer arrived.
	SeenAt time.Time `json:"seen_at"`
	// Signed reports whether the packet carried an HMAC (see Verify).
	Signed bool `json:"signed"`

	raw   Announcement // as sent, before unspecified hosts were rewritten
	nonce string
	sig   string
}

// Verify reports whether the peer's beacon was signed with secret (the cluster
// key). Only hosts that already hold the secret can check this.
func (p Peer) Verify(secret string) bool {
	if p.sig == "" || strings.TrimSpace(secret) == "" {
		return false
	}
	want := sign(secret, p.raw, p.nonce)
	return hmac.Equal([]byte(want), []byte(p.sig))
}

// Options configures the transport shared by Advertiser and Discover.
type Options struct {
	// Addr is the discovery address (default DefaultAddr). A multicast group
	// enables multicast mode; a unicast address (e.g. "127.0.0.1:0" for an
	// Advertiser, or the Advertiser's bound address for Discover) gives a
	// deterministic point-to-point mode used by tests and routed networks.
	Addr string
	// Interface selects the multicast interface to join (nil = system default).
	Interface *net.Interface
	// NoBroadcast disables the 255.255.255.255 fallback in multicast mode.
	NoBroadcast bool
	// ListenAddr is Discover's local reply socket (default "0.0.0.0:0").
	ListenAddr string
	// Timeout bounds Discover (default DefaultTimeout).
	Timeout time.Duration
	// FirstMatch makes Discover return as soon as one matching peer answers.
	FirstMatch bool
	// Fingerprint, when set, makes Discover ignore peers with another fingerprint.
	Fingerprint string
	// Service filters by service type (default ServiceCoordinator).
	Service string
}

func (o Options) addr() (*net.UDPAddr, error) {
	a := o.Addr
	if a == "" {
		a = DefaultAddr
	}
	ua, err := net.ResolveUDPAddr("udp4", a)
	if err != nil {
		return nil, fmt.Errorf("discovery address %q: %w", a, err)
	}
	return ua, nil
}

func (o Options) service() string {
	if o.Service == "" {
		return ServiceCoordinator
	}
	return o.Service
}

// Fingerprint returns the public fingerprint of a cluster secret: the first
// FingerprintLen hex characters of SHA-256 over the trimmed secret.
func Fingerprint(secret string) string {
	s := strings.TrimSpace(secret)
	if s == "" {
		return ""
	}
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])[:FingerprintLen]
}

// FingerprintMatches compares fingerprints case-insensitively, accepting any
// prefix of at least 8 characters so operators can read out a short form.
func FingerprintMatches(want, got string) bool {
	want, got = strings.ToLower(strings.TrimSpace(want)), strings.ToLower(strings.TrimSpace(got))
	if want == "" {
		return true
	}
	if len(want) < 8 || got == "" {
		return false
	}
	return strings.HasPrefix(got, want)
}

// URLFromListen turns a listen address such as "0.0.0.0:8092" or ":8092" into
// an http URL. Discover rewrites unspecified hosts to the beacon's source IP,
// so coordinators bound to all interfaces can advertise this as-is.
func URLFromListen(listen string) string {
	listen = strings.TrimSpace(listen)
	if listen == "" {
		return ""
	}
	if strings.Contains(listen, "://") {
		return strings.TrimRight(listen, "/")
	}
	host, port, err := net.SplitHostPort(listen)
	if err != nil {
		return "http://" + listen
	}
	if host == "" {
		host = "0.0.0.0"
	}
	return "http://" + net.JoinHostPort(host, port)
}

// --- wire format -------------------------------------------------------------

type packet struct {
	Proto string        `json:"proto"`
	V     int           `json:"v"`
	Type  string        `json:"type"`
	Nonce string        `json:"nonce,omitempty"`
	Want  string        `json:"want,omitempty"` // query: service filter
	Ann   *Announcement `json:"ann,omitempty"`
	Sig   string        `json:"sig,omitempty"` // hex HMAC-SHA256(secret, domain|ann|nonce)
}

func encodePacket(p packet) ([]byte, error) {
	p.Proto, p.V = protoName, protoVersion
	b, err := json.Marshal(p)
	if err != nil {
		return nil, err
	}
	if len(b) > maxPacket {
		return nil, fmt.Errorf("discovery packet too large (%d bytes)", len(b))
	}
	return b, nil
}

func decodePacket(b []byte) (packet, bool) {
	var p packet
	if len(b) == 0 || len(b) > maxPacket || json.Unmarshal(b, &p) != nil {
		return packet{}, false
	}
	// Accept future minor versions that keep v1 semantics; reject garbage.
	if p.Proto != protoName || p.V < 1 {
		return packet{}, false
	}
	switch p.Type {
	case typeQuery:
		return p, true
	case typeAnnounce:
		return p, p.Ann != nil && validAnnouncement(*p.Ann)
	}
	return packet{}, false
}

func validAnnouncement(a Announcement) bool {
	if a.Service == "" || a.URL == "" || a.NodeCount < 0 {
		return false
	}
	for _, s := range []string{a.Service, a.Version, a.Name, a.URL, a.StatsURL, a.Fingerprint} {
		if len(s) > maxFieldLen {
			return false
		}
	}
	u, err := url.Parse(a.URL)
	return err == nil && (u.Scheme == "http" || u.Scheme == "https") && u.Host != ""
}

func sign(secret string, a Announcement, nonce string) string {
	body, _ := json.Marshal(a) // struct field order is fixed
	m := hmac.New(sha256.New, []byte(strings.TrimSpace(secret)))
	m.Write([]byte(sigDomain))
	m.Write(body)
	m.Write([]byte{'\n'})
	m.Write([]byte(nonce))
	return hex.EncodeToString(m.Sum(nil))
}

func newNonce() string {
	b := make([]byte, 8)
	_, _ = rand.Read(b)
	return hex.EncodeToString(b)
}

// rewriteHost replaces an unspecified or empty host in raw with src.
func rewriteHost(raw string, src net.IP) string {
	if raw == "" || src == nil {
		return raw
	}
	u, err := url.Parse(raw)
	if err != nil {
		return raw
	}
	h := u.Hostname()
	ip := net.ParseIP(h)
	if h != "" && (ip == nil || !ip.IsUnspecified()) {
		return raw
	}
	port := u.Port()
	if port == "" {
		u.Host = src.String()
		if src.To4() == nil {
			u.Host = "[" + src.String() + "]"
		}
	} else {
		u.Host = net.JoinHostPort(src.String(), port)
	}
	return u.String()
}

// --- Advertiser ----------------------------------------------------------------

// AdvertiserConfig configures an Advertiser.
type AdvertiserConfig struct {
	Options
	// Interval between unprompted announcements (default DefaultInterval;
	// negative disables them, leaving query responses only).
	Interval time.Duration
	// Info returns the current announcement (called per packet, so NodeCount
	// can be live). Service defaults to ServiceCoordinator.
	Info func() Announcement
	// Secret is the cluster key. When set, Fingerprint is filled in and packets
	// are HMAC-signed. The secret itself is never transmitted.
	Secret string
	// SecretFunc, when set, supplies the cluster key dynamically per packet (for
	// hot-reloaded secrets), taking precedence over Secret.
	SecretFunc func() string
	// AnnounceTo adds extra unicast destinations for periodic announcements.
	AnnounceTo []string
	// Logger receives non-fatal errors (nil = silent).
	Logger *log.Logger
}

// Advertiser answers discovery queries and announces a coordinator periodically.
type Advertiser struct {
	cfg AdvertiserConfig

	mu        sync.Mutex
	listen    *net.UDPConn
	send      *net.UDPConn
	targets   []*net.UDPAddr
	cancel    context.CancelFunc
	wg        sync.WaitGroup
	started   bool
	closed    bool
	multicast bool
}

// NewAdvertiser validates cfg. Call Start to begin advertising.
func NewAdvertiser(cfg AdvertiserConfig) (*Advertiser, error) {
	if cfg.Info == nil {
		return nil, errors.New("discovery: AdvertiserConfig.Info is required")
	}
	if cfg.Interval == 0 {
		cfg.Interval = DefaultInterval
	}
	if _, err := cfg.addr(); err != nil {
		return nil, err
	}
	return &Advertiser{cfg: cfg}, nil
}

// Start binds the sockets and runs the responder and announcer until ctx ends
// or Close is called. It returns once the sockets are bound.
func (a *Advertiser) Start(ctx context.Context) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.closed {
		return errors.New("discovery: advertiser closed")
	}
	if a.started {
		return errors.New("discovery: advertiser already started")
	}
	group, err := a.cfg.addr()
	if err != nil {
		return err
	}
	a.multicast = group.IP.IsMulticast()

	if a.multicast {
		a.listen, err = net.ListenMulticastUDP("udp4", a.cfg.Interface, group)
	} else {
		a.listen, err = net.ListenUDP("udp4", group)
	}
	if err != nil {
		return fmt.Errorf("discovery: listen %s: %w", group, err)
	}
	_ = a.listen.SetReadBuffer(64 << 10)

	laddr := &net.UDPAddr{IP: net.IPv4zero}
	if !a.multicast && group.IP.IsLoopback() {
		laddr.IP = group.IP
	}
	a.send, err = net.ListenUDP("udp4", laddr)
	if err != nil {
		a.listen.Close()
		return fmt.Errorf("discovery: send socket: %w", err)
	}

	if a.multicast {
		a.targets = append(a.targets, group)
		if !a.cfg.NoBroadcast {
			a.targets = append(a.targets, &net.UDPAddr{IP: net.ParseIP(broadcastIPv4), Port: group.Port})
		}
	}
	for _, t := range a.cfg.AnnounceTo {
		ua, err := net.ResolveUDPAddr("udp4", t)
		if err != nil {
			a.listen.Close()
			a.send.Close()
			return fmt.Errorf("discovery: announce target %q: %w", t, err)
		}
		a.targets = append(a.targets, ua)
	}

	runCtx, cancel := context.WithCancel(ctx)
	a.cancel = cancel
	a.started = true
	a.wg.Add(2)
	go a.respond(runCtx)
	go a.announce(runCtx)
	go func() { // unblock ReadFromUDP when ctx ends
		<-runCtx.Done()
		a.listen.Close()
	}()
	return nil
}

// Addr returns the bound listening address (useful with Addr "127.0.0.1:0").
func (a *Advertiser) Addr() *net.UDPAddr {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.listen == nil {
		return nil
	}
	ua, _ := a.listen.LocalAddr().(*net.UDPAddr)
	if a.multicast {
		if g, err := a.cfg.addr(); err == nil {
			return &net.UDPAddr{IP: g.IP, Port: ua.Port}
		}
	}
	return ua
}

// Close stops advertising and waits for the goroutines to exit.
func (a *Advertiser) Close() error {
	a.mu.Lock()
	if a.closed {
		a.mu.Unlock()
		return nil
	}
	a.closed = true
	cancel, started := a.cancel, a.started
	a.mu.Unlock()
	if !started {
		return nil
	}
	cancel()
	a.listen.Close()
	a.wg.Wait()
	return a.send.Close()
}

func (a *Advertiser) secret() string {
	if a.cfg.SecretFunc != nil {
		if s := strings.TrimSpace(a.cfg.SecretFunc()); s != "" {
			return s
		}
	}
	return strings.TrimSpace(a.cfg.Secret)
}

func (a *Advertiser) packetFor(nonce string) ([]byte, error) {
	ann := a.cfg.Info()
	if ann.Service == "" {
		ann.Service = ServiceCoordinator
	}
	sec := a.secret()
	if sec != "" {
		ann.Fingerprint = Fingerprint(sec)
	}
	if !validAnnouncement(ann) {
		return nil, fmt.Errorf("discovery: invalid announcement (url %q)", ann.URL)
	}
	p := packet{Type: typeAnnounce, Nonce: nonce, Ann: &ann}
	if sec != "" {
		p.Sig = sign(sec, ann, nonce)
	}
	return encodePacket(p)
}

func (a *Advertiser) logf(format string, args ...any) {
	if a.cfg.Logger != nil {
		a.cfg.Logger.Printf("discovery: "+format, args...)
	}
}

func (a *Advertiser) respond(ctx context.Context) {
	defer a.wg.Done()
	buf := make([]byte, maxPacket+1)
	for {
		n, src, err := a.listen.ReadFromUDP(buf)
		if err != nil {
			if ctx.Err() != nil || errors.Is(err, net.ErrClosed) {
				return
			}
			a.logf("read: %v", err)
			continue
		}
		p, ok := decodePacket(buf[:n])
		if !ok || p.Type != typeQuery {
			continue
		}
		if p.Want != "" && p.Want != a.serviceName() {
			continue
		}
		out, err := a.packetFor(p.Nonce)
		if err != nil {
			a.logf("%v", err)
			continue
		}
		if _, err := a.send.WriteToUDP(out, src); err != nil && ctx.Err() == nil {
			a.logf("reply to %s: %v", src, err)
		}
		// Also answer on the group: a querier whose firewall drops the unicast
		// reply to its ephemeral port still hears it on the discovery port, so
		// "allow UDP 8093" is the only rule either side needs.
		if a.multicast && len(a.targets) > 0 {
			_, _ = a.send.WriteToUDP(out, a.targets[0])
		}
	}
}

func (a *Advertiser) serviceName() string {
	if s := a.cfg.Info().Service; s != "" {
		return s
	}
	return ServiceCoordinator
}

func (a *Advertiser) announce(ctx context.Context) {
	defer a.wg.Done()
	if a.cfg.Interval < 0 || len(a.targets) == 0 {
		return
	}
	t := time.NewTicker(a.cfg.Interval)
	defer t.Stop()
	lastErrLog := make(map[string]time.Time)
	for {
		if out, err := a.packetFor(""); err != nil {
			if time.Since(lastErrLog["packet"]) >= time.Minute {
				a.logf("%v", err)
				lastErrLog["packet"] = time.Now()
			}
		} else {
			for _, dst := range a.targets {
				if _, err := a.send.WriteToUDP(out, dst); err != nil && ctx.Err() == nil {
					key := dst.String()
					if time.Since(lastErrLog[key]) >= time.Minute {
						a.logf("announce to %s: %v", dst, err) // e.g. no multicast route; rate-limited
						lastErrLog[key] = time.Now()
					}
				}
			}
		}
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
	}
}

// --- Discover ------------------------------------------------------------------

// Discover sends a query (multicast plus broadcast fallback, or unicast) and
// collects answers until opts.Timeout, ctx ends, or — with FirstMatch — the
// first matching peer. Peers are deduplicated by URL + fingerprint and sorted
// by URL. If ctx is cancelled the peers found so far are returned with ctx.Err().
func Discover(ctx context.Context, opts Options) ([]Peer, error) {
	dst, err := opts.addr()
	if err != nil {
		return nil, err
	}
	timeout := opts.Timeout
	if timeout <= 0 {
		timeout = DefaultTimeout
	}
	multicast := dst.IP.IsMulticast()

	laddrStr := opts.ListenAddr
	if laddrStr == "" {
		laddrStr = "0.0.0.0:0"
		if !multicast && dst.IP.IsLoopback() {
			laddrStr = "127.0.0.1:0"
		}
	}
	laddr, err := net.ResolveUDPAddr("udp4", laddrStr)
	if err != nil {
		return nil, fmt.Errorf("discovery listen address %q: %w", laddrStr, err)
	}
	conn, err := net.ListenUDP("udp4", laddr)
	if err != nil {
		return nil, fmt.Errorf("discovery: listen: %w", err)
	}
	conns := []*net.UDPConn{conn}
	// Passive listener for unprompted announcements (best effort: another
	// process may hold the port without SO_REUSEADDR, or multicast may be off).
	if multicast {
		if mc, err := net.ListenMulticastUDP("udp4", opts.Interface, dst); err == nil {
			conns = append(conns, mc)
		}
	}

	runCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	type answer struct {
		p   packet
		src *net.UDPAddr
	}
	answers := make(chan answer, 64)
	var wg sync.WaitGroup
	for _, c := range conns {
		wg.Add(1)
		go func(c *net.UDPConn) {
			defer wg.Done()
			buf := make([]byte, maxPacket+1)
			for {
				n, src, err := c.ReadFromUDP(buf)
				if err != nil {
					return // closed
				}
				p, ok := decodePacket(buf[:n])
				if !ok || p.Type != typeAnnounce {
					continue
				}
				select {
				case answers <- answer{p, src}:
				case <-runCtx.Done():
					return
				}
			}
		}(c)
	}
	defer func() {
		cancel() // release readers blocked on a full answers channel
		for _, c := range conns {
			c.Close()
		}
		wg.Wait()
	}()

	nonce := newNonce()
	query, err := encodePacket(packet{Type: typeQuery, Nonce: nonce, Want: opts.service()})
	if err != nil {
		return nil, err
	}
	targets := []*net.UDPAddr{dst}
	if multicast && !opts.NoBroadcast {
		targets = append(targets, &net.UDPAddr{IP: net.ParseIP(broadcastIPv4), Port: dst.Port})
	}
	sendQuery := func() error {
		var firstErr error
		sent := 0
		for _, t := range targets {
			if _, err := conn.WriteToUDP(query, t); err != nil {
				if firstErr == nil {
					firstErr = err
				}
				continue
			}
			sent++
		}
		if sent == 0 {
			return fmt.Errorf("discovery: send query to %s: %w", dst, firstErr)
		}
		return nil
	}
	if err := sendQuery(); err != nil {
		return nil, err
	}
	resend := time.NewTicker(queryResend)
	defer resend.Stop()

	seen := map[string]int{}
	var peers []Peer
	for {
		select {
		case <-runCtx.Done():
			sortPeers(peers)
			if ctx.Err() != nil {
				return peers, ctx.Err()
			}
			return peers, nil
		case <-resend.C:
			_ = sendQuery() // packet loss / late starters; failures already surfaced once
		case ans := <-answers:
			raw := *ans.p.Ann
			if raw.Service != opts.service() || !FingerprintMatches(opts.Fingerprint, raw.Fingerprint) {
				continue
			}
			pr := Peer{Announcement: raw, Source: ans.src.String(), SeenAt: time.Now(),
				Signed: ans.p.Sig != "", raw: raw, nonce: ans.p.Nonce, sig: ans.p.Sig}
			pr.URL = rewriteHost(raw.URL, ans.src.IP)
			pr.StatsURL = rewriteHost(raw.StatsURL, ans.src.IP)
			key := pr.URL + "|" + strings.ToLower(pr.Fingerprint)
			if i, dup := seen[key]; dup {
				if pr.NodeCount > peers[i].NodeCount { // keep the freshest view
					peers[i].NodeCount = pr.NodeCount
				}
				continue
			}
			seen[key] = len(peers)
			peers = append(peers, pr)
			if opts.FirstMatch {
				return peers, nil
			}
		}
	}
}

func sortPeers(p []Peer) {
	sort.Slice(p, func(i, j int) bool {
		if p[i].URL != p[j].URL {
			return p[i].URL < p[j].URL
		}
		return p[i].Fingerprint < p[j].Fingerprint
	})
}
