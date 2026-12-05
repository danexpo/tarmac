package discovery

import (
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"
)

// Join token defaults and limits.
const (
	TokenPrefix     = "tmj_"
	DefaultJoinTTL  = 10 * time.Minute
	MaxJoinTTL      = 24 * time.Hour
	DefaultMaxUses  = 1
	MaxJoinUses     = 1000
	MaxJoinTokens   = 1024
	tokenRandBytes  = 16 // 32 hex chars
	tokenIDLen      = 8  // hex chars of SHA-256(token) shown as the public ID
	spentRetention  = 10 * time.Minute
	maxJoinBody     = 4 << 10
	maxNodeIDLength = 63
)

// Redeem errors. Callers may show them to the joining host.
var (
	ErrTokenUnknown   = errors.New("join token is unknown or revoked")
	ErrTokenExpired   = errors.New("join token has expired")
	ErrTokenSpent     = errors.New("join token has already been used")
	ErrTokenMalformed = errors.New("join token is malformed (want tmj_ followed by 32 hex characters)")
	ErrTooManyTokens  = errors.New("too many outstanding join tokens; revoke some or wait for them to expire")
)

var (
	tokenRE  = regexp.MustCompile(`^tmj_[0-9a-f]{32}$`)
	nodeIDRE = regexp.MustCompile(`^[a-z0-9]([a-z0-9._-]*[a-z0-9])?$`)
)

// ValidToken reports whether s is shaped like a join token (no store lookup).
func ValidToken(s string) bool { return tokenRE.MatchString(strings.TrimSpace(s)) }

// ValidNodeID reports whether id is an acceptable node ID ([a-z0-9._-], ≤63).
func ValidNodeID(id string) bool {
	return len(id) <= maxNodeIDLength && nodeIDRE.MatchString(id)
}

// JoinToken is returned once by Mint. Token is the only copy of the secret value.
type JoinToken struct {
	Token     string    `json:"token"`
	ID        string    `json:"id"`
	CreatedAt time.Time `json:"created_at"`
	ExpiresAt time.Time `json:"expires_at"`
	MaxUses   int       `json:"max_uses"`
}

// JoinRecord describes one successful redemption.
type JoinRecord struct {
	ID            string    `json:"id"`
	NodeID        string    `json:"node_id,omitempty"`
	Use           int       `json:"use"` // 1-based
	RemainingUses int       `json:"remaining_uses"`
	ExpiresAt     time.Time `json:"expires_at"`
	RedeemedAt    time.Time `json:"redeemed_at"`
}

// JoinTokenInfo is the listable view of a token; it never contains the token.
type JoinTokenInfo struct {
	ID        string    `json:"id"`
	CreatedAt time.Time `json:"created_at"`
	ExpiresAt time.Time `json:"expires_at"`
	MaxUses   int       `json:"max_uses"`
	Uses      int       `json:"uses"`
	Nodes     []string  `json:"nodes,omitempty"`
	State     string    `json:"state"` // active | spent | expired
}

type joinEntry struct {
	id        string
	hash      [sha256.Size]byte
	createdAt time.Time
	expiresAt time.Time
	maxUses   int
	uses      int
	nodes     []string
	spentAt   time.Time
}

// JoinStore holds short-lived join tokens in memory. Only SHA-256 hashes of
// tokens are kept, so a memory dump or List never reveals a usable token.
// Tokens do not survive a coordinator restart, which is the point: they are
// meant to be used within minutes of minting.
type JoinStore struct {
	mu      sync.Mutex
	entries map[string]*joinEntry
	now     func() time.Time
	rand    io.Reader
}

// NewJoinStore returns an empty store.
func NewJoinStore() *JoinStore {
	return &JoinStore{entries: map[string]*joinEntry{}, now: time.Now, rand: rand.Reader}
}

// Mint creates a token valid for ttl (default 10m, max 24h) and maxUses
// redemptions (default 1, max 1000).
func (s *JoinStore) Mint(ttl time.Duration, maxUses int) (JoinToken, error) {
	if ttl <= 0 {
		ttl = DefaultJoinTTL
	}
	if ttl > MaxJoinTTL {
		return JoinToken{}, fmt.Errorf("join token TTL %s exceeds the %s maximum", ttl, MaxJoinTTL)
	}
	if maxUses <= 0 {
		maxUses = DefaultMaxUses
	}
	if maxUses > MaxJoinUses {
		return JoinToken{}, fmt.Errorf("join token max uses %d exceeds the %d maximum", maxUses, MaxJoinUses)
	}
	buf := make([]byte, tokenRandBytes)
	if _, err := io.ReadFull(s.rand, buf); err != nil {
		return JoinToken{}, fmt.Errorf("generate join token: %w", err)
	}
	tok := TokenPrefix + hex.EncodeToString(buf)
	hash := sha256.Sum256([]byte(tok))
	id := hex.EncodeToString(hash[:])[:tokenIDLen]

	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	s.pruneLocked(now)
	if len(s.entries) >= MaxJoinTokens {
		return JoinToken{}, ErrTooManyTokens
	}
	if _, clash := s.entries[id]; clash { // 2^-32 per pair; just ask again
		return JoinToken{}, errors.New("join token ID collision; retry")
	}
	e := &joinEntry{id: id, hash: hash, createdAt: now, expiresAt: now.Add(ttl), maxUses: maxUses}
	s.entries[id] = e
	return JoinToken{Token: tok, ID: id, CreatedAt: now, ExpiresAt: e.expiresAt, MaxUses: maxUses}, nil
}

// Redeem consumes one use of token. See RedeemNode.
func (s *JoinStore) Redeem(token string) (JoinRecord, error) {
	return s.RedeemNode(token, "")
}

// RedeemNode consumes one use of token on behalf of nodeID (recorded for List).
// Lookup compares SHA-256 digests in constant time against every stored token,
// and the check-and-increment happens under one lock, so concurrent redeems of
// a single-use token yield exactly one success.
func (s *JoinStore) RedeemNode(token, nodeID string) (JoinRecord, error) {
	token = strings.TrimSpace(token)
	if !ValidToken(token) {
		return JoinRecord{}, ErrTokenMalformed
	}
	got := sha256.Sum256([]byte(token))

	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	var match *joinEntry
	for _, e := range s.entries { // no early exit
		if subtle.ConstantTimeCompare(got[:], e.hash[:]) == 1 {
			match = e
		}
	}
	if match == nil {
		return JoinRecord{}, ErrTokenUnknown
	}
	if match.uses >= match.maxUses {
		return JoinRecord{}, ErrTokenSpent
	}
	if !now.Before(match.expiresAt) {
		return JoinRecord{}, ErrTokenExpired
	}
	match.uses++
	if nodeID != "" {
		match.nodes = append(match.nodes, nodeID)
	}
	if match.uses >= match.maxUses {
		match.spentAt = now
	}
	return JoinRecord{
		ID:            match.id,
		NodeID:        nodeID,
		Use:           match.uses,
		RemainingUses: match.maxUses - match.uses,
		ExpiresAt:     match.expiresAt,
		RedeemedAt:    now,
	}, nil
}

// List returns every retained token, newest first, without token values.
func (s *JoinStore) List() []JoinTokenInfo {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	s.pruneLocked(now)
	out := make([]JoinTokenInfo, 0, len(s.entries))
	for _, e := range s.entries {
		state := "active"
		switch {
		case e.uses >= e.maxUses:
			state = "spent"
		case !now.Before(e.expiresAt):
			state = "expired"
		}
		out = append(out, JoinTokenInfo{
			ID: e.id, CreatedAt: e.createdAt, ExpiresAt: e.expiresAt,
			MaxUses: e.maxUses, Uses: e.uses, Nodes: append([]string(nil), e.nodes...), State: state,
		})
	}
	sort.Slice(out, func(i, j int) bool {
		if !out[i].CreatedAt.Equal(out[j].CreatedAt) {
			return out[i].CreatedAt.After(out[j].CreatedAt)
		}
		return out[i].ID < out[j].ID
	})
	return out
}

// Revoke deletes the token with the given ID (or a unique prefix of at least 4
// characters, or the full token) and reports whether one was removed.
func (s *JoinStore) Revoke(id string) bool {
	id = strings.ToLower(strings.TrimSpace(id))
	if ValidToken(id) {
		h := sha256.Sum256([]byte(id))
		id = hex.EncodeToString(h[:])[:tokenIDLen]
	}
	if len(id) < 4 {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.entries[id]; ok {
		delete(s.entries, id)
		return true
	}
	var hit string
	for k := range s.entries {
		if strings.HasPrefix(k, id) {
			if hit != "" {
				return false // ambiguous
			}
			hit = k
		}
	}
	if hit == "" {
		return false
	}
	delete(s.entries, hit)
	return true
}

// pruneLocked drops tokens past expiry (plus a short grace so a late joiner
// sees "expired" rather than "unknown") and spent tokens after spentRetention.
func (s *JoinStore) pruneLocked(now time.Time) {
	for id, e := range s.entries {
		expiredFor := now.Sub(e.expiresAt)
		if expiredFor > spentRetention || (!e.spentAt.IsZero() && now.Sub(e.spentAt) > spentRetention) {
			delete(s.entries, id)
		}
	}
}

// --- HTTP API --------------------------------------------------------------------

// MintRequest is the body of POST /v1/tarmac/join-token.
type MintRequest struct {
	TTLSeconds int `json:"ttl_s,omitempty"`
	MaxUses    int `json:"max_uses,omitempty"`
}

// MintResponse is returned by POST /v1/tarmac/join-token. Token is shown once.
type MintResponse struct {
	JoinToken
	CoordinatorURL string `json:"coordinator_url,omitempty"`
	Fingerprint    string `json:"fingerprint,omitempty"`
}

// ListResponse is returned by GET /v1/tarmac/join-token.
type ListResponse struct {
	Tokens []JoinTokenInfo `json:"tokens"`
}

// RedeemRequest is the body of POST /v1/tarmac/join.
type RedeemRequest struct {
	Token  string `json:"token"`
	NodeID string `json:"node_id,omitempty"`
}

// RedeemResponse is returned once per successful POST /v1/tarmac/join.
type RedeemResponse struct {
	CoordinatorURL string `json:"coordinator_url"`
	ClusterSecret  string `json:"cluster_secret"`
	Fingerprint    string `json:"fingerprint"`
	NodeID         string `json:"node_id,omitempty"`
	RecipesHint    string `json:"recipes_hint,omitempty"`
	RemainingUses  int    `json:"remaining_uses"`
}

// ErrorResponse is the JSON error body ({"error": "..."}, like the rest of the API).
type ErrorResponse struct {
	Error string `json:"error"`
}

// JoinAPI implements the join endpoints. The coordinator wires:
//
//	api := &discovery.JoinAPI{Store: discovery.NewJoinStore(), ClusterSecret: ..., Authorize: adminOnly}
//	mux.HandleFunc("/v1/tarmac/join-token", api.HandleToken)  // admin: POST mint, GET list, DELETE revoke
//	mux.HandleFunc("/v1/tarmac/join-token/", api.HandleToken) // DELETE /v1/tarmac/join-token/<id>
//	mux.HandleFunc("/v1/tarmac/join", api.HandleJoin)         // unauthenticated; the token is the credential
type JoinAPI struct {
	Store *JoinStore
	// ClusterSecret returns the current cluster key (read per request so a
	// reload that rotates it is honoured). Required.
	ClusterSecret func() string
	// CoordinatorURL returns the URL joiners should use. Nil derives it from
	// the request (scheme + Host header), i.e. the URL the joiner just used.
	CoordinatorURL func(r *http.Request) string
	// RecipesHint is optional free text returned to joiners (e.g. where to find
	// shared recipes).
	RecipesHint string
	// Authorize gates the admin endpoint. It must write the error response
	// itself when returning false. Nil denies everything (fail closed).
	Authorize func(w http.ResponseWriter, r *http.Request) bool
	// OnRedeem, if set, is called after each successful redemption (logging).
	OnRedeem func(rec JoinRecord, remoteAddr string)
}

// HandleToken serves the admin endpoint: POST mints, GET lists, DELETE revokes
// (id from the path suffix or the ?id= query parameter).
func (a *JoinAPI) HandleToken(w http.ResponseWriter, r *http.Request) {
	if a.Authorize == nil {
		writeJoinJSON(w, http.StatusForbidden, ErrorResponse{"join tokens are not enabled"})
		return
	}
	if !a.Authorize(w, r) {
		return
	}
	switch r.Method {
	case http.MethodPost:
		var req MintRequest
		if err := decodeJoinBody(r, &req, true); err != nil {
			writeJoinJSON(w, http.StatusBadRequest, ErrorResponse{err.Error()})
			return
		}
		if req.TTLSeconds < 0 || req.MaxUses < 0 {
			writeJoinJSON(w, http.StatusBadRequest, ErrorResponse{"ttl_s and max_uses must not be negative"})
			return
		}
		secret := a.secret()
		if secret == "" {
			writeJoinJSON(w, http.StatusServiceUnavailable, ErrorResponse{"cluster secret is not configured"})
			return
		}
		tok, err := a.Store.Mint(time.Duration(req.TTLSeconds)*time.Second, req.MaxUses)
		if err != nil {
			status := http.StatusBadRequest
			if errors.Is(err, ErrTooManyTokens) {
				status = http.StatusTooManyRequests
			}
			writeJoinJSON(w, status, ErrorResponse{err.Error()})
			return
		}
		w.Header().Set("Cache-Control", "no-store")
		writeJoinJSON(w, http.StatusCreated, MintResponse{JoinToken: tok, CoordinatorURL: a.coordURL(r), Fingerprint: Fingerprint(secret)})
	case http.MethodGet:
		writeJoinJSON(w, http.StatusOK, ListResponse{Tokens: a.Store.List()})
	case http.MethodDelete:
		id := strings.Trim(strings.TrimPrefix(r.URL.Path, "/v1/tarmac/join-token"), "/")
		if id == "" {
			id = r.URL.Query().Get("id")
		}
		if id == "" {
			writeJoinJSON(w, http.StatusBadRequest, ErrorResponse{"token id required"})
			return
		}
		if !a.Store.Revoke(id) {
			writeJoinJSON(w, http.StatusNotFound, ErrorResponse{"no such join token (or ambiguous id prefix)"})
			return
		}
		writeJoinJSON(w, http.StatusOK, map[string]any{"revoked": id})
	default:
		w.Header().Set("Allow", "GET, POST, DELETE")
		writeJoinJSON(w, http.StatusMethodNotAllowed, ErrorResponse{"method not allowed"})
	}
}

// HandleJoin serves POST /v1/tarmac/join: it redeems a token and returns the
// cluster secret. Use HTTPS (or a trusted LAN) — the response carries the key.
func (a *JoinAPI) HandleJoin(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", "POST")
		writeJoinJSON(w, http.StatusMethodNotAllowed, ErrorResponse{"method not allowed"})
		return
	}
	var req RedeemRequest
	if err := decodeJoinBody(r, &req, false); err != nil {
		writeJoinJSON(w, http.StatusBadRequest, ErrorResponse{err.Error()})
		return
	}
	req.NodeID = strings.TrimSpace(req.NodeID)
	if req.NodeID != "" && !ValidNodeID(req.NodeID) {
		writeJoinJSON(w, http.StatusBadRequest, ErrorResponse{"node_id must use lowercase letters, digits, '.', '_' or '-' (max 63)"})
		return
	}
	secret := a.secret()
	if secret == "" || a.Store == nil {
		writeJoinJSON(w, http.StatusServiceUnavailable, ErrorResponse{"joining is not enabled on this coordinator"})
		return
	}
	rec, err := a.Store.RedeemNode(req.Token, req.NodeID)
	if err != nil {
		status := http.StatusForbidden
		if errors.Is(err, ErrTokenMalformed) {
			status = http.StatusBadRequest
		}
		writeJoinJSON(w, status, ErrorResponse{err.Error()})
		return
	}
	if a.OnRedeem != nil {
		a.OnRedeem(rec, r.RemoteAddr)
	}
	w.Header().Set("Cache-Control", "no-store")
	writeJoinJSON(w, http.StatusOK, RedeemResponse{
		CoordinatorURL: a.coordURL(r),
		ClusterSecret:  secret,
		Fingerprint:    Fingerprint(secret),
		NodeID:         req.NodeID,
		RecipesHint:    a.RecipesHint,
		RemainingUses:  rec.RemainingUses,
	})
}

func (a *JoinAPI) secret() string {
	if a.ClusterSecret == nil {
		return ""
	}
	return strings.TrimSpace(a.ClusterSecret())
}

func (a *JoinAPI) coordURL(r *http.Request) string {
	if a.CoordinatorURL != nil {
		if u := strings.TrimRight(a.CoordinatorURL(r), "/"); u != "" {
			return u
		}
	}
	scheme := "http"
	if r.TLS != nil {
		scheme = "https"
	}
	if r.Host == "" {
		return ""
	}
	return scheme + "://" + r.Host
}

func decodeJoinBody(r *http.Request, dst any, allowEmpty bool) error {
	body, err := io.ReadAll(io.LimitReader(r.Body, maxJoinBody+1))
	if err != nil {
		return fmt.Errorf("read body: %w", err)
	}
	if len(body) > maxJoinBody {
		return errors.New("request body too large")
	}
	if len(strings.TrimSpace(string(body))) == 0 {
		if allowEmpty {
			return nil
		}
		return errors.New("request body required")
	}
	if err := json.Unmarshal(body, dst); err != nil {
		return fmt.Errorf("invalid JSON body: %w", err)
	}
	return nil
}

func writeJoinJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}
