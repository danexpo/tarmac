package config

import (
	"crypto/sha256"
	"crypto/subtle"
	"slices"
	"strings"

	"github.com/danexpo/tarmac/internal/types"
)

// Authenticate finds the API key matching bearer, which may be a raw token or an
// "Authorization: Bearer <token>" header value. Every configured key is compared
// (SHA-256 digests, constant time) so timing reveals neither which key matched
// nor the key length. The returned pointer aliases cfg and must not be mutated.
func (cfg *CoordinatorConfig) Authenticate(bearer string) (*APIKeySpec, bool) {
	if cfg == nil {
		return nil, false
	}
	token := strings.TrimSpace(bearer)
	if len(token) >= 7 && strings.EqualFold(token[:7], "bearer ") {
		token = strings.TrimSpace(token[7:])
	}
	if token == "" {
		return nil, false
	}
	got := sha256.Sum256([]byte(token))
	var match *APIKeySpec
	for i := range cfg.APIKeys {
		k := &cfg.APIKeys[i]
		if k.Key == "" {
			continue
		}
		want := sha256.Sum256([]byte(k.Key))
		if subtle.ConstantTimeCompare(got[:], want[:]) == 1 && match == nil {
			match = k
		}
	}
	return match, match != nil
}

// IsAdmin reports whether key has the admin (control-plane) scope.
func IsAdmin(key *APIKeySpec) bool {
	return key != nil && key.Scope == ScopeAdmin
}

// CapPriority returns the effective priority for a request: the key's default
// when requested is unset, otherwise requested capped at the key's max_priority.
// A nil key yields batch (least privilege).
func CapPriority(key *APIKeySpec, requested types.Priority) types.Priority {
	if key == nil {
		return types.PriorityBatch
	}
	p := requested
	if p == types.PriorityUnset {
		p = key.DefaultPriority
	}
	if p > key.MaxPriority {
		p = key.MaxPriority
	}
	return p
}

// AllowModel reports whether key may use modelID (exact name or "*"). Callers
// resolving aliases should use AllowResolved so either the alias or its primary
// model ID grants access.
func AllowModel(key *APIKeySpec, modelID string) bool {
	return key != nil && modelID != "" && allowed(key.AllowedModels, modelID)
}

// AllowResolved reports whether key may use a resolved model: an allow-list entry
// naming the primary model ID covers all its aliases; naming an alias covers only it.
func AllowResolved(key *APIKeySpec, rm ResolvedModel) bool {
	if AllowModel(key, rm.ModelID) {
		return true
	}
	return rm.Alias != "" && AllowModel(key, rm.Alias)
}

// AllowService reports whether key may reach /upstream/<service> (exact name or "*").
func AllowService(key *APIKeySpec, service string) bool {
	return key != nil && service != "" && allowed(key.AllowedServices, service)
}

// AllowPin reports whether key may use X-Tarmac-Pin.
func AllowPin(key *APIKeySpec) bool {
	return key != nil && key.AllowPin
}

func allowed(list []string, name string) bool {
	return slices.Contains(list, Wildcard) || slices.Contains(list, name)
}
