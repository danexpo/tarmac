package config

import (
	"sync/atomic"
)

// Store holds the live coordinator config for lock-free reads and atomic hot reload.
// The zero value is ready to use and returns nil from Get until a config is stored.
type Store struct {
	p atomic.Pointer[CoordinatorConfig]
}

// NewStore returns a Store initialised with cfg (which may be nil).
func NewStore(cfg *CoordinatorConfig) *Store {
	s := &Store{}
	if cfg != nil {
		s.p.Store(cfg)
	}
	return s
}

// Get returns the current config. Callers must treat it as read-only.
func (s *Store) Get() *CoordinatorConfig {
	return s.p.Load()
}

// Swap installs cfg and returns the previous config.
func (s *Store) Swap(cfg *CoordinatorConfig) *CoordinatorConfig {
	return s.p.Swap(cfg)
}

// ReloadFromFile parses and validates path, then swaps it in. On any error the
// current config stays in place and the error is returned.
func (s *Store) ReloadFromFile(path string) (*CoordinatorConfig, error) {
	cfg, err := LoadCoordinatorConfig(path)
	if err != nil {
		return nil, err
	}
	s.p.Store(cfg)
	return cfg, nil
}
