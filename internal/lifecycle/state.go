package lifecycle

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sync"
	"time"
)

// StateVersion is the on-disk format version written by StateStore.
const StateVersion = 1

// LeaseRecord is a local CLI lease running in its own scope.
type LeaseRecord struct {
	ID        string    `json:"id"`
	UnitName  string    `json:"unit_name"`
	Owner     string    `json:"owner,omitempty"`
	Purpose   string    `json:"purpose,omitempty"`
	GPUs      []string  `json:"gpus,omitempty"`
	RAMGB     float64   `json:"ram_gb,omitempty"`
	StartedAt time.Time `json:"started_at"`
}

// PersistedState is the agent's local record of what it runs.
type PersistedState struct {
	Version   int                    `json:"version"`
	UpdatedAt time.Time              `json:"updated_at"`
	Instances map[string]Handle      `json:"instances"` // by InstanceID
	Leases    map[string]LeaseRecord `json:"leases"`    // by lease ID
}

// EmptyState returns a ready-to-use state.
func EmptyState() PersistedState {
	return PersistedState{Version: StateVersion, Instances: map[string]Handle{}, Leases: map[string]LeaseRecord{}}
}

// StateStore keeps PersistedState in one 0600 JSON file, replaced atomically.
type StateStore struct {
	path string
	mu   sync.Mutex
}

// NewStateStore stores state at path.
func NewStateStore(path string) *StateStore { return &StateStore{path: path} }

// Path returns the state file path.
func (s *StateStore) Path() string { return s.path }

// Load reads the state; a missing file is an empty state.
func (s *StateStore) Load() (PersistedState, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.load()
}

func (s *StateStore) load() (PersistedState, error) {
	raw, err := os.ReadFile(s.path)
	if errors.Is(err, fs.ErrNotExist) {
		return EmptyState(), nil
	}
	if err != nil {
		return PersistedState{}, fmt.Errorf("lifecycle: read state: %w", err)
	}
	st := EmptyState()
	if err := json.Unmarshal(raw, &st); err != nil {
		return PersistedState{}, fmt.Errorf("lifecycle: parse state %s: %w", s.path, err)
	}
	if st.Version != StateVersion {
		return PersistedState{}, fmt.Errorf("lifecycle: state %s: version %d, want %d", s.path, st.Version, StateVersion)
	}
	if st.Instances == nil {
		st.Instances = map[string]Handle{}
	}
	if st.Leases == nil {
		st.Leases = map[string]LeaseRecord{}
	}
	return st, nil
}

// Save writes st atomically (temp file + fsync + rename) with mode 0600.
func (s *StateStore) Save(st PersistedState) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.save(st)
}

func (s *StateStore) save(st PersistedState) error {
	st.Version = StateVersion
	st.UpdatedAt = time.Now().UTC()
	if st.Instances == nil {
		st.Instances = map[string]Handle{}
	}
	if st.Leases == nil {
		st.Leases = map[string]LeaseRecord{}
	}
	raw, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return err
	}
	dir := filepath.Dir(s.path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return fmt.Errorf("lifecycle: state dir: %w", err)
	}
	tmp, err := os.CreateTemp(dir, ".tarmac-state-*.tmp")
	if err != nil {
		return fmt.Errorf("lifecycle: state temp: %w", err)
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName) // no-op after a successful rename
	if err := tmp.Chmod(0o600); err != nil {
		tmp.Close()
		return err
	}
	if _, err := tmp.Write(append(raw, '\n')); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Sync(); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpName, s.path); err != nil {
		return fmt.Errorf("lifecycle: state rename: %w", err)
	}
	if d, err := os.Open(dir); err == nil {
		_ = d.Sync()
		d.Close()
	}
	return nil
}

// Update loads the state, applies fn and saves the result, under one lock.
func (s *StateStore) Update(fn func(*PersistedState)) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	st, err := s.load()
	if err != nil {
		return err
	}
	fn(&st)
	return s.save(st)
}

// ReAdopt is called once at agent start. It keeps every instance and lease
// whose systemd unit is still active (process driver: whose PID is alive with
// the recorded start-time signature), untouched, so in-flight turns keep
// running; drops records whose unit or process is gone (stopping any leftover
// so a failed scope frees its name and orphaned children of a dead process
// leader release the GPU); keeps external instances as-is; and saves and
// returns the result.
func (s *StateStore) ReAdopt(ctx context.Context, mgr *Manager) (PersistedState, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	st, err := s.load()
	if err != nil {
		return PersistedState{}, err
	}
	out := EmptyState()
	for id, h := range st.Instances {
		if mgr.UnitActive(ctx, h) {
			out.Instances[id] = h
			continue
		}
		_ = mgr.Stop(ctx, h)
	}
	for id, l := range st.Leases {
		unit := l.UnitName
		if unit == "" {
			unit = LeaseScopeUnit(l.ID)
		}
		if mgr.unitActive(ctx, unit, false) {
			out.Leases[id] = l
		}
	}
	if err := s.save(out); err != nil {
		return out, err
	}
	return out, nil
}
