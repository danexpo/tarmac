// Package persist stores the coordinator's routing warmth (sticky session ->
// instance bindings and per-session output-length EWMAs) on local disk so a
// coordinator restart keeps sessions on their warm KV caches.
//
// Only hashed session keys, IDs and numbers are stored, never prompt or message
// text.
package persist

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sync"
	"time"
)

// CurrentVersion is the on-disk format version written by Save.
const CurrentVersion = 1

// StickyEntry binds one hashed session key to the instance holding its cache.
type StickyEntry struct {
	NodeID     string    `json:"node_id"`
	InstanceID string    `json:"instance_id"`
	Recipe     string    `json:"recipe"`
	LastUsed   time.Time `json:"last_used"`
}

// StickyState is the persisted routing warmth. It holds no prompt text.
type StickyState struct {
	Version        int                    `json:"version"`
	UpdatedAt      time.Time              `json:"updated_at"`
	Sticky         map[string]StickyEntry `json:"sticky"`
	SessionOutEWMA map[string]float64     `json:"session_out_ewma"`
}

// Empty returns a ready-to-use state at the current version.
func Empty() StickyState {
	return StickyState{
		Version:        CurrentVersion,
		Sticky:         map[string]StickyEntry{},
		SessionOutEWMA: map[string]float64{},
	}
}

// StickyStore reads and writes StickyState files. The zero value is ready to use.
type StickyStore struct{}

// Load reads path. A missing file yields an empty state and no error. Corrupt
// JSON or an unknown future version returns an error (with an empty state) so
// the caller can log a warning and start fresh.
func (StickyStore) Load(path string) (StickyState, error) {
	data, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return Empty(), nil
	}
	if err != nil {
		return Empty(), fmt.Errorf("persist: read %s: %w", path, err)
	}
	var st StickyState
	if err := json.Unmarshal(data, &st); err != nil {
		return Empty(), fmt.Errorf("persist: corrupt sticky state %s: %w", path, err)
	}
	if st.Version == 0 {
		st.Version = CurrentVersion
	}
	if st.Version > CurrentVersion {
		return Empty(), fmt.Errorf("persist: %s has unsupported version %d (max %d)", path, st.Version, CurrentVersion)
	}
	if st.Sticky == nil {
		st.Sticky = map[string]StickyEntry{}
	}
	if st.SessionOutEWMA == nil {
		st.SessionOutEWMA = map[string]float64{}
	}
	return st, nil
}

// Save writes st to path atomically: parent dirs are created 0700, the data goes
// to a 0600 temp file in the same directory, is fsynced, then renamed over path.
// A zero Version or UpdatedAt is filled in on the written copy.
func (StickyStore) Save(path string, st StickyState) error {
	if st.Version == 0 {
		st.Version = CurrentVersion
	}
	if st.UpdatedAt.IsZero() {
		st.UpdatedAt = time.Now()
	}
	if st.Sticky == nil {
		st.Sticky = map[string]StickyEntry{}
	}
	if st.SessionOutEWMA == nil {
		st.SessionOutEWMA = map[string]float64{}
	}
	data, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return fmt.Errorf("persist: encode: %w", err)
	}

	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return fmt.Errorf("persist: mkdir %s: %w", dir, err)
	}
	tmp, err := os.CreateTemp(dir, "."+filepath.Base(path)+".tmp-*")
	if err != nil {
		return fmt.Errorf("persist: create temp: %w", err)
	}
	tmpName := tmp.Name()
	cleanup := func() {
		tmp.Close()
		os.Remove(tmpName)
	}
	if err := tmp.Chmod(0o600); err != nil {
		cleanup()
		return fmt.Errorf("persist: chmod temp: %w", err)
	}
	if _, err := tmp.Write(data); err != nil {
		cleanup()
		return fmt.Errorf("persist: write temp: %w", err)
	}
	if err := tmp.Sync(); err != nil {
		cleanup()
		return fmt.Errorf("persist: sync temp: %w", err)
	}
	if err := tmp.Close(); err != nil {
		os.Remove(tmpName)
		return fmt.Errorf("persist: close temp: %w", err)
	}
	if err := os.Rename(tmpName, path); err != nil {
		os.Remove(tmpName)
		return fmt.Errorf("persist: rename into place: %w", err)
	}
	// Best effort: make the rename itself durable.
	if d, err := os.Open(dir); err == nil {
		d.Sync()
		d.Close()
	}
	return nil
}

// DebouncedSaver coalesces MarkDirty calls into background saves at most once
// per interval, and Flush writes any pending change synchronously (for graceful
// shutdown).
type DebouncedSaver struct {
	store    StickyStore
	path     string
	interval time.Duration
	snapshot func() StickyState
	onError  func(error)

	saveMu sync.Mutex // serializes saves; taken before mu

	mu       sync.Mutex
	dirty    bool
	timer    *time.Timer
	timerGen uint64 // invalidates a timer that already fired but was superseded
	lastSave time.Time
	closed   bool
}

// NewDebouncedSaver saves snapshot() to path after MarkDirty, at most once per
// interval (default 5s). snapshot must return a state the saver may encode
// without holding the caller's locks (e.g. a deep copy). onError, if non-nil,
// receives background save errors.
func NewDebouncedSaver(path string, interval time.Duration, snapshot func() StickyState, onError func(error)) *DebouncedSaver {
	if interval <= 0 {
		interval = 5 * time.Second
	}
	return &DebouncedSaver{
		path:     path,
		interval: interval,
		snapshot: snapshot,
		onError:  onError,
	}
}

// MarkDirty records a change and schedules a save. Cheap and safe to call often
// from any goroutine; it never blocks on disk I/O. No-op after Close.
func (d *DebouncedSaver) MarkDirty() {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closed {
		return
	}
	d.dirty = true
	if d.timer != nil {
		return
	}
	delay := time.Duration(0)
	if !d.lastSave.IsZero() {
		delay = d.interval - time.Since(d.lastSave)
		if delay < 0 {
			delay = 0
		}
	}
	d.timerGen++
	gen := d.timerGen
	d.timer = time.AfterFunc(delay, func() { d.fire(gen) })
}

func (d *DebouncedSaver) fire(gen uint64) {
	d.saveMu.Lock()
	defer d.saveMu.Unlock()
	d.mu.Lock()
	if gen != d.timerGen {
		// Flush cancelled this timer (or a newer one replaced it) after it fired.
		d.mu.Unlock()
		return
	}
	d.timer = nil
	if !d.dirty {
		d.mu.Unlock()
		return
	}
	d.dirty = false
	// Stamp before saving so a MarkDirty during the write waits a full interval.
	d.lastSave = time.Now()
	d.mu.Unlock()
	if err := d.saveLocked(); err != nil {
		// Keep the change pending (so Flush/Close still try it) and retry next interval.
		d.mu.Lock()
		d.dirty = true
		closed := d.closed
		d.mu.Unlock()
		if !closed {
			d.MarkDirty()
		}
		if d.onError != nil {
			d.onError(err)
		}
	}
}

// saveLocked runs with saveMu held.
func (d *DebouncedSaver) saveLocked() error {
	return d.store.Save(d.path, d.snapshot())
}

// Flush cancels any pending timer, waits for an in-progress save, and writes
// synchronously if there are unsaved changes.
func (d *DebouncedSaver) Flush() error {
	d.saveMu.Lock()
	defer d.saveMu.Unlock()
	d.mu.Lock()
	if d.timer != nil {
		d.timer.Stop()
		d.timer = nil
		d.timerGen++
	}
	dirty := d.dirty
	d.dirty = false
	if dirty {
		d.lastSave = time.Now()
	}
	d.mu.Unlock()
	if !dirty {
		return nil
	}
	if err := d.saveLocked(); err != nil {
		d.mu.Lock()
		d.dirty = true
		d.mu.Unlock()
		return err
	}
	return nil
}

// Close flushes pending changes and makes later MarkDirty calls no-ops.
func (d *DebouncedSaver) Close() error {
	d.mu.Lock()
	d.closed = true
	d.mu.Unlock()
	return d.Flush()
}
