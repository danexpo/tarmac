package persist

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"sync"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

// RecipesState holds last-seen node recipes persisted to disk so fleet
// inventory exports stay complete when intermittent nodes are asleep.
type RecipesState struct {
	Version   int                                     `json:"version"`
	UpdatedAt time.Time                               `json:"updated_at"`
	Nodes     map[string]map[string]types.RecipeSpec  `json:"nodes"`
}

// EmptyRecipes returns an initialized RecipesState.
func EmptyRecipes() RecipesState {
	return RecipesState{
		Version: CurrentVersion,
		Nodes:   map[string]map[string]types.RecipeSpec{},
	}
}

// RecipeStore reads and writes known-recipes.json atomically.
type RecipeStore struct{}

// Load reads path. A missing file yields an empty state and nil error.
func (RecipeStore) Load(path string) (RecipesState, error) {
	data, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return EmptyRecipes(), nil
	}
	if err != nil {
		return EmptyRecipes(), fmt.Errorf("persist: read %s: %w", path, err)
	}
	var st RecipesState
	if err := json.Unmarshal(data, &st); err != nil {
		return EmptyRecipes(), fmt.Errorf("persist: corrupt recipes state %s: %w", path, err)
	}
	if st.Version == 0 {
		st.Version = CurrentVersion
	}
	if st.Version > CurrentVersion {
		return EmptyRecipes(), fmt.Errorf("persist: %s has unsupported version %d (max %d)", path, st.Version, CurrentVersion)
	}
	if st.Nodes == nil {
		st.Nodes = map[string]map[string]types.RecipeSpec{}
	}
	return st, nil
}

// Save writes st to path atomically with 0600 permissions.
func (RecipeStore) Save(path string, st RecipesState) error {
	if st.Version == 0 {
		st.Version = CurrentVersion
	}
	if st.UpdatedAt.IsZero() {
		st.UpdatedAt = time.Now()
	}
	if st.Nodes == nil {
		st.Nodes = map[string]map[string]types.RecipeSpec{}
	}
	data, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return fmt.Errorf("persist: encode recipes: %w", err)
	}
	data = append(data, '\n')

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
		_ = tmp.Close()
		_ = os.Remove(tmpName)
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
		_ = os.Remove(tmpName)
		return fmt.Errorf("persist: close temp: %w", err)
	}
	if err := os.Rename(tmpName, path); err != nil {
		_ = os.Remove(tmpName)
		return fmt.Errorf("persist: rename into place: %w", err)
	}
	if d, err := os.Open(dir); err == nil {
		_ = d.Sync()
		_ = d.Close()
	}
	return nil
}

// RecipeCache tracks last-seen node recipes in memory and persists changes
// to disk when a path is configured.
type RecipeCache struct {
	mu      sync.RWMutex
	path    string
	store   RecipeStore
	nodes   map[string]map[string]types.RecipeSpec
	onError func(error)
}

// NewRecipeCache creates a cache optionally backed by path on disk.
func NewRecipeCache(path string, onError func(error)) (*RecipeCache, error) {
	rc := &RecipeCache{
		path:    path,
		nodes:   map[string]map[string]types.RecipeSpec{},
		onError: onError,
	}
	if path != "" {
		loaded, err := rc.store.Load(path)
		if err != nil {
			return rc, err
		}
		rc.nodes = cloneNodeRecipes(loaded.Nodes)
	}
	return rc, nil
}

// Update replaces a single node's known recipes and persists if anything changed.
func (rc *RecipeCache) Update(nodeID string, recipes map[string]types.RecipeSpec) {
	if nodeID == "" || recipes == nil {
		return
	}
	copied := cloneRecipesMap(recipes)
	rc.mu.Lock()
	if reflect.DeepEqual(rc.nodes[nodeID], copied) {
		rc.mu.Unlock()
		return
	}
	rc.nodes[nodeID] = copied
	snap := cloneNodeRecipes(rc.nodes)
	path := rc.path
	rc.mu.Unlock()

	if path != "" {
		if err := rc.store.Save(path, RecipesState{
			Version:   CurrentVersion,
			UpdatedAt: time.Now(),
			Nodes:     snap,
		}); err != nil && rc.onError != nil {
			rc.onError(err)
		}
	}
}

// MergeAll merges a node->recipes map into the cache and persists if changed.
func (rc *RecipeCache) MergeAll(byNode map[string]map[string]types.RecipeSpec) {
	if len(byNode) == 0 {
		return
	}
	rc.mu.Lock()
	changed := false
	for nodeID, recs := range byNode {
		if nodeID == "" || recs == nil {
			continue
		}
		copied := cloneRecipesMap(recs)
		if !reflect.DeepEqual(rc.nodes[nodeID], copied) {
			rc.nodes[nodeID] = copied
			changed = true
		}
	}
	var snap map[string]map[string]types.RecipeSpec
	if changed {
		snap = cloneNodeRecipes(rc.nodes)
	}
	path := rc.path
	rc.mu.Unlock()

	if changed && path != "" {
		if err := rc.store.Save(path, RecipesState{
			Version:   CurrentVersion,
			UpdatedAt: time.Now(),
			Nodes:     snap,
		}); err != nil && rc.onError != nil {
			rc.onError(err)
		}
	}
}

// Snapshot returns a deep copy of all known node recipes.
func (rc *RecipeCache) Snapshot() map[string]map[string]types.RecipeSpec {
	rc.mu.RLock()
	defer rc.mu.RUnlock()
	return cloneNodeRecipes(rc.nodes)
}

func cloneRecipesMap(in map[string]types.RecipeSpec) map[string]types.RecipeSpec {
	out := make(map[string]types.RecipeSpec, len(in))
	for k, v := range in {
		out[k] = v
	}
	return out
}

func cloneNodeRecipes(in map[string]map[string]types.RecipeSpec) map[string]map[string]types.RecipeSpec {
	out := make(map[string]map[string]types.RecipeSpec, len(in))
	for nodeID, recs := range in {
		out[nodeID] = cloneRecipesMap(recs)
	}
	return out
}
