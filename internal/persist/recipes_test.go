package persist

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/danexpo/tarmac/internal/types"
)

func TestRecipeCachePersistsAndReloads(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "known-recipes.json")

	rc, err := NewRecipeCache(path, func(err error) { t.Errorf("unexpected save error: %v", err) })
	if err != nil {
		t.Fatalf("NewRecipeCache: %v", err)
	}
	if len(rc.Snapshot()) != 0 {
		t.Fatalf("expected empty snapshot, got %d", len(rc.Snapshot()))
	}

	rc.Update("node-a", map[string]types.RecipeSpec{
		"rec-1": {
			Name:  "rec-1",
			Model: "model-a",
			Capabilities: types.RecipeCapabilities{
				Context: 65536,
				Slots:   1,
			},
		},
	})

	info, err := os.Stat(path)
	if err != nil {
		t.Fatalf("expected persisted file: %v", err)
	}
	if perm := info.Mode().Perm(); perm != 0o600 {
		t.Fatalf("file perm = %o, want 0600", perm)
	}

	// Reload into a fresh RecipeCache
	rc2, err := NewRecipeCache(path, nil)
	if err != nil {
		t.Fatalf("reload NewRecipeCache: %v", err)
	}
	snap := rc2.Snapshot()
	if snap["node-a"]["rec-1"].Capabilities.Context != 65536 {
		t.Fatalf("reloaded recipe mismatch: %+v", snap)
	}
}
