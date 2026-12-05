package config

import (
	"errors"
	"fmt"
	"sort"
	"strings"

	"github.com/danexpo/tarmac/internal/types"
)

// VerifyGuaranteedEnvelopes cross-checks coordinator models against the known
// recipes (typically the union of recipes advertised by agents).
//
// Errors (joined) mean the configuration is wrong:
//   - a quality_order / pin_recipe / extra_recipes entry names a recipe that
//     serves a different model or a service;
//   - every implicit (quality_order) recipe is known and none satisfies the
//     model's guaranteed envelope (context, vision, tools).
//
// Warnings mean it cannot be proven right or an alias advertises more than its
// pinned recipe offers: unknown recipes (their node may be offline), an envelope
// not met by the recipes known so far, or a pinned alias whose effective context,
// vision or tools exceed the pinned recipe.
func VerifyGuaranteedEnvelopes(cfg *CoordinatorConfig, recipes map[string]types.RecipeSpec) (warnings []string, err error) {
	if cfg == nil {
		return nil, errors.New("nil config")
	}
	var errs []error
	ids := make([]string, 0, len(cfg.Models))
	for id := range cfg.Models {
		ids = append(ids, id)
	}
	sort.Strings(ids)

	// check returns the recipe when it is known and serves modelID.
	check := func(modelID, where, name string) (types.RecipeSpec, bool) {
		r, ok := recipes[name]
		if !ok {
			warnings = append(warnings, fmt.Sprintf("model %s: %s recipe %q is not defined on any known node", modelID, where, name))
			return r, false
		}
		if r.Model != modelID {
			what := "model " + r.Model
			if r.Model == "" {
				what = "service " + r.Service
			}
			errs = append(errs, fmt.Errorf("model %s: %s recipe %q serves %s", modelID, where, name, what))
			return r, false
		}
		return r, true
	}

	for _, id := range ids {
		m := cfg.Models[id]
		g := m.Guaranteed

		var unknown []string
		known := 0
		satisfied := false
		for _, name := range m.QualityOrder {
			r, ok := check(id, "quality_order", name)
			if !ok {
				if _, exists := recipes[name]; !exists {
					unknown = append(unknown, name)
				}
				continue
			}
			known++
			if satisfies(r.Capabilities, g) {
				satisfied = true
			}
		}
		if !satisfied {
			msg := fmt.Sprintf("model %s: guaranteed envelope (context %d, vision %t, tools %t) is not satisfied by any quality_order recipe",
				id, g.Context, g.Vision, g.Tools)
			switch {
			case len(unknown) > 0:
				warnings = append(warnings, msg+fmt.Sprintf(" known so far (unknown: %s)", strings.Join(unknown, ", ")))
			case known > 0:
				errs = append(errs, errors.New(msg))
			}
			// known == 0 with nothing unknown: every entry already produced a mismatch error.
		}

		aliases := make([]string, 0, len(m.Aliases))
		for a := range m.Aliases {
			aliases = append(aliases, a)
		}
		sort.Strings(aliases)
		for _, a := range aliases {
			al := m.Aliases[a]
			for _, extra := range al.ExtraRecipes {
				check(id, "alias "+a+" extra_recipes", extra)
			}
			if al.PinRecipe == "" {
				continue
			}
			r, ok := check(id, "alias "+a+" pin_recipe", al.PinRecipe)
			if !ok {
				continue
			}
			want := g
			if al.ContextOverride > 0 {
				want.Context = al.ContextOverride
			}
			if !satisfies(r.Capabilities, want) {
				hint := ""
				if r.Capabilities.Context < want.Context {
					hint = " (set context_override?)"
				}
				warnings = append(warnings, fmt.Sprintf(
					"model %s: alias %s advertises context %d, vision %t, tools %t but pinned recipe %q offers context %d, vision %t, tools %t%s",
					id, a, want.Context, want.Vision, want.Tools, al.PinRecipe, r.Capabilities.Context, r.Capabilities.Vision, r.Capabilities.Tools, hint))
			}
		}
	}
	return warnings, errors.Join(errs...)
}

func satisfies(c types.RecipeCapabilities, g types.Envelope) bool {
	return c.Context >= g.Context && (!g.Vision || c.Vision) && (!g.Tools || c.Tools)
}
