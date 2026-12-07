package config

import (
	"slices"

	"github.com/danexpo/tarmac/internal/types"
)

// ResolvedModel is a requested model name mapped onto its logical model and alias settings.
type ResolvedModel struct {
	// ModelID is the primary (logical) model ID.
	ModelID string
	// Alias is the requested alias, or "" when the primary ID was requested.
	Alias string
	// Model is a copy of the logical model spec.
	Model types.ModelSpec
	// Envelope is the guaranteed envelope with ContextOverride applied.
	Envelope types.Envelope

	PinRecipe        string
	ContextOverride  int
	PriorityOverride types.Priority
	RoutingMode      types.RoutingMode
	ExtraRecipes     []string
	// QualityOrder is the model's implicit recipe preference order.
	QualityOrder []string
}

// CandidateRecipes returns the recipes this resolution may be placed on, in
// preference order: only PinRecipe when pinned, else QualityOrder followed by
// any ExtraRecipes not already listed.
func (r ResolvedModel) CandidateRecipes() []string {
	if r.PinRecipe != "" {
		return []string{r.PinRecipe}
	}
	out := slices.Clone(r.QualityOrder)
	for _, e := range r.ExtraRecipes {
		if !slices.Contains(out, e) {
			out = append(out, e)
		}
	}
	return out
}

// ApplyPriority applies the alias priority override, which may only lower the
// priority (DESIGN.md §5: "overridable downward by model alias").
func (r ResolvedModel) ApplyPriority(p types.Priority) types.Priority {
	if r.PriorityOverride != types.PriorityUnset && r.PriorityOverride < p {
		return r.PriorityOverride
	}
	return p
}

// ResolveModel maps a requested model name (primary ID or alias, exact match)
// onto its logical model.
func ResolveModel(cfg *CoordinatorConfig, requested string) (ResolvedModel, bool) {
	if cfg == nil || requested == "" {
		return ResolvedModel{}, false
	}
	if m, ok := cfg.Models[requested]; ok {
		return newResolved(requested, "", m, types.AliasSpec{}), true
	}
	for id, m := range cfg.Models {
		if al, ok := m.Aliases[requested]; ok {
			return newResolved(id, requested, m, al), true
		}
	}
	return ResolvedModel{}, false
}

func newResolved(id, alias string, m types.ModelSpec, al types.AliasSpec) ResolvedModel {
	m.ID = id
	env := m.Guaranteed
	if al.ContextOverride > 0 {
		env.Context = al.ContextOverride
	}
	rm := m.RoutingMode
	if al.RoutingMode != types.RoutingModeUnset {
		rm = al.RoutingMode
	}
	return ResolvedModel{
		ModelID:          id,
		Alias:            alias,
		Model:            m,
		Envelope:         env,
		PinRecipe:        al.PinRecipe,
		ContextOverride:  al.ContextOverride,
		PriorityOverride: al.PriorityOverride,
		RoutingMode:      rm,
		ExtraRecipes:     slices.Clone(al.ExtraRecipes),
		QualityOrder:     slices.Clone(m.QualityOrder),
	}
}
