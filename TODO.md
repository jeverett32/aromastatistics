# Project TODOs

This backlog records future work, not currently supported behavior.

## Material palette and catalog

- [ ] Replace note-to-odor-label proxy bags with verified material identities
  and molecular structures where reliable data is available.
- [ ] Expand the material catalog beyond its current limited coverage,
  including properly sourced oud/agarwood materials.
- [ ] Add external provenance for material roles, positions, expected effects,
  trade-offs, and substitutions.
- [ ] Estimate note/material position and accord associations from the
  fragrance corpus, reporting support, Wilson intervals, and prevalence lift.
- [ ] Keep raw note statistics while adding explicitly authored semantic
  families such as oud/agarwood for pooled estimates.
- [ ] Separate CLI evidence into corpus evidence, proxy-model predictions, and
  authored perfumery constraints.
- [ ] Flag disagreements where a material strongly drives a model accord score
  without corresponding corpus enrichment; include leave-one-out contribution
  evidence.
- [ ] Require an empirical or sourced curated anchor before a material can
  satisfy specific targets such as oud.
- [ ] Move judgment calls such as `ambergris -> amber` into an auditable,
  provenance-bearing authored-constraints layer.
- [ ] Improve palette diversity and suppress or relabel “best additions” when
  every candidate reduces the objective.

## Validation

- [ ] Calculate empirical associations on training brands and test their
  stability on held-out brands.
- [ ] Add material-level accord audits, including regression coverage for
  known contradictions such as Cashmeran driving an oud score.
- [ ] Obtain independent material/formulation evidence where possible; the
  Fragrantica-derived corpus channel is not external validation of the mixture
  model.
