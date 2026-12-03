# PROGRESS

## Done

- **2026-12-03 12:45 PT** — Pulled `e099c0b` (Rishabh): diffusion + patch texture
  completion, hallway/painting completion demos, mask cleanup, known-region
  evaluation. Read through the new modules (`tip/completion.py`,
  `tip/patch_completion.py`, `tip/evaluation.py`) and scripts.
- **2026-12-03 12:50 PT** — Rebuilt the working environment from scratch on this
  machine: `.venv` on Python 3.12 (miniconda `py312`), `requirements.txt` +
  `requirements-diffusion.txt` + `segment-anything` + `torchvision`, and the SAM
  ViT-B checkpoint in `models/`. None of it was present.
- **2026-12-03 13:10 PT** — Added seven public-domain paintings to
  `data/images/`, from Wikimedia Commons at 1280 px: Van Gogh's *The Bedroom*
  and *The Night Café*, Van Eyck's *Arnolfini Portrait*, Leonardo's *Last
  Supper*, Raphael's *School of Athens* (cropped out of the Stanza wall around
  it), Velázquez's *Las Meninas*, and the *Mona Lisa*.
- **2026-12-03 13:20 PT** — Ran the fully automatic annotator on all seven.
  Result: the vanishing point is often right (on Christ's temple in the *Last
  Supper*), the back wall is wrong on all of them. Recorded as the honest
  automatic baseline.
- **2026-12-03 14:05 PT** — Set the room geometry by hand for six paintings
  (VP + back-wall rectangle, the editor's output written as JSON), then let the
  automatic solid / wall-box / SAM-cutout detectors run on top. All six built,
  rendered and added to the gallery.
- **2026-12-03 14:20 PT** — `scripts/render_views.py --move` scales the demo
  camera step per scene (the painted rooms run 2 m to 26 m deep), and drops a
  forward view that would land past the back wall. `scripts/build_site.py` now
  discovers rendered viewpoints instead of assuming the 0.3 m names.
- **2026-12-03 14:30 PT** — New `scripts/paintings_figure.py`; README updated
  for both the completion work and the paintings.
- **2026-12-03 15:10 PT** — Diffusion + patch completion on two paintings.
  *Arnolfini*: all five room faces (`scenes/arnolfini_completion`,
  `outputs/arnolfini_completion`). *The Bedroom*: three walls only
  (`scenes/van_gogh_bedroom_completion`). Both rendered four ways at four
  cameras; known texels preserved exactly (`checks.json`).
- **2026-12-03 15:25 PT** — Fixed `tip/auto_annotate.py:801`: `np.cross` on
  2-vectors was removed in NumPy 2 and broke `object_footprint`, which took
  `tests/test_annotation_tools.py` down in any fresh environment. Written out as
  an explicit 2-D determinant. All 27 tests pass again, as do the other four
  suites.

## In progress

- **Making the back-wall search work automatically on paintings.** Diagnosis is
  done and is solid; no fix yet. New: `scripts/eval_back_wall.py` scores the
  search against every saved annotation (IoU at that annotation's own VP).
  **Baseline: mean IoU 0.508 over 11 scenes, 5 of them above 0.7** - the photos
  and St Augustine are the 5; the six famous paintings are 0.08-0.30.

  Measured findings (experiments in the session scratchpad, not in the repo):
  1. The *search* is correct; the *objective* is wrong. The rectangle it picks
     beats the reference on all three terms at once (rays, side edges, split)
     on all six paintings, so no reweighting of those three can fix it.
  2. The objective is biased toward small rectangles, and only on paintings.
     Scaling the correct rectangle about the VP, the score peaks at k=1.0-1.2
     on the hallway and St Augustine (sharp) but at k=0.3-0.5 on the paintings,
     where the landscape is nearly flat. `_edge_terms` returns mean edge
     strength *per unit length*, so a short crisp furniture outline beats a long
     soft room corner - and paintings draw furniture crisply and corners softly.
  3. Masking the clutter the pipeline already detects (cutouts, solids) does
     NOT fix it: IoU stays 0.08-0.41. The decoys are not only the furniture.
  4. Two new signals each help partially and both trade against the cases that
     already work: line-termination votes (where VP-converging segments stop)
     reach mean 0.47 but drop St Augustine 0.99 -> 0.41; a 3-D (x1, x2, y1)
     top-edge search with a sqrt(width) factor reaches 0.514 but drops the
     hallway 0.88 -> 0.71.

  Next thing to try (from the user's suggestion, which the data supports - the
  top edge is the reliably visible one): find the ceiling/back-wall row, then
  get its horizontal extent by *tracking* the two ceiling/side-wall junctions
  outward with the existing `track_edge_line`, rather than by thresholding the
  row. Then take y2 from a room-height prior when the floor junction is hidden,
  gated on the top edge not sitting at the image border.

## Blocked

- **Van Gogh's bedroom floor cannot be diffusion-completed.** SD 1.5's safety
  checker flags the generated texture on every seed and prompt tried, and
  `tip.completion.inpaint` refuses to save a flagged output by design. The floor
  keeps the push-pull baseline; the rejected prompt is kept in
  `configs/van_gogh_bedroom_completion.json`. To unblock: either a different
  checkpoint, or an explicit opt-out in `load_pipeline` (which would need a
  deliberate decision, not a quiet flag).

## Notes for whoever picks this up

- The paintings' room geometry is **by hand**; only the objects in them are
  automatic. The automatic back-wall search fails on every one of them, which is
  itself the result worth reporting (README, "Famous paintings").
- `data/annotations/mona_lisa.json` is deliberately a *failed* automatic
  annotation, kept as the negative control. There is no Mona Lisa scene.
