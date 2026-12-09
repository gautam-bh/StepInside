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

- **2026-12-03 16:40 PT** — Back-wall search improved. Two new terms in
  `tip/auto_annotate.py`: `ray_contrast` (colour difference *across* each
  corner's room-edge ray, instead of edge crispness *along* it) and
  `stop_votes` (the inner endpoints of vanishing-point-converging line segments
  vote for where the back wall is). Both wired into `find_back_wall` and
  `auto_annotate_array`. **Mean IoU 0.508 → 0.630 over 11 scenes, with no
  regression on anything that already worked.** Last Supper 0.21 → 0.62, Night
  Cafe 0.11 → 0.63, School of Athens 0.30 → 0.56. All 27 annotation tests still
  pass (now ~4 min, was ~2).

- **2026-12-09 11:05 PT** — Pushed the two paintings that work to `main`
  (`95a0d9c`): Leonardo's *Last Supper* and Van Gogh's *Night Cafe*, plus the
  back-wall change, `scripts/eval_back_wall.py` and the NumPy 2 fix. Main's
  own benchmark is 7 scenes: **mean IoU 0.699 -> 0.831**. All 42 tests pass on
  that tree. The four harder paintings stay on this branch.
- **2026-12-09 12:40 PT** — Floor/side-wall junction tracer, the geometric
  idea: the junction is a ray *through* the vanishing point, so it is one
  unknown, and the back wall's bottom corners sit on the two rays. Traced as a
  **colour step**, not an edge (Van Gogh paints no line at the base of his
  bedroom wall but outlines the bed in black), with several candidate steps per
  column voting, so furniture cannot outvote it. New `tip/floor_junction.py`
  and `scripts/eval_floor_rays.py`: **14 of 22 rays within 80 px, median 49
  px**, essentially exact on the photographs and the synthetic room (hallway
  left -2 px, right +16 px).
  **Not wired into `find_back_wall`.** The confidence weight does not separate
  good rays from bad (the Night Cafe's right ray is 352 px wrong at weight
  0.92; St Augustine's right ray is 5 px right at 0.61), so as a score term it
  trades Arnolfini 0.18 -> 0.67 against the Night Cafe 0.63 -> 0.30, mean
  0.630 -> 0.636. Two rejection filters tried and neither separated them
  (inlier span; floor-colour match below the ray).

- **2026-12-09 15:30 PT** — Merged this branch into `main` (`48791e1`), after
  merging main's cutout overhaul (`45d3f90`) into it first. Conflicts resolved
  deliberately: the Last Supper and Night Cafe scenes/outputs/annotations are
  main's (its new detector's results stand), the gallery metadata and contact
  sheet are this branch's (all seven paintings). `tip/cutouts.py` and
  `scripts/annotate.py` verified byte-identical to main's. 42/42 tests pass.
  Main now has all seven paintings including the School of Athens.
- **2026-12-09 17:10 PT** — Why cutouts come out as fragments on paintings,
  on the `rounded-cutouts` branch. Measured, not guessed, with a new
  `scripts/eval_cutouts.py` (8 hand-read target boxes over the Night Cafe and
  the Last Supper).
  **Raw SAM is only part of it.** Sweeping the automatic generator on the
  Night Cafe: the current `points_per_side=24` gives 72 masks and a best
  box-IoU of 0.61 for the foreground chair, 0.24 for the right chair. Going to
  32 points lifts the right chair to 0.50. Loosening `pred_iou`/`stability`
  further (205 masks) and adding `crop_n_layers=1` (436 masks, 157 s) give
  **no further gain at all**.
  **The pipeline is the bigger part.** Prompting SAM directly on the same
  chair: box + the single centre point the grow step uses scores 0.35-0.56,
  *worse than the box alone* (0.58); four points spread over the part score
  **0.88**. A single point means "the thing containing this pixel", which on a
  painting is one brush stroke.
  Five places where a criterion that is right for a photograph is wrong for
  Van Gogh, all traced: (1) the single-point prompt; (2) `flat_extra` throws
  the chair's seat away with the shadows, since a seat seen from above is as
  flat and horizontal as one; (3) the "most stable answer, smallest among
  near-ties" rule - the chair's back alone scores 0.946 against 0.79-0.87 for
  the whole chair; (4) any SAM mask barely overlapping the seed is subtracted
  out; (5) only pieces 8-connected to the seed survive, and `_bridge` closes
  gaps straight down a column only, so a seat offset diagonally from a back
  can never be rejoined.
  Fixed 1, 2, 3 and 5. **End to end this is worth almost nothing: mean box-IoU
  0.537 -> 0.544 (-> 0.549 preferring the largest near-tie), 3 of 8 targets
  found whole either way, the foreground chair 0.34 -> 0.36.** Each fix is
  justified at the mechanism level and none regresses, but the chain is longer
  than the four links cut so far.

- **2026-12-09 19:20 PT** — The other two setups, both on `rounded-cutouts`.
  **Occluded footings (`occluded_frac`).** An object whose base is hidden
  behind a nearer one was placed at the depth of its lowest VISIBLE row, which
  is the occluder's outline rather than its own footing, so it landed too deep.
  Five of the Night Cafe's eleven cutouts are in that position (the bar's
  bottom is the billiard table's top edge across 63% of its width, cutout9
  across 84%). A correction pass now re-seats such an object `rest_depth`
  behind its occluder. Measured: 5 of 13 cutouts move, the bar from
  **6.9 m to 3.5 m**, just behind the billiard table at 2.9 m. `scripts/eval_cutouts.py`
  cannot see this - it scores silhouettes, not depth - so it shows in the
  rendered views instead.
  **Link 4 (`subtract_beyond`).** Subtracting a SAM mask now also requires it
  to extend beyond this object by at least half the object's own area, which
  is what the code's comment ("a cabinet behind a figure extends well beyond
  the figure") always described but never tested.
  **The chair is still not fixed, and the trace says why.** Seven filters,
  each independently preferring the fragment; the two that now block the
  correct mask are: "cut off by the image bottom across its width" (the whole
  chair runs off the canvas across more than 80% of its width, so even
  `max_cut=0.8` rejects it) and "flat on the floor (0% above it)" (the chair
  lies entirely over the floor plane, and `stands_up` says a thing that shape
  laid flat is not an implausible strip). Link 4 still trims it too: the
  seat's region belongs to a larger SAM mask that genuinely does extend
  beyond the chair.
  **Worth questioning the target.** That chair's feet are off the bottom of
  the canvas, so nothing in the picture says where it stands - its depth is
  undetermined, and filters 6 and 7 may be right to refuse it. It may be the
  wrong object to chase.
  Benchmark: 0.544 at the shipped defaults; 0.565 with `max_cut=0.8
  --grow-prefer large --stab-tie 0.30`, which also drops the Last Supper's
  table from 0.16 to 0.14. Those three are global, the benchmark covers two
  scenes, so the defaults stay conservative.

## In progress

- Nothing.

## Blocked

- **Van Gogh's bedroom floor cannot be diffusion-completed.** SD 1.5's safety
  checker flags the generated texture on every seed and prompt tried, and
  `tip.completion.inpaint` refuses to save a flagged output by design. The floor
  keeps the push-pull baseline; the rejected prompt is kept in
  `configs/van_gogh_bedroom_completion.json`. To unblock: either a different
  checkpoint, or an explicit opt-out in `load_pipeline` (which would need a
  deliberate decision, not a quiet flag).

## Open, ranked

1. **Decide whether an object cut off by the canvas should be a cutout at
   all.** The Night Cafe's foreground chair has its feet off the bottom of
   the picture, so its depth is undetermined; the two filters that now reject
   it ("cut off by the image bottom across its width", "flat on the floor")
   may be right. Either place such objects by an assumption that is stated,
   or drop them on purpose rather than by accident. This is the fork in the
   road for the cutout work; everything below it is cheaper.
2. **Widen `scripts/eval_cutouts.py` past two scenes.** `max_cut`,
   `grow_prefer` and `stab_tie` are shared with the hallway and the synthetic
   rooms, and the benchmark cannot see them, which is why the measurably
   better settings (0.565) are not the defaults.
3. **Validate a floor-junction ray.** The unused constraint is that the left
   and right rays must meet *at the vanishing point*. That is a check on
   whether a ray is the junction at all, which is what the weight is not.
   Would also feed VP refinement, now the bottleneck on the *School of
   Athens*.
4. **The Bedroom's evidence is present but outvoted.** Corrected
   2026-12-09: the base of the wall IS painted (a thin blue line between the
   table legs and past the chair) and 16 of 48 sampled columns put a colour
   step within 8 px of it -- but the table top and the table's lower rail
   each collect 24 of 48, and the rail is 4 px from the bottom edge the
   search picks. The right edge is behind the bed below y~270, and the wall
   is clipped by the top of the frame (two corner rays score ~0 through the
   `sqrt(visible/full)` factor). Three fixes measured and rejected, with the
   numbers, in README "Why *The Bedroom* is still wrong".
5. `find_deeper_boxes` invents nested corridor boxes inside a flat painted
   back wall.
6. The back-wall weights are fitted on 11 scenes, six of whose references are
   hand estimates. Worth re-fitting against real ground truth.

## Notes for whoever picks this up

- The paintings' room geometry is **by hand**; only the objects in them are
  automatic. The automatic back-wall search fails on every one of them, which is
  itself the result worth reporting (README, "Famous paintings").
- `data/annotations/mona_lisa.json` is deliberately a *failed* automatic
  annotation, kept as the negative control. There is no Mona Lisa scene.
