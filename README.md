# StepInside

CS180 final project: turn a single interior photograph into a scene you can step into, moving a little sideways or forward and seeing objects shift against the walls behind them.

The starting point is **Tour Into the Picture** (TIP; Horry, Anjyo & Arai, SIGGRAPH 1997). The room is a textured box (back wall, floor, ceiling, left and right walls), and foreground objects are flat cutouts standing at their estimated depth. When the camera moves, it reveals regions the photo never saw. The project's research question is how to fill those: the first diffusion demo now fills rectified wall, floor and ceiling textures. A controlled comparison against inpainting the original photo directly remains to be implemented.

**Status:** TIP baseline working on the hallway scene: a chain of 7 boxes runs from the camera through the doorway to the corridor's end wall. Holes are shown, and a simple push-pull fill is available. Automatic annotation detects the vanishing point, the back wall, the deeper boxes down the corridor, room-aligned furniture (cabinets, desks) as 3D boxes, round objects (vases, extinguishers) as 3D surfaces of revolution, boxes fixed to the walls or ceiling (signs, alarm boxes, hanging signs) as thin 3D boxes, and pipes under the ceiling as 3D cylinders. All of it is classical computer vision with no hand input, and it also runs on a Renaissance painting (Carpaccio's *St Augustine*). An interactive editor lets you adjust the result. Seven famous paintings have now been through the same pipeline: the vanishing point is often right, the back wall almost never is, and with the room set in the editor the object detectors still work on paint ([Famous paintings](#famous-paintings)). Local diffusion and patch-copying comparisons, a known-region evaluation pilot, and a manually refined accessory-mask demo are available; see the completion sections below.

| Hand annotation (7 boxes) | Automatic annotation (4 boxes) | Novel views (top: holes in magenta, bottom: push-pull fill) |
|---|---|---|
| <img src="outputs/hallway/annotation.jpg" width="200"> | <img src="outputs/hallway/auto_annotation.jpg" width="200"> | <img src="outputs/hallway/contact_sheet.jpg" width="560"> |

Camera sweep with the simple fill: [`outputs/hallway/sweep.gif`](outputs/hallway/sweep.gif)

**Rectified faces.** Each face of the room is perspective-corrected and unfolded at true scale, with holes (no photo data) in magenta. The bulletin board and door become clean rectangles, and the missing regions become simple strips along each face's near edge. That is the case for completing holes in this rectified space rather than in the photo (`python scripts/face_textures.py data/annotations/hallway.json`):

<img src="outputs/hallway/faces_unfolded.jpg" width="820">

**Room-aligned objects.** Furniture that sits square to the room (cabinets, desks, shelves, beds) is detected automatically and becomes a solid box, not a flat cutout. Moving the camera shows its side and top from a new angle and reveals the floor and wall it hid, as holes (magenta). Shown on a synthetic test room with known geometry. The poster and door are correctly *not* detected (`python scripts/synthetic_demo.py`, then the usual pipeline):

<img src="outputs/furnished_room/objects_demo.jpg" width="820">

On the hallway photo, the one room-aligned object is the gray trash bin 27 m down the corridor. It's only about 18×39 px and tapered, too small for automatic detection, so it was added in the editor with `o`. Its depth comes from where its bottom meets the floor. Walking down the corridor, it stands out from the wall as a box and uncovers the floor and wall behind it.

<img src="outputs/hallway/trash_bin_object.jpg" width="820">

**Solids (surfaces of revolution).** Round objects with a vertical axis are found automatically and rebuilt as 3D lathe meshes. On the hallway both fire extinguishers are found, with no false positives and no hand input. The panels show the empty-room background predicted from the room geometry, the regions that differ from it, the traced silhouettes, and a novel view where the extinguishers stand off the wall and uncover holes (`python scripts/solids_figure.py data/annotations/hallway_auto.json`):

<img src="outputs/hallway/solids_auto.jpg" width="820">

**Wall boxes and ceiling pipes.** Things fixed to the walls or ceiling and pipes along the ceiling are also found automatically. On the hallway, the fire-extinguisher sign (10 cm out from the wall, 17 cm tall) and the strobe light (5 cm out) become small boxes standing off the right wall. Six pipes and rails become cylinders hanging just under the ceiling. Flat things (posters, the bulletin board's paper) correctly stay on the wall, since the photo shows no thickness for them. A sideways move shows the sign standing off the wall and the ceiling behind the pipes (`python scripts/wall_things_figure.py data/annotations/hallway_auto.json`):

<img src="outputs/hallway/wall_things_auto.jpg" width="820">

**Paintings.** The same automatic pipeline runs on Carpaccio's *Saint Augustine in His Study* (c. 1502, public domain) with no hand input. The vanishing point lands on the saint's desk. The back wall is the far wall with the altar niche, not the niche itself, which used to fool the edge-only search. No false corridor boxes are added behind it. The saint, his chair, the lectern and the dog stand up as cutouts on the floor, so moving the camera shows him in front of the cabinet and back wall rather than painted on them. The books and the seal on the floor stand up as small solids. Moving the camera shows the room hold together (`python scripts/annotate.py data/images/st_augustine.jpg --auto-only`, then `scripts/render_views.py`):

| Automatic annotation | Novel views (top: holes in magenta, bottom: push-pull fill) |
|---|---|
| <img src="outputs/st_augustine/auto_annotation.jpg" width="300"> | <img src="outputs/st_augustine/contact_sheet.jpg" width="520"> |

Six more paintings followed — Van Gogh's *Bedroom* and *Night Café*, van Eyck's *Arnolfini Portrait*, Leonardo's *Last Supper*, Velázquez's *Las Meninas* and Raphael's *School of Athens* — and they are where the automatic back-wall search stops working, because a table, a bed or a crowd hides the one edge it scores. With the room set by hand the rest of the pipeline carries on regardless, standing up the Arnolfini couple and the canvas in *Las Meninas*. The whole comparison is in [Famous paintings](#famous-paintings):

<img src="outputs/paintings/contact_sheet.jpg" width="820">

**Standing cutouts.** People and irregular furniture (neither room-aligned boxes nor round solids) become classic TIP billboards, found automatically. The room geometry decides *what* stands and *where*. Segment Anything only traces the outline, as the fallback for shapes classical tracing can't separate: a robed figure in a painting shares its colours with the walls and floor around it, so the empty-room background, per-surface colour models and GrabCut all fail on it. Details in step 7 below.

## Quick start

**Gallery.** The easiest way to see everything: one local page with every example. For each one you can walk around inside it in 3D, drag a slider between the input and its annotation, click through the novel views (holes or simple fill), and read the figures. `←`/`→` switch examples, `1`–`4` switch views.

```bash
python scripts/serve.py                  # builds site/examples.json, serves the repo, opens http://localhost:8000/site/
```

Any scene in `scenes/` shows up automatically. Titles and descriptions for known examples live in `scripts/build_site.py`.

```bash
pip install -r requirements.txt          # numpy, pillow, matplotlib, opencv-python-headless (GrabCut)
# optional, for standing cutouts (people, chairs): Segment Anything + its ViT-B checkpoint (375 MB, not in git)
pip install segment-anything torch
curl -L -o models/sam_vit_b_01ec64.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth

# 1. Build the scene (geometry + per-plane textures) for the viewer
python scripts/build_scene.py data/annotations/hallway.json

# 2. Interactive viewer: serve the repo root, then open the page
python -m http.server 8000
#    -> http://localhost:8000/viewer/?scene=hallway

# 3. Offline renders for figures (novel views, contact sheet, GIF)
python scripts/render_views.py data/annotations/hallway.json
python scripts/face_textures.py data/annotations/hallway.json   # rectified, unfolded faces with holes

# Tests
python tests/test_tip.py                 # geometry + rendering
python tests/test_annotation_tools.py    # auto-annotation (VP, back wall, deeper boxes, objects, solids) + editor, ~4 min
python scripts/eval_back_wall.py         # back-wall IoU against every saved annotation
```

**Viewer controls:** drag to move sideways and up/down · scroll or `W`/`S` to walk forward and back (go through the doorway and down the corridor) · `A`/`D` strafe · `Q`/`E` up/down · hold `Shift` to run · `Shift`+drag to look around · `F` toggles the simple fill · `C` and `V` switch to the patch-copy and diffusion fills on scenes that have them (clicking the fill that is already on shows the raw holes instead) · `G` toggles the foreground · `H` shows box edges · `Space` wiggles · `R` resets. Holes (no photo data) show in magenta.

## Adding a new scene

```bash
python scripts/annotate.py data/images/my_room.jpg      # auto-detect, then adjust in the editor
python scripts/show_annotation.py data/annotations/my_room.json -o outputs/my_room/annotation.png   # check it
python scripts/build_scene.py data/annotations/my_room.json
python scripts/render_views.py data/annotations/my_room.json    # novel views for the gallery
```

`annotate.py` first **detects the vanishing point, back wall and deeper boxes automatically** ([`tip/auto_annotate.py`](tip/auto_annotate.py)), then opens an editor seeded with the result:

| key / mouse | action |
|---|---|
| drag | move the vanishing point (red) or any box corner (squares) |
| `b` | add a box behind the last one: click its top-left, then bottom-right corner |
| `o` | add a room-aligned object: click its front face's top-left, then bottom-right corner, then drag the orange ◆ back handle to set its depth |
| `f` | outline a foreground object, `Enter` to finish |
| `Backspace` | undo (outline point → foreground object → room object → box) |
| `a` | re-run automatic detection (replaces VP, back wall, boxes and objects) |
| `s` / `q` | save / save and quit (refuses invalid annotations and says why) |

`--auto-only` skips the window and just saves the detection. Passing an existing `.json` reopens it for editing.

**How detection works:**
1. **Vanishing point:** edge pixels vote. Each strong edge pixel defines a line along its edge direction, and the VP is the point most of those lines pass through (coarse grid, then refined). Near horizontal and vertical edges are ignored, since they don't converge in one-point perspective.
2. **Back wall:** an exhaustive search over rectangles around the VP. A rectangle's four corners fix the four room-edge rays (floor/wall and ceiling/wall junctions). Each rectangle is scored by how consistently the image changes across those rays, from each corner out to the border, plus edge strength along its own sides. Running sums keep the 4D search fast.
3. **VP refinement:** the VP is searched jointly with the rectangle. Then each of the four room edges is tracked outward from its back-wall corner (strongest edge across the ray at every pixel), a straight line is RANSAC-fit to the track so clutter like the extinguishers is ignored, and the VP becomes the lines' least-squares intersection.
4. **Deeper boxes, by dynamic programming over where each box ends** (no fixed spacing). A box ending at depth Z_k starts at the previous box's depth Z_{k-1}, so its four floor/ceiling/wall edges run from its far corner out to Z_k/Z_{k-1} times as far from the VP. Its gain is:
   - the edge evidence summed along those four segments,
   - plus the edges of its end rectangle,
   - minus a fixed cost per box.

   Evidence is summed over length, so splitting a uniform corridor gains nothing. Boxes split only where a real boundary (door frame, step, end wall) shows up. Each box must:
   - contain the VP and sit inside the previous box;
   - keep a similar 3D size (at most 30% smaller or 10% bigger, similar proportions), which rules out door panels and posters;
   - end at a visible floor boundary with visible side edges, so a tile grout line isn't mistaken for a box end;
   - be at least 5% deeper and visibly inset on every side. Paper-thin boxes can't be told apart from the edge of an opening.

   Running sums along every corner's ray make each candidate box one lookup, so the whole search takes about 2 s.
5. **Room-aligned objects.** In one-point perspective, a box standing square to the room has:
   - a front face that's an upright rectangle (vertical sides, horizontal top and bottom), with its bottom on the floor below the VP;
   - a visible side (the one facing the VP) and, if it's below eye level, a top, whose edges run toward the VP and stop where the object ends.

   Candidates are pairs of vertical edge runs, with horizontal edges along the top and bottom. Each receding edge is followed toward the VP, counting only edges that run along it. The object ends at the median of where those edges stop.

   This rules out posters and doors on side walls (their top and bottom edges slant toward the VP), pictures on the back wall (nothing recedes), and the room's own openings (they contain the VP). Furniture edges can pose as room edges, so when objects are found, the back wall is searched again with their outlines masked out.

On synthetic rooms with known geometry, the VP is within about 5 px and the back wall within 4 px. On two synthetic corridors, one with even 1.5× steps and one with uneven 1.1× and 2.5× steps, the deeper boxes are within about 5 px. The earlier fixed-1.5×-step version misplaced the uneven case's first box by 45 px and added two fake boxes. On the hallway, the back wall is within 12 px of the hand annotation. Detection finds 2 boxes down the corridor: at the left-wall step (y = 736 vs. 740 by hand) and at the end wall (658 vs. 666). It doesn't split where I did by hand at y = 790, since there's no strong edge there. The VP comes out at (480, 615), where straight lines fit to the four room edges cross (they all meet within about 10 px). My hand-placed VP (492, 628) is about 15 px off. On two furnished synthetic rooms (a cabinet against the wall, a low box, a table straddling the center, and a wardrobe taller than eye level, plus a poster and a door as decoys), all 4 objects are found. Front faces are within 2 px and the back edges within 4 px (about 3% of the object's depth). There are no detections in the empty rooms, the corridors or the hallway. The hallway's only box-shaped object, the trash bin far down the corridor, is below the detector's size limit (it was added by hand, see above). This hasn't been tried on a real photo with furniture yet. Free-form foreground objects (people, plants, the extinguishers) are still outlined by hand in the editor.

You can also write the annotation JSON by hand (see [`data/annotations/hallway.json`](data/annotations/hallway.json)):

| field | meaning |
|---|---|
| `vanishing_point` | `[x, y]` pixel where the room's depth lines converge; must lie inside the back wall |
| `back_wall` | `[x_left, y_top, x_right, y_bottom]` rectangle of the first box's far wall |
| `segments` | optional further boxes, nearest first, each the `[x1, y1, x2, y2]` rectangle of its far end. Each must contain the VP, and its bottom must be closer to the VP than the previous one's |
| `focal_35mm` | 35mm-equivalent focal length (iPhone main camera ≈ 26) |
| `camera_height` | eye height in meters; sets the scene's scale |
| `objects[]` | room-aligned boxes on the floor: `{name, front: [x1, y1, x2, y2], back_y}`. `front` is the front face's rectangle (its bottom is where it meets the floor), and `back_y` is the image row where its far bottom edge meets the floor |
| `foreground[]` | `{name, polygon: [[x, y], ...], contact_y?}`; `contact_y` is the row where the object meets the floor (defaults to the polygon's lowest point) |

Good photos have one-point perspective (looking straight down the room), visible floor/wall/ceiling edges, sharp focus, and few reflective surfaces.

## How it works

```mermaid
flowchart TD
    IMG[/"Input photo or painting"/]

    subgraph ROOM["Room geometry · tip/auto_annotate.py"]
        direction TB
        VP["Vanishing-point candidates<br/>edge vote · LSD line segments ·<br/>floor distance points (also measure f)"]
        BW["Back wall<br/>exhaustive rectangle search:<br/>edge score + surface-split term"]
        D["Back-wall depth D<br/>floor sits 1.6 m below the camera"]
        DEEP{"Opening in<br/>the back wall?"}
        DOOR["Doorway → door-frame box<br/>+ corridor boxes (dynamic program)"]
        ONE["Single room box"]
        VP -->|"each candidate, refined jointly"| BW
        BW -->|"best fit wins"| D --> DEEP
        DEEP -->|yes| DOOR
        DEEP -->|no| ONE
    end

    subgraph THINGS["Things in the room"]
        direction TB
        BG["Empty-room background<br/>median along each surface's stripes"]
        PROP["Proposals<br/>pixels far from the background"]
        SOL["Round solids · tip/revolve.py<br/>GrabCut → symmetry axis →<br/>rim ellipses beat flat edges → lathe"]
        REL["Wall boxes · tip/relief.py<br/>box vs. flat silhouette fit"]
        TUBE["Ceiling pipes · tip/relief.py<br/>wedges through the VP in polar space"]
        OBJ["Furniture boxes · find_room_objects<br/>edges square to the room"]
        SAM["Standing cutouts · tip/cutouts.py<br/>SAM proposes → room geometry decides<br/>→ SAM regrows whole figure"]
        BG --> PROP
        PROP --> SOL
        PROP --> REL
        PROP --> TUBE
    end

    ANN[("Annotation JSON<br/>data/annotations/&lt;scene&gt;.json")]
    EDIT["Editor · scripts/annotate.py<br/>adjust by hand (optional)"]

    subgraph BUILD["Scene build · scripts/build_scene.py"]
        direction TB
        GEO["3D planes, boxes, lathes,<br/>cylinders, billboards"]
        TEX["Inverse-mapped textures<br/>per plane, front-on"]
        HOLE["Holes (alpha = 0)<br/>off-image · occluded · behind objects"]
        FILL["Push-pull fill baseline"]
        GEO --> TEX --> HOLE --> FILL
    end

    subgraph COMP["Hole completion · in the rectified texture space"]
        direction TB
        PATCH["Exemplar patch copy<br/>tip/patch_completion.py<br/>donors from the same surface"]
        DIFF["Stable Diffusion inpainting<br/>tip/completion.py<br/>one prompt per surface"]
    end

    SCN[("scenes/&lt;scene&gt;/scene.json + textures")]
    SCN2[("scenes/&lt;scene&gt;_completion/<br/>&lt;plane&gt;_patch.png · &lt;plane&gt;_diffusion.png")]
    EVAL["Known-region holdouts<br/>tip/evaluation.py · MAE/PSNR"]
    VIEW["three.js viewer<br/>walk into the picture"]
    RAY["NumPy ray-caster<br/>novel views, GIFs, tests"]
    SITE["Gallery site<br/>scripts/serve.py"]

    IMG --> VP
    IMG --> SAM
    DOOR --> BG
    ONE --> BG
    DOOR -.->|"seams, floor depth"| SAM
    ONE -.-> SAM
    SOL -.->|"avoid / replace"| SAM
    DOOR --> OBJ
    ONE --> OBJ
    OBJ --> ANN
    SOL --> ANN
    REL --> ANN
    TUBE --> ANN
    SAM --> ANN
    DOOR --> ANN
    ONE --> ANN
    EDIT <--> ANN
    ANN --> GEO
    IMG --> TEX
    FILL --> SCN
    SCN --> PATCH
    SCN --> DIFF
    PATCH --> SCN2
    DIFF --> SCN2
    SCN -.->|"hide a known patch,<br/>score the fill"| EVAL
    PATCH -.-> EVAL
    DIFF -.-> EVAL
    SCN --> VIEW
    SCN2 --> VIEW
    SCN2 --> RAY
    SCN --> RAY
    VIEW --> SITE
    RAY --> SITE
```

1. **Camera.** Pinhole camera at the origin with the vanishing point as the principal point (the classic TIP assumption), so the room's depth axis is the optical axis. Focal length comes from `focal_35mm` (26 mm unless measured, see below).
   - **Finding the vanishing point.** There are up to three candidates. One is a vote by strong edge pixels. Another is a vote by straight line segments (OpenCV's LSD) weighted by length, so a painting's brush strokes, cracks and carpet patterns count for little. The third is the painter's **distance-point construction** run backwards: square tiles laid at 45° have edges converging to two points on the horizon at VP ∓ f. Each tile family alone is a bundle of nearly parallel lines whose meeting point is poorly pinned. So (vx, vy, f) is fitted jointly: the two distance points plus the room's own receding lines at the VP, with segments weighted by length squared (short tile edges near the horizon have biased directions). This also *measures* the focal length instead of assuming one. On a synthetic room with diagonal tiles and a 35 mm lens it recovers the VP to within 1 px and f to within 2%. On Vermeer's *The Music Lesson* it puts the VP on the lady's sleeve, where Vermeer's pinhole has been found, with f ≈ 39 mm. Candidates that explain less than half the long-line evidence of the best one are dropped. Each remaining one is refined jointly with the back wall, without drifting off what the lines say, and the best back-wall fit wins.
2. **Boxes.**
   - **Finding the back wall.** Rectangles around the VP are scored by edge strength along their sides and the four room corners, plus a **surface-split** term. Every room surface except the back wall runs along the depth axis (a wall's paint and baseboard, the floor's boards), so along a ray from the VP the colour barely changes until the ray crosses onto the back wall. Each ray is fitted with two constant pieces split where it meets the rectangle, and the term is the colour variance this split explains, averaged over rays. A rectangle hugging a piece of furniture splits rays where nothing changes and leaves the real room corner inside one piece. In paintings, the corners are soft shading changes and the furniture outlines are crisp, so edges alone pick the furniture; the split term finds the room. Two further terms exist for the same reason, because on the paintings below the edge score alone is close to flat (scaling the correct rectangle about the VP changes it by about a fifth across a five-fold change of size, against a sharp peak on a photograph, so the search is reading noise). The gains are tabulated per ray and side position and summed with cumulative sums, so all ~10⁷ rectangles are still scored exhaustively. Deeper boxes are kept only when they are seen through an opening: a doorway, or a clear band of back wall around the first box. A niche or cupboard that fills the wall is not a corridor.
     - **Colour across the room edge** ([`ray_contrast`](tip/auto_annotate.py)). `ray_support` asks whether a crisp edge runs *along* each corner's room-edge ray. The two sides of a real room edge are two different surfaces, so instead this samples a parallel ray a few pixels to either side and takes the distance between the two mean Lab colours. It asks whether the ray separates a ceiling from a wall, rather than whether anybody drew a line there.
     - **Where the depth lines stop** ([`stop_votes`](tip/auto_annotate.py)). A line through the VP in the image is a line parallel to the room's depth axis in 3D, so it lies on a side wall, the floor or the ceiling, and it must end at the back wall. The inner endpoint of every VP-converging line segment is therefore a length-weighted vote for one back-wall edge. These segments are collected more loosely than the VP vote's, which deliberately drops near-horizontal lines: a room edge near the horizon *is* near-horizontal.
   - The back-wall rectangle is placed at depth `D`, chosen so the floor sits `camera_height` below the camera. Floor, ceiling and side walls run from the back wall toward the camera, out to where they leave the image ([`tip/geometry.py`](tip/geometry.py)). Each extra `segments` box continues behind the previous one. Automatically, the corridor boxes come from a dynamic program over box ends (`find_deeper_boxes`). It drops boxes thinner than 5% of the depth, so a doorway is found separately (`find_opening`): the largest rectangle in the back wall with a strong lintel edge clearly below the wall's top and jamb edges down to the floor. It becomes a door-frame box 3% of the room's depth deep, so the lintel and jambs are wall faces rather than being smeared onto the corridor ceiling. Its depth comes from its rectangle's bottom edge on the floor, and the previous back wall is split into bands around the opening, so the hallway becomes 7 boxes: room → door frame → 5 corridor stretches → end wall, about 49 m away.
3. **Textures.** For every texel on every plane, we find its 3D point, project it into the photo and sample bilinearly (inverse mapping, so there are no gaps). This removes the perspective distortion: each wall and floor becomes a flat, front-on image, which is where completion will happen. Texels that fall outside the photo, inside a foreground object, or where another plane hides this one in the photo (found with a plane-ID buffer from the input camera) get `alpha = 0`; these are the holes ([`tip/textures.py`](tip/textures.py)).
4. **Objects.** Each room-aligned object becomes a small box (front, sides, top, back) from its floor contact rows. Its faces are ordinary textured planes, so it hides what's behind it in the photo (those texels become holes) and moves with correct parallax.
5. **Solids.** Surfaces of revolution with a vertical axis (vases, bins, extinguishers) are a `solids` entry: a symmetric silhouette, one row per image row. A circle of radius r whose axis lies at horizontal distance D, in direction β, is seen between the rays at β ± α with sin α = r/D. So every silhouette row gives a radius once D is known. D comes from the floor (the lowest point is the near edge of the base) or from the side wall the object hangs on (its outer edge touches the wall). The solid becomes a lathe mesh (`Lathe` in [`tip/geometry.py`](tip/geometry.py); three.js `LatheGeometry` in the viewer). Its front is textured from the photo, and its unseen back is the front mirrored through the silhouette plane. The detector ([`tip/revolve.py`](tip/revolve.py), run by `auto_annotate`) is classical computer vision that builds on the room geometry:
   - **Empty-room background.** Room surfaces are stripes running along the room. A wall's paint and baseboard depend only on height, so each pixel's background is the median of its wall's colours at the same height within ±2 m along the wall. On the floor and ceiling the median runs across the room instead, because a floor object hides a long stretch of floor in depth but only its own width across. The median is taken twice, the second time without the cells the first pass flagged as objects. Near room seams, where the fitted geometry is a few pixels off, a floor pixel must also differ from the in-depth median, which knows where the baseboard is.
   - **Proposals.** Pixels far from that background (Lab distance) are opened and closed. Regions joined by thin bridges (door frames, baseboards) are split with a distance-transform marker growing step.
   - **Tracing.** OpenCV's GrabCut is seeded from each proposal: outlier pixels are "probably object", the rest of the box "probably background". It is a free-form 2D cut, so labels, straps and tags stay inside the object.
   - **Axes.** A mirror-colour symmetry score is computed for each candidate axis: mirrored pixels must both be object and have matching colour. Touching objects of different colours (the yellow and red extinguishers merge into one GrabCut mask) give separate peaks. The width on each row is the nearer side of the mask, so something merged onto one side (the hose, the neighbouring extinguisher) doesn't widen it.
   - **Room checks:** floor or wall mount, plausible real size, fit inside the room, image edges along both sides, sides that end together (a door receding along a side wall has its near side taller at both ends), and at least 16 px wide.
   - **Round vs. flat.** The top and bottom outline must match the projected rim ellipses better than the straight edges of a flat rectangle (horizontal, or receding to the VP). A straight line only counts if it stops at the object's sides; a background line that runs on behind it (the baseboard behind the extinguishers) does not.

   On the hallway (auto or hand room geometry) it finds exactly the two extinguishers in about 12 s at 800 px. On synthetic rooms it finds a floor vase and a wall-hung cylinder to within a few cm, with no false positives from doors, posters or furniture. Without OpenCV, `find_solids(..., proposals="seeds")` is a pure-NumPy fallback: mirrored colour-gradient edge pairs vote for axes, and a GrabCut-style loop with a symmetric-profile Viterbi in place of the graph cut traces them. It works on synthetic rooms, but not on cluttered photos.
6. **Wall boxes and pipes** ([`tip/relief.py`](tip/relief.py), run by `auto_annotate`). Both start from the same empty-room proposals as the solids.
   - **Wall boxes** (`reliefs`). A box fixed to a side wall or the ceiling shows a near face, parallel to the image and so a true rectangle, and a front face parallel to the wall, whose top and bottom edges recede to the VP. The near face's outer edge lies on the wall. A wall at distance W seen p px from the VP is at depth z = f·W/p, so that edge alone fixes the depth. Its inner edge then gives how far the box sticks out, and the front face's far edge gives its length along the wall. One model covers a sign sticking out of the wall (long out, short along), an alarm box (the reverse), and a sign hanging from the ceiling (the same, with the ceiling as the wall). Each proposal is traced with GrabCut and tried against two hypotheses, box and flat, each fitted by coordinate ascent on the IoU between the trace and its silhouette (the convex hull of the projected 3D box). The overlap pins the front corner only loosely, so the corner is then moved to the strongest real edge nearby. A box is kept only if it beats flat: either its silhouette fits clearly better, or the photo shows the near face's own outline (the corner edge, plus top and bottom edges running straight across rather than receding). The contact edge must border the wall it names. On a synthetic room with an alarm box, a wall sign, a hanging sign and a flat poster, the three boxes come back within 3 cm and the poster stays flat.
   - **Pipes** (`tubes`). A pipe along the depth axis has cross-section circles in planes z = const. Each projects to a circle, so the pipe is seen as a wedge between two lines through the VP with sin(half angle) = r/ρ, where ρ is the axis's distance from the optical axis. Touching the ceiling gives ρ, and so r. In a polar resampling about the VP, the pipe's edges are rays of constant angle. Each ray is scored by how much of the ceiling along it has a strong gradient across it. Neighbouring edge rays become a candidate when both edges are supported over the same long stretch and the inside differs in colour from the empty ceiling. It must also be smooth along its length (a cable tray's rungs are not), and edges must bound it on both sides at its full width. That width is measured in four stretches along the pipe, because real pipes drift slightly off the VP. On a synthetic room two pipes come back within 1 cm in position and radius. Pipes become `Cylinder` surfaces (three.js `CylinderGeometry`), with the unseen top mirrored from the visible underside.
7. **Foreground.** Each outlined object becomes a billboard parallel to the image plane. Its depth comes from where its bottom meets the floor. Like classic TIP, billboards draw on top of the box. Automatically ([`tip/cutouts.py`](tip/cutouts.py), run by `auto_annotate` when Segment Anything and its checkpoint are installed):
   - **Proposals.** SAM's automatic mask generator (ViT-B, CPU, about 25 s) proposes masks over the whole image.
   - **What stands in the room is decided by the geometry.** A mask is kept if its lowest point is on the floor in front of the back wall, at least a quarter of it rises above the floor into a wall's image region (a rug or a book lying flat stays flat), and stood up there it is 0.4–3.5 m tall. An object lying entirely on floor pixels can still stand (the dog): laid flat it would be a strip more than 2.5× longer in depth than it is wide, which a rug or a book is not. Pieces of the room itself are rejected: a mask whose bottom runs along a floor/wall seam across most of its width, or whose outline mostly follows the seams between room surfaces (a strip of wall), or whose bottom recedes along a wall (a door). A mask mostly inside a solid's silhouette is left to the solid; a solid that covers only part of a cutout's object (the dog's body without its head: a lathe can't hold a dog) is replaced by the cutout.
   - **Whole objects.** A kept mask is often a part (the saint's robe, below the desk that hides his waist). SAM is prompted again with a point at the part's centre and a box reaching up above it. Of its answers, the most stable one (least change between logit thresholds −1 and +1) that still covers the part wins: it is the whole figure, while the less stable answers leak into the cabinet behind him. Other objects SAM found on their own that extend well beyond the figure (the cabinet) are removed from it, then slivers. Something crossing the figure in front of it (the desk board across his waist) splits the mask; in each column where one piece lies directly above another, the gap is filled, since the occluder is in front of him anyway. The whole figure stands at its hem's floor contact.
   - On the hallway this adds nothing (the extinguishers are already solids, the walls are rejected); on Carpaccio's *St Augustine* it stands up the saint, his chair, the lectern and the dog.
8. **Rendering.** [`viewer/index.html`](viewer/index.html) uses three.js, with `setViewOffset` to reproduce the off-center principal point. [`tip/render.py`](tip/render.py) is a NumPy ray-caster that produces the same views for figures and tests. From the original camera it reproduces the input photo (checked in `tests/test_tip.py`).
9. **Simple fill baseline.** `push_pull_fill` fills holes from a weighted image pyramid. It gives smooth color with no texture or line continuation, the "simple filling" baseline from the proposal.
10. **Completion.** The holes are filled in the rectified texture space, where a wall is a front-on rectangle and the missing regions are simple strips, rather than in the photo. Two methods sit on top of the push-pull baseline: exemplar **patch copying** from fully observed patches of the same surface ([`tip/patch_completion.py`](tip/patch_completion.py)), and **Stable Diffusion 1.5 inpainting** ([`tip/completion.py`](tip/completion.py)). Both keep every observed texel exactly and write a second scene directory next to the original, so the viewer can switch between raw holes, push-pull, patch copy and diffusion at the same camera. See [First diffusion demo](#first-diffusion-demo), [Automatic hallway: patch copying vs diffusion](#automatic-hallway-patch-copying-vs-diffusion) and [Known-region evaluation](#known-region-evaluation-and-presentation-demos) below.

### Hallway scene numbers

`IMG_4484` from project 4, 1200×1600, f ≈ 1156 px. The front room is 2.6 m wide, 2.8 m tall, and spans 1.9–6.2 m in depth. The corridor behind it is about 2.5 m wide out to the end wall at about 49 m. Rendered at half resolution, the share of hole pixels per view is:

| view | holes |
|---|---|
| original | 0.2% (thin ring from the dilated foreground mask) |
| 0.3 m left / right | 11.5% / 13.4% |
| 0.3 m up | 9.9% |
| 1.5 m forward | 3.3% |
| 9 m forward (through the doorway) | 0.6% (but blurry: the far corridor is only a few hundred pixels in the photo) |

## Famous paintings

Seven more paintings joined Carpaccio's *St Augustine*, run through the same
pipeline as the hallway photo. The short version: **the vanishing point is often
close and the back wall almost never is.** The room geometry had to be set in
the editor for all six that work (the *Mona Lisa* has no room at all); every
object inside those rooms — the solids, the boxes on the walls, and the standing
cutouts — is still found automatically, by the same detectors as on the photo.

<img src="outputs/paintings/contact_sheet.jpg" width="900">

*Top: the original camera. Bottom: one step to the side. The step is scaled per
scene (`render_views.py --move`), because the rooms these paintings imply run
from a 2 m chamber to a 26 m hall.* Browse them with `python scripts/serve.py`.

### What the automatic annotator did

Run as `python scripts/annotate.py data/images/<name>.jpg --auto-only`:

| Painting | Automatic vanishing point | Automatic back wall | Why |
|---|---|---|---|
| Carpaccio, *St Augustine* | right | **right** | the floor meets the far wall in plain sight |
| Leonardo, *The Last Supper* | **(638, 361)**, on Christ's temple, where the fresco's own orthogonals converge | half its true width | the table hides the junction between the far wall and the floor, which is the edge the search scores |
| Van Gogh, *The Bedroom* | (341, 393), 34 px from the one used | the window shutters | Van Gogh's crisp dark outlines beat the room's own soft corners |
| Van Gogh, *The Night Café* | (242, 240), 74 px off | the doorway curtain | same, plus three invented corridor boxes behind it |
| Van Eyck, *Arnolfini Portrait* | (298, 1478), on the floor by the dog | a rectangle over the couple | no floor/wall junction is visible anywhere in the picture |
| Velázquez, *Las Meninas* | (463, 1258), on the Infanta's skirt | a rectangle over the Infanta | the back wall's base is hidden behind the figures |
| Raphael, *School of Athens* | (144, 160) | the Stanza's own doorway | the scan included the wall the fresco hangs on; see below |
| Leonardo, *Mona Lisa* | (254, 1327), on her dress | a rectangle over her torso | there is no room; nothing in the pipeline can say so |

The pattern is consistent: the back-wall search needs a visible floor-to-wall
junction, and in these paintings a table, a bed, a bench or a crowd stands in
front of it. The surface-split term that rescued the *St Augustine* back wall
(see [How it works](#how-it-works), step 2) is not enough on its own when the
junction is not merely soft but absent.

The *School of Athens* is a different failure and worth separating: the
Commons scan photographs the fresco *and* the Stanza wall around it, including a
real dark doorway at the lower left, and the detector dutifully annotated the
room the painting hangs in rather than the one Raphael painted. It is cropped to
the fresco in `data/images/school_of_athens.jpg`.

### What was set by hand, and what wasn't

The room is four numbers plus a rectangle — the editor's whole output. These are
the values in `data/annotations/<name>.json`:

| Painting | Vanishing point | Back wall | Implied room (w × h × depth) | Found automatically inside it |
|---|---|---|---|---|
| *St Augustine* | — (automatic) | — (automatic) | 9.7 × 6.0 × 12.0 m | 3 solids, 1 pipe, 4 cutouts |
| *The Last Supper* | 638, 361 | 405, 180, 870, 500 | 5.4 × 3.7 × 10.6 m | 1 solid, no cutouts |
| *The Bedroom* | 352, 361 | 195, 0, 760, 495 | 6.7 × 5.9 × 11.0 m | 1 solid, 4 cutouts |
| *The Night Café* | 294, 293 | 4, 2, 840, 350 | 23.5 × 9.8 × 25.9 m | 1 solid, 5 cutouts |
| *Arnolfini Portrait* | 645, 520 | 270, 50, 1150, 1150 | 2.2 × 2.8 × 3.2 m | 1 wall box, 2 cutouts |
| *Las Meninas* | 752, 868 | 185, 465, 960, 1040 | 7.2 × 5.3 × 9.9 m | 1 wall box, 4 cutouts |
| *School of Athens* | 440, 445 | 280, 225, 640, 595 (+1 box behind) | 3.8 × 3.9 × 13.0 m | 2 solids, 1 wall box, 6 cutouts |

Sizes are what the painting's own lines imply with the project's default 26 mm
lens and the eye 1.6 m above the floor. Only the *shape* is fixed by the
picture: the back wall's aspect ratio sets width against height, and `focal /
back-wall width` sets depth against width. `camera_height` just sets the scale,
so "23 m wide with the eye 1.6 m up" and "a 9 m café with the eye 0.6 m up" are
the same geometry.

A few things each painting taught:

- **Leonardo, *The Last Supper*.** The only one whose automatic vanishing point
  was good enough to keep unchanged: it lands on Christ's temple, where the
  painted orthogonals converge. The line-segment vote on its own puts it 11 px
  away, at (627, 365). With the back wall set at the coffered ceiling's
  far cornice, the rays out of the vanishing point run exactly along Leonardo's
  painted ceiling edges, which is a satisfying check on the construction. No
  apostle becomes a cutout, for the same reason the back wall failed: a cutout
  needs its lowest point on the floor, and nothing in the picture reaches the
  floor. The tablecloth therefore becomes the floor texture.
- **Van Gogh, *The Bedroom*.** The best-looking result after *St Augustine*.
  Both chairs and the bed stand up, and the step to the side opens the floor
  behind them. The implied room is 1.6× deeper than it is wide, against a real
  bedroom that was roughly square — the depth exaggeration people have always
  noticed in this painting, now as a number.
- **Van Gogh, *The Night Café*.** The strongest parallax in the set, and the
  worst geometry. The wall meets the floor only ~57 px below the horizon, so a
  single pinhole reads the room as 26 m deep. The billiard table does *not*
  stand up: no part of it reaches the floor in one piece.
- **Van Eyck, *Arnolfini Portrait*.** The smallest room here, 2.2 × 2.8 × 3.2 m,
  so its camera step is 0.15 m. The couple are found and stood up, and a small
  step slides them across the convex mirror while the window wall opens. Van
  Eyck's orthogonals famously do not meet in one point, so the vanishing point
  was simply placed at the mirror.
- **Velázquez, *Las Meninas*.** Put the vanishing point in the lit doorway and
  the geometry falls out plausibly: 7.2 × 5.3 m, 9.9 m deep. The canvas on its
  easel is found as a cutout and swings across the back wall as the camera
  moves, which is the single most convincing bit of parallax in the gallery.
- **Raphael, *School of Athens*.** A barrel-vaulted basilica pushed into two
  boxes: the near bay, then the far arch. The vault flattens onto a ceiling
  plane, and the colonnades flatten onto side walls. It is the clearest picture
  in this repo of where the box model gives out.
- **Leonardo, *Mona Lisa*.** The negative control, and it fails as it should:
  there is no room, and the detector puts a vanishing point on her dress and a
  "back wall" over her torso (`data/annotations/mona_lisa.json`, kept for that
  reason). No scene is built from it. A back-wall score is a goodness-of-fit,
  not evidence that a room is there; nothing in the pipeline can currently say
  "this is not an interior".

### Making the back wall automatic

Setting the room by hand is the honest description of the gallery above, so the
next question was whether the search could be fixed. `scripts/eval_back_wall.py`
scores `find_back_wall` by IoU against each saved annotation, at that
annotation's own vanishing point, so the back wall is measured on its own rather
than through the VP search.

The first thing that measurement showed is that **the search was not the
problem, the objective was**. On all six paintings the rectangle it picked beat
the reference on all three of its terms at once (corner rays, side edges,
surface split), so no reweighting of those three could ever have helped. Two
more diagnostics explain why:

- Scaling the *correct* rectangle about the vanishing point, the score peaks
  sharply at full size on the hallway and *St Augustine*, but on the paintings
  it peaks at 30–50% of the true size and the landscape is nearly flat. The
  search was finding the global maximum of a function that had no useful peak.
- Masking the clutter the pipeline already detects (cutouts, solids) does **not**
  fix it. The decoys are not only the furniture: `_edge_terms` scores mean edge
  strength *per unit length*, so any short crisp side beats a long soft one, and
  paintings draw furniture crisply and room corners softly.

So the two terms described in [How it works](#how-it-works), step 2 were added —
colour *across* each room-edge ray, and where the room's depth lines stop. Both
ask about surfaces and structure rather than about how crisply something is
drawn. Measured with `scripts/eval_back_wall.py`:

| scene | before | after |
|---|---:|---:|
| Leonardo, *The Last Supper* | 0.21 | **0.62** |
| Van Gogh, *The Night Café* | 0.11 | **0.63** |
| Raphael, *School of Athens* | 0.30 | **0.56** |
| Van Gogh, *The Bedroom* | 0.08 | 0.26 |
| Velázquez, *Las Meninas* | 0.08 | 0.10 |
| Van Eyck, *Arnolfini Portrait* | 0.23 | 0.18 |
| Carpaccio, *St Augustine* | 0.99 | 0.99 |
| Hallway (hand / auto / cleaned) | 0.88 | 0.88 |
| Synthetic furnished room | 0.93 | 0.93 |
| **mean IoU over 11 scenes** | **0.508** | **0.630** |

Nothing that already worked moved. End to end on the *Last Supper* the automatic
back wall is now `[405, 245, 883, 493]` against the `[405, 180, 870, 500]` set by
hand: both vertical edges essentially exact, the floor line within 8 px, and only
the ceiling line too low. That is the difference between a box around Christ's
head and the room.

Three honest limits on this result:

- The two weights were tuned on these eleven scenes, and six of the references
  are *my own hand estimates* of the room rather than ground truth. The large
  moves are real; the exact weights are fitted to this set.
- Half the paintings are still wrong. The *Arnolfini* and *Las Meninas* have no
  visible floor/wall junction anywhere and are painted dark, so neither new term
  has much to work with.
- The back wall is no longer always the bottleneck. On the *School of Athens* the
  automatic **vanishing point** now lands outside the fresco, and the deeper-box
  dynamic program invents nested corridor boxes inside a flat back wall. Those
  are different components.

The gallery scenes above still use the hand annotations, which remain better
than what the search produces.

### Where the floor meets the wall

The next idea tried was geometric rather than statistical: the floor/side-wall
junction is parallel to the room's depth axis in 3D, so in the image it is a
**ray through the vanishing point** — one unknown, its angle, not two. The back
wall's bottom corners are where those two rays stop running toward the VP and
turn horizontal. Find both rays and the 4-D rectangle search collapses to two
unknowns.

Finding the junction as an *edge* does not work, and the reason is the same one
that broke the original objective: in *The Bedroom* Van Gogh paints the base of
the wall as a change of colour with no line along it, and paints the bed in
front of it with a hard black outline. So [`tip/floor_junction.py`](tip/floor_junction.py)
traces it as a **colour step** instead. Each sampled column offers several
candidate steps and the rays vote, so furniture — which does not line up on a
ray through the vanishing point — cannot outvote the junction even where its
steps are stronger. (A first version took one 2-piece colour split per column;
large dark furniture dragged it off the junction, and the hallway's left wall
came out 568 px wrong. Several candidates per column fixed that to 2 px.)

`scripts/eval_floor_rays.py` crosses each ray with the reference back wall's
bottom edge and reports how far off the bottom corner lands:

| | left | right |
|---|---|---|
| Hallway (hand / auto) | **−2 / +7 px** | **+16 / +5 px** |
| Synthetic furnished room | **+4 px** | **−4 px** |
| Carpaccio, *St Augustine* | −55 px | **−5 px** |
| Van Eyck, *Arnolfini Portrait* | +52 px | **−41 px** |
| Leonardo, *The Last Supper* | −417 px | +78 px |
| Van Gogh, *The Bedroom* | +47 px | −139 px |
| Velázquez, *Las Meninas* | +395 px | +83 px |
| Van Gogh, *The Night Café* | +261 px | −352 px |
| Raphael, *School of Athens* | −215 px | +445 px |

14 of 22 rays land within 80 px, median error 49 px. On a photograph or the
synthetic room it finds the junction essentially exactly.

**It is not wired into the search**, because the confidence weight does not
separate the good rays from the bad: the Night Café's right ray is 352 px wrong
with a weight of 0.92, higher than St Augustine's right ray, which is 5 px
right. Added as a score term it therefore trades one painting for another —
*Arnolfini* 0.18 → **0.67**, the *Night Café* 0.63 → **0.30**, mean IoU 0.630 →
0.636, which is nothing. Two filters were tried on the rays and neither
separated them: how far the inliers span, and whether the side below the ray
matches the floor's own colour (the floor's colour varies too much across one
of these pictures).

What would make this usable is a check on whether a ray is the junction at all,
rather than a measure of how consistent it is. The two rays must also meet at
the vanishing point, which is an unused constraint and the natural next thing
to try — and the VP, not the back wall, is now the bottleneck on the *School of
Athens*.

### Why *The Bedroom* is still wrong

Worth stating plainly, since it is the clearest failure here. Its back wall is
`[195, 0, 760, 495]` by hand and the search picks `[212, 84, 412, 452]` at that
same vanishing point — the
left edge almost exact, the right edge 348 px short, around the window and
table instead of the room. Three things stack up:

- **The wall is clipped by the top of the frame.** `y1 = 0`, so two of its four
  corner rays leave the image immediately. Both ray terms scale by
  `sqrt(visible length / full ray length)`, so those corners score near zero —
  the right answer is penalised for being cut off. Averaging over the corners
  that *have* a ray instead of summing fixes that in principle, but it also
  lets border-hugging rectangles collect free evidence everywhere else: mean
  IoU falls 0.630 → 0.364, and no partial version of it helps (the hallways
  collapse before the paintings improve).
- **The right edge is visible for only half its length.** The corner at
  `x = 760` runs from the top of the frame to `y ≈ 270`, where the bed covers
  it. The side terms take the mean along the whole side, so it scores half.
  Scoring the *fraction* of the side carrying an edge instead, saturating at
  half, helps the hallways (0.88 → 0.96) and the *School of Athens*
  (0.56 → 0.69) but costs the *Last Supper* (0.62 → 0.21) and leaves the
  bedroom exactly where it was.
- **The bottom edge is visible, but the furniture's horizontals are stronger.**
  Van Gogh does mark the base of the wall, as a thin blue line between the
  table's legs and on past the chair. Sampling 48 columns across the wall's
  width and taking the six strongest colour steps in each, 16 of them put a
  step within 8 px of `y = 495`, so the evidence is real and spread over the
  whole width. But the table top (`y ≈ 387`) and the table's lower rail
  (`y ≈ 448`) each collect **24 of 48**, and the rail is 4 px from the bottom
  edge the search actually picks. The baseboard is not hidden; it is outvoted.

So the bedroom is not one bug, and it is not simply a case of missing
evidence: the room's own lines are all there in the paint, and two of the three
are measurable. They are just weaker, shorter or more clipped than the
furniture drawn in front of them, which is the same failure as the original
objective, one level down. The parts the search already gets right — the left
corner, the top of the right corner — are the parts where nothing competes.

### Reproduce

```bash
# the fully automatic attempt (what the table above reports)
python scripts/annotate.py data/images/last_supper.jpg --auto-only --no-cutouts

# the scenes in the gallery: open the saved annotation in the editor to see or
# change the room, then build and render
python scripts/annotate.py data/annotations/last_supper.json      # editor, s to save
python scripts/build_scene.py data/annotations/last_supper.json
python scripts/render_views.py data/annotations/last_supper.json --move 1.5
python scripts/paintings_figure.py                                # the contact sheet above
python scripts/serve.py                                           # gallery
```

`--move` scales every camera offset and the GIF sweep; the gallery was built
with 1.5 for the *Last Supper*, *The Bedroom* and *Las Meninas*, 0.5 for the
*Arnolfini Portrait*, and 3 for *The Night Café* and the *School of Athens*. A
forward view that would land past the back wall is skipped rather than rendered
as an all-magenta frame.

The paintings are public-domain scans from Wikimedia Commons, downloaded at
1280 px.

## First diffusion demo

The hand-annotated hallway now has Stable Diffusion 1.5 inpainting on its first
room's left wall, right wall, floor and ceiling. All other surfaces use the
existing push-pull baseline in diffusion mode. The completed surfaces are fixed
textures, reused across viewpoints. Geometry and source textures are unchanged.

### Show the precomputed result

```bash
python scripts/demo_diffusion.py --scene hallway_diffusion
```

This starts a local server and opens the viewer with diffusion enabled at a
0.3 m left offset. No model or torch installation is needed for playback. The
viewer still loads Three.js from its existing CDN, so it needs internet access.
Use the **Original / Left / Right / Up** buttons for repeatable viewpoints.
**F** selects simple fill; **V** selects diffusion. Click the active fill button
again to show the original holes. **Space** starts the camera wiggle.

Start with Left and alternate the fill modes: the missing strip on the left wall
includes the bulletin board and baseboard. Right shows the opposite wall.
The Up view's top strip and Right view's outer edge lie outside the existing
room mesh, so texture completion cannot cover them. Large camera movements still
expose the original TIP geometry and flat-cutout limitations.

### Reproduce inference

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-diffusion.txt
HF_HOME="$PWD/models/huggingface" .venv/bin/python scripts/complete_scene.py \
  scenes/hallway --out scenes/hallway_diffusion \
  --config configs/hallway_diffusion.json --device auto --resume
.venv/bin/python scripts/render_completion.py data/annotations/hallway.json \
  scenes/hallway_diffusion --out outputs/hallway_diffusion
```

For a fresh independent run, choose another output scene directory. `--planes
s0_right` limits a run to one surface. `--steps`, `--seed`, `--max-side`, and
`--device cpu|mps|cuda|auto` are available. Metal acceleration must be available to
the process; CPU works on the tested M3 Pro as well. The default uses 25 steps,
a maximum inference side of 512 pixels, guidance 6, and a stable per-surface seed.
The saved four-surface demo took 195 seconds of CPU inference in total on an
18 GB M3 Pro (excluding model loading and downloads).
The first download is several GB. `--dry-run` reports mask and image sizes without
loading a model or writing outputs.

The model is `stable-diffusion-v1-5/stable-diffusion-inpainting`, pinned to revision
`8a4288a76071f7280aedbdb3253bdb9e9d5d84bb`, using a DPM multistep scheduler.
See the [model card](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting)
and [Diffusers inpainting documentation](https://huggingface.co/docs/diffusers/using-diffusers/inpaint).
No model training or paid API is involved.

### Data and experiment boundaries

- `tip/completion.py`: physical-aspect resizing, white-for-hole masks, model
  loading and exact preservation of observed texels in the final composite.
- `scripts/complete_scene.py`: completes a copy of an exported scene and records
  prompts, seeds, model revision, settings and timings in `completion.json`.
  Resume checks source/settings fingerprints before reusing a result.
- `configs/hallway_diffusion.json`: prompts and inference-mask configuration.
  The right-wall inference mask uses expanded component rectangles to hide the
  removed objects' silhouettes. Final compositing still edits only original holes.
- `scenes/hallway_diffusion/completion_inputs/`: inference inputs, masks and raw
  generated outputs; `*_diffusion.png`: full-resolution composited textures.
- `outputs/hallway_diffusion/`: identical-camera raw/simple/diffusion comparisons,
  an animated camera sweep, and known-pixel preservation checks.

This is a first qualitative demo, not the proposal's completed experiment.
Prompts were tuned on this hallway. Generated content is plausible completion,
not recovered ground truth; seams and incorrect structure remain possible.
Original-image inpainting, held-out-view evaluation, and comparisons with other
single-image methods remain future work. `checks.json` measures preservation of
observed texture pixels, not reconstruction accuracy.

```bash
python tests/test_completion.py
python tests/test_tip.py
```


## Automatic hallway: patch copying vs diffusion

The automatic comparison uses `hallway_auto_completion`, based on the existing
`hallway_auto` scene. It preserves both rotational extinguisher meshes, reliefs,
ceiling tubes, room geometry, and all original textures. The older hand-annotated
billboard demo remains available with `--scene hallway_diffusion`.

```bash
python scripts/demo_diffusion.py
```

Use **F** for push-pull, **C** for patch copying, and **V** for diffusion. Clicking
an active fill mode reveals the raw holes. Use Original / Left / Right / Up for
identical camera positions; Box edges shows the meshes. The Foreground toggle
controls flat cutouts only, so it does not hide the automatic extinguisher meshes.
Only the first room's four major surfaces receive either new method. Every other
surface uses the same push-pull baseline across both completion modes.

### Reproduce the comparison

After installing `requirements-diffusion.txt` in a virtual environment:

```bash
.venv/bin/python scripts/complete_scene.py scenes/hallway_auto \
  --out scenes/hallway_auto_completion \
  --config configs/hallway_auto_completion.json --device cpu --resume
.venv/bin/python scripts/complete_patches.py scenes/hallway_auto_completion \
  --config configs/hallway_auto_completion.json
.venv/bin/python scripts/render_completion.py data/annotations/hallway_auto.json \
  scenes/hallway_auto_completion --out outputs/hallway_auto_completion
```

Patch copying uses fully observed donor patches from the same rectified surface,
matched by RGB error over the available target context. It fills boundary patches
first, feathers overlaps in synthesized regions, and favors similar vertical
positions on walls. The default patch is 25 pixels at a maximum working side of
512 pixels. This is a small exemplar-copying baseline, not a complete PatchMatch
or Criminisi implementation, and it does not use Poisson blending.

The right wall has a manually selected clean-plaster donor rectangle. Its
coordinates are in `donor_regions` in the config. Diffusion uses an expanded
`inference_regions` rectangle around the extinguisher area to suppress its
remaining silhouette during generation. These are different method-specific
conditioning choices: both methods use exactly the same original alpha holes for
final compositing, geometry and evaluation viewpoints. Both preserve every known
texture pixel exactly. Do not describe this as a completely untuned benchmark.

`patch_completion.json` records source hashes, donor coordinates for every copied
patch, settings and timings. `completion.json` records diffusion prompts, seed,
revision and timings. `outputs/hallway_auto_completion` contains four-mode images
at four identical viewpoints and known-pixel checks. These checks establish
preservation, not reconstruction accuracy; there are no held-out target photos.

The automatic scene's masks remove the extinguisher bodies from the wall, but
leave some hose/accessory pixels on it. Those observed pixels are deliberately
preserved by both methods, so ghost fragments can remain when the camera moves.
Mesh silhouettes, alignment errors, texture stretching, copied repetitions,
generation artifacts and uncovered geometry are still limitations. Completion
does not repair those geometry or segmentation issues.

```bash
python tests/test_patch_completion.py
python tests/test_completion.py
```


## Known-region evaluation and presentation demos

`outputs/holdout_evaluation` contains a fixed eight-mask pilot: nested 32x32 and
64x64 holes across four regions (plaster, bulletin board, floor, ceiling) of the
original automatic hallway. Inputs are resized to physical-aspect 512-side
textures. Hidden RGB is erased before all preprocessing and donor selection.
Only newly hidden, originally observed pixels contribute to MAE and PSNR.

```bash
.venv/bin/python scripts/evaluate_completion.py scenes/hallway_auto \
  --config configs/hallway_auto_completion.json --out outputs/holdout_evaluation
```

`experiment.json` freezes the cases, settings, input hashes, prompts and seeds.
Existing per-case outputs are reused; use a fresh output directory for a new
experiment. Outputs include per-case target/input/mask/prediction images,
`results.json`, `scores.csv`, and a contact sheet. Evaluation has no hand-selected
donor regions or rectangular inference masks; the diffusion mask is dilated by
4 pixels. It runs one seed per case and completes real holes as well as synthetic
holes, but scores only the synthetic holdouts.

Pooled pixel-weighted results on these eight masks:

| Method | MAE, 0-255 (lower) | PSNR dB (higher) |
| --- | ---: | ---: |
| Push-pull | 31.11 | 13.23 |
| Patch copy | 14.43 | 20.40 |
| Diffusion | 11.97 | 22.23 |

By individual-case MAE, push-pull wins 3 cases, patch copying wins 3, and diffusion
wins 2. Larger floor/ceiling gaps drive much of the pooled difference. Nested
masks overlap; these are not eight independent scenes. The image and prompts
were previously used in development. This is a descriptive pilot, not a claim of
general superiority, perceptual quality, novel-view accuracy, or recovered truth.

### Accessory mask cleanup

```bash
.venv/bin/python scripts/clean_hallway_masks.py
.venv/bin/python scripts/complete_scene.py scenes/hallway_auto_clean \
  --out scenes/hallway_clean_completion --config configs/hallway_auto_completion.json \
  --device cpu --resume
.venv/bin/python scripts/complete_patches.py scenes/hallway_clean_completion \
  --config configs/hallway_auto_completion.json
.venv/bin/python scripts/render_completion.py data/annotations/hallway_auto_clean.json \
  scenes/hallway_clean_completion --out outputs/hallway_clean_completion
```

Cleanup writes a new source scene and matching annotation. It refuses to overwrite
an existing cleaned source; skip that first command when using the saved scene.
The manually traced hose/tag polygons in `configs/hallway_accessories.json`, refined
with OpenCV GrabCut, remove
those pixels from right-wall/floor textures and retain them as three small planar
cutouts at the associated mesh depths. All 39 original surfaces, both rotational
extinguisher meshes and their textures remain unchanged geometrically. Room pixels
outside the new masks are preserved. The accessories are approximate cutouts, not
new volumetric meshes; thin cables, shadows and geometry alignment remain limits.
The Foreground toggle now hides those accessory cutouts, not the extinguisher bodies.
The default `scripts/demo_diffusion.py` opens this cleaned completion scene when present.

### Step inside the painting

```bash
.venv/bin/python scripts/complete_scene.py scenes/st_augustine \
  --out scenes/st_augustine_completion --config configs/st_augustine_completion.json \
  --device cpu --resume
.venv/bin/python scripts/complete_patches.py scenes/st_augustine_completion \
  --config configs/st_augustine_completion.json
.venv/bin/python scripts/render_completion.py data/annotations/st_augustine.json \
  scenes/st_augustine_completion --out outputs/st_augustine_completion
python scripts/demo_diffusion.py --scene st_augustine_completion
```

This completes five room faces while preserving the original painting geometry,
solids, tube and foreground cutouts. The large missing left-wall/ceiling regions
make it a qualitative extrapolation stress test; no painting ground-truth scores
are claimed. Original-image versus rectified-space inpainting is still a separate
unfinished experiment.

### Completing two more paintings

The same two completion methods were run on the hand-annotated *Arnolfini
Portrait* and Van Gogh's *Bedroom*. Between them they have the largest holes in
the repo, because a painting shows only what the painter chose to show:

| Arnolfini surface | size | texels the painting never shows |
|---|---|---:|
| left wall (the window) | 1041 × 1536 | 24.5% |
| back wall | 880 × 1100 | 39.3% |
| floor | 1536 × 1286 | 49.4% |
| ceiling | 970 × 407 | 84.5% |
| right wall (the bed) | 613 × 1376 | **99.96%** (359 known texels) |

```bash
.venv/bin/python scripts/complete_scene.py scenes/arnolfini \
  --out scenes/arnolfini_completion --config configs/arnolfini_completion.json \
  --device cpu --resume
.venv/bin/python scripts/complete_patches.py scenes/arnolfini_completion \
  --config configs/arnolfini_completion.json
.venv/bin/python scripts/render_completion.py data/annotations/arnolfini.json \
  scenes/arnolfini_completion --out outputs/arnolfini_completion --move 0.5
```

<img src="outputs/arnolfini_completion/comparison.jpg" width="820">

*Four cameras down, four fills across: raw holes (magenta), push-pull, patch
copy, diffusion. All five room faces are completed; every observed texel is
preserved exactly in all of them (`checks.json`).*

The two methods separate cleanly on the two biggest holes, and they separate in
opposite directions:

- **The ceiling (84.5% missing) is completion.** Van Eyck's beams repeat and
  real donors exist, so patch copying carries them straight across the gap.
  Diffusion, given the same hole, produces a lighter, plainer ceiling with one
  invented beam: a worse answer on a surface where copying is exactly right.
- **The right wall (99.96% missing) is not completion at all, it is
  extrapolation.** With 359 known texels there is nothing to copy from, so patch
  copying tiles the same scrap of red cloth with a visible join, and diffusion
  simply paints a new wall — red hangings and a piece of furniture that was
  never in the picture. The result is the most convincing-looking surface in the
  comparison and the least evidenced one, which is worth saying out loud: a fill
  that looks plausible is not a fill that is right, and nothing here distinguishes
  the two. There is no ground truth behind a painted wall.

On Van Gogh's *Bedroom* the ranking flips. The left wall is plain plaster, and
diffusion repaints it in something close to his brush direction, while patch
copying drags a copy of one of his framed prints into the strip. On the right
wall, where the hole runs off the edge of the picture, diffusion invents a
colourful object that is simply wrong.

<img src="outputs/van_gogh_bedroom_completion/comparison.jpg" width="820">

So neither method wins outright: copying is right where the surface repeats
(beams, planks), generating is right where it is plain (plaster), and both fail
the same way at the frame edge, where there is no context on either side. That
is a sharper statement of the project's question than the hallway gave, because
a painted room has far less observed surface to work from.

Two practical findings:

- **The Bedroom's floor cannot be completed at all.** Stable Diffusion 1.5's
  safety checker flags the generated texture on every seed and prompt tried, and
  `tip.completion.inpaint` refuses to save a flagged output, so the floor keeps
  the push-pull baseline and only the three walls are completed. Van Gogh's warm
  pink-brown impasto planks are a false positive the model will not be argued out
  of; the rejected prompt is kept in `configs/van_gogh_bedroom_completion.json`
  with a note.
- **Patch copying's cost scales with the hole, not the surface.** On the
  Arnolfini it took 1–4 s per surface, except that right wall, where filling
  almost everything needed 36,862 patches and 130 s — about six times the
  diffusion run for the same wall.

`--move` on `render_completion.py` scales its camera offsets the same way
`render_views.py` does, so the 2 m room and the 11 m one are both shown with a
step that reveals something.

## Walk mode

For the CS180 final demo I added a walk mode on top of the same viewer, after
the feedback that it should feel more like walking around inside the picture,
the way you would in a game.

```bash
python3 scripts/demo_walk.py
```

This opens a home page with every room. Click one, click the view, then use the
mouse to look and WASD to walk (Shift runs, Esc frees the mouse). F, C and V
switch between the simple, patch copy and Stable Diffusion fills, and clicking
the active fill again shows in magenta what the picture never showed. The
readout in the corner says how much of the current view is made up. The page
only serves files that are already in the repo, so it needs no model or GPU.
The walls, the furniture boxes, the round solids and the cutouts are solid, so
you can't walk through them. Cutouts that fit inside the room are depth tested
while walking, so a wall in front of one (a doorway's side) hides it.

**Extending the room past the frame.** `scripts/extend_room.py` continues the
first box's floor, ceiling and side walls toward the original camera and
1.5 to 2.5 m past it, then adds a front wall, so you can turn all the way
around. It works in texture space one strip at a time: SD 1.5 inpaints each
strip with the end of the previous one as context, and each strip is color
matched (mean and spread in CIE Lab) to the picture's own texels at that edge,
so the extension doesn't drift in color. The front wall is generated from the
edges of the walls around it, unfolded onto it. A face the picture never shows
at all can take the texture of a face it does show (the backs of the Backrooms
pillars and its front wall) or be generated whole from a prompt (the walls of
the Slippers' back room). SD 1.5 can't keep a regular pattern straight, so a
tiled floor can be mirrored past the frame instead (`tile`), and a surface can
start from the patch copy fill in both fills (`patch_planes`). Everything it
adds stays a hole in the raw textures, so hole view and the readout still count
it as made up. The settings for each room are in `configs/walk_extension.json`,
and each extended scene has an `extension.json` with the prompts, timings and
per strip drift.

```bash
.venv/bin/python scripts/extend_room.py scenes/poolrooms_completion \
  --out scenes/poolrooms_extended --config configs/poolrooms_completion.json --behind 2.5
```

| room | starts from | behind the camera | SD calls | SD time | largest strip drift (ΔE) | flagged |
|---|---|---:|---:|---:|---:|---:|
| Night Café | diffusion, patch copy floors and walls; floor mirrored | 2.5 m | 7 | 113 s | 0.4 | 4 |
| The Slippers | diffusion, patch copy floors and walls | 1.5 m | 27 | 1068 s | - | 1 |
| White Doors, Open Doors | diffusion, patch copy floors and walls; floor mirrored | 2.0 m | 15 | 347 s | 0.82 | 2 |
| Poolrooms | patch | 2.5 m | 6 | 111 s | 0.82 | 0 |
| Backrooms | patch | 2.5 m | 9 | 175 s | 1.99 | 0 |
| Las Meninas | diffusion, patch copy walls | 2.5 m | 10 | 195 s | 1.42 | 0 |
| Interior, Strandgade 30 | patch; floor mirrored | 1.5 m | 11 | 196 s | 0.31 | 1 |
| Music Lesson | diffusion | 2.5 m | 10 | 574 s | 7.29 | 0 |
| Grande Galerie | patch | 2.5 m | 9 | 164 s | 7.28 | 1 |
| School of Athens | diffusion | 2.5 m | 10 | 206 s | 0.94 | 0 |
| Saint Augustine | diffusion | 2.5 m | 8 | 161 s | 6.19 | 0 |

Times are on my M-series Mac with SD 1.5 on MPS in float32, while other jobs and apps were using memory, so treat them as rough.

**Which rooms.** The home page puts the demo set first: Saint Augustine, the
Slippers, White Doors, Open Doors, the Poolrooms, the Backrooms, Strandgade 30,
the Music Lesson, the Grande Galerie and our hallway photo. The Night Café and
Las Meninas walk from new annotations next to the original ones
(`data/annotations/*_walk.json`; the originals are unchanged). The automatic
cutouts missed most of the café's furniture and some of the figures, so those
were painted on the floor and walls and stretched as you walked, and the
Infanta's cutout started at her neckline, so her head stayed on the back wall.
In the walk versions I cut out the café's chairs and side tables (one card per
table group) and every figure in Las Meninas, each whole on one card. Where two
figures overlap, the nearer card keeps the pixels.

I also added rooms that a box fits well, all annotated by hand:

- Hubert Robert's *Project for the Transformation of the Grande Galerie of the
  Louvre* (1796): a gallery of paintings you can walk down. The vault's centre
  line and the far arches give the vanishing point, the floor lines along both
  walls give a gallery 5.3 times the eye height wide, and the figures' heads sit
  about two thirds of the way from the horizon to their feet, so the eye is about
  2.4 m up and the gallery about 12.7 m wide, close to the real one. It is four
  boxes of the same cross section (to 20, 40, 80 and 180 m) so the near walls keep
  their texture resolution, and nine cards stand up the visitors, the two statues
  and the painter's easel.
- Samuel van Hoogstraten's *View of an Interior (The Slippers)*: a room, a
  doorway and a second room, so three boxes. The diamond floor tiles are squares
  turned 45 degrees, so a tile's height over its width is (y - vy) / f, which
  gives the horizon and the focal length. At 1.6 m eye height the doorway then
  comes out 0.83 by 2.05 m and the table 0.9 m high. The table is a box and the
  chair a card. It's painted with a long lens (about 120 mm), so walk mode eases
  out to a 50 degree view once you start walking (`walk_fov` in
  `configs/walk_mode.json`).
- Hammershøi's *White Doors, Open Doors* (1905), an empty flat with two open
  doors and a second room. The doors set the horizon: with it at y = 244 the
  doorway, both open leaves and the far door all come out about 2.05 m tall.
  Nothing in it gives the depth cleanly, so the focal length is a normal 35 mm.
- Hammershøi's *Interior, Strandgade 30*: plain walls and a doorway into a
  second room. The vanishing point comes from the floorboards, and the eye
  level agrees with the door's height.
- *The Backrooms* and *The Poolrooms*, which are 3D renders by other people,
  not paintings. The Poolrooms focal length comes from its square floor tiles.
  Seven of its columns are round solids: three measured and four more placed on
  the grid the measured ones stand on. The water's reflections only look right
  from where the render was made, so as you walk away from that spot the pool
  fades over 1.5 m to plain water tiled from its calmest patch (`fade` in
  `configs/walk_mode.json`). The pool ladder is two cards, one per rail.

I took the Mona Lisa and the Arnolfini Portrait off the walk page (shallow
rooms with little to walk into), the Last Supper, whose end figures are painted
on its side walls, and the Bedroom: its bed doesn't follow the room's vanishing
point, so it only works as a flat card, and SD kept painting a new bed in the
hole it leaves. They still open in the normal viewer.

On plain walls, carpet and tiles SD 1.5 likes to invent things: it painted a
sink, a mirror, a window and neon stripes into the Hammershøi, Backrooms and
Poolrooms holes, grey fuzz over the Night Café's boards, white moulding behind
the Las Meninas figures and an ornamental frieze over the Open Doors doorway.
Patch copy repeats what is already there, so those surfaces start from it
(`"base": "patch"` or `patch_planes`), and the home page opens the Hammershøi,
the Backrooms, the Poolrooms and the Grande Galerie in patch mode. When
continuing a wall's edge pulls the floor's shapes up into the front wall (the
pool's edge), `front_whole` makes the front wall from its prompt alone.

**Limits.** Everything past the frame is a plausible guess, not what was there.
Cutouts are still flat cards: from the side the Las Meninas figures, the
café's table groups and Robert's visitors are cards, and a card can't show what
the figure in front hid (Velázquez has no legs from the side). Van Gogh's
perspective isn't consistent, so his rooms come out big: the Night Café is about
23 by 24 m at 1.6 m eye height. The Grande Galerie's vault is flat boxes, so its
curve is painted on the ceiling and the top of the walls, and the far boxes come
from a few hundred pixels of the painting, so they are blurry up close. The first
14 m of its left wall and 13 m of its right wall are outside the painting, and
the fill there came out as stretched stripes, so I refilled that part by
mirroring the nearest real bay of the wall (paintings, busts, consoles). It
reads as more of the same gallery, but it is a mirror of Robert's bay, not what
was really there. In the Slippers the floor behind the start now repeats its
own diamond period instead of mirroring. The rerun with the matching gilded
leather corridor walls was too slow while memory was full (the ceiling alone
took about 12 minutes), so I stopped it after the floor and the ceiling and only
swapped the floor in; the two corridor walls behind the start still don't
match. In the Music Lesson the carpet on the table hid the man's legs and the right
half of the chair, so from the side he stopped at the hips and the chair had one
leg. I had SD paint the hidden parts of both cut-outs on a flat green background
(three seeds each, 23 to 30 s a call on the Mac, one picked by eye), keyed the
green out, and kept only pixels that the carpet or the chair back hides, so the
original view is unchanged. The legs and the chair's right half are made up to
fit, not what Vermeer painted. On the Poolrooms the columns past the seventh are still
painted on the walls. SD 1.5 likes to paint new people next to painted ones:
the Music Lesson and Las Meninas extensions needed negative prompts on each
surface and a second run.

## Layout

```
tip/            library: annotations, geometry, textures (+ push-pull fill), renderer, export,
                auto_annotate (VP, back wall, deeper boxes, objects), revolve (solids: surfaces of
                revolution), relief (boxes on walls/ceiling, ceiling pipes), cutouts (standing
                billboards via SAM), editor (interactive annotation),
                completion (diffusion inpainting), patch_completion (exemplar patch copy),
                evaluation (known-region holdouts, MAE/PSNR)
scripts/        annotate.py · show_annotation.py · build_scene.py · render_views.py · face_textures.py
                synthetic_demo.py (furnished test room with known geometry) · solids_figure.py · wall_things_figure.py
                paintings_figure.py (contact sheet across the painting scenes)
                complete_scene.py (diffusion) · complete_patches.py (patch copy) · render_completion.py
                evaluate_completion.py · clean_hallway_masks.py · demo_diffusion.py · serve.py · build_site.py
                eval_back_wall.py (back-wall IoU against the saved annotations)
                demo_walk.py · extend_room.py (walk mode home page; room extended past the frame)
configs/        completion prompts, donor/inference regions and accessory masks, one JSON per demo
viewer/         three.js interactive viewer (loads scenes/<name>/scene.json); walk.js is walk mode, home.html its picker
site/           local gallery page; examples.json is generated by build_site.py
data/images/    input photos and paintings
data/annotations/  per-scene annotation JSON
scenes/<name>/  built scene: scene.json, <plane>.png (RGBA with holes), <plane>_filled.jpg,
                and for completed scenes <plane>_diffusion.png / <plane>_patch.png
outputs/<name>/ rendered figures
models/         SAM checkpoint and the diffusion cache (not in git)
tests/          test_tip.py (geometry/rendering) · test_annotation_tools.py (detection on synthetic rooms,
                corridors, furnished rooms + hallway; editor) · test_completion.py · test_patch_completion.py
                · test_evaluation.py
```

## Known limitations

- Assumes one-point perspective and box-shaped segments. Alcoves and side doors are flattened onto the walls.
- No lens-distortion correction. On the hallway the room edges are straight to within about 1–2 px (iPhones correct distortion in-camera). Also, radial distortion leaves lines through the image center straight, and TIP's room edges all run through the VP near the center. So even a 15% barrel distortion moves the detected VP by only about 2 px (tested on synthetic rooms). Distortion would only slightly warp wall textures near the photo borders. It would matter for fisheye/GoPro-style lenses or VPs far off-center.
- Foreground objects are flat cutouts. Big sideways moves reveal that they're cards. Only furniture square to the room becomes a 3D box and only upright round objects become solids; a turned chair or an angled desk stays a cutout.
- Solids are upright (no tilt), and a wall-hung solid is assumed to touch the wall. The yellow extinguisher hangs off a bracket and leans; with the auto room geometry the mount test calls it floor-standing, so it sits a few cm off. Small objects (under about 16 px wide at 800 px) are not judged.
- Wall boxes are axis-aligned boxes, so a V-shaped two-sided sign becomes its bounding box. Thickness is only measured where the photo shows it (a near face at least 2 px wide at 800 px); a paper poster or the glass bulletin board, whose near end is out of frame, stays flat on the wall. Objects touching each other in the photo (a sign hanging in front of a pipe) can merge into one proposal and be rejected.
- Pipes must run along the room's depth axis and touch the ceiling; cross pipes (along X) and pipes on hangers stay painted on the ceiling. The light fixture and cable tray are rejected, except that the tray's smooth side rail is taken as a pipe. Pipe widths come out about 20–30% thin on the hallway, where edges are soft at 800 px.
- Standing cutouts are flat cards at one depth, so the saint's desk, which reaches back to the wall, stays painted on the wall. Their outlines need Segment Anything (a learned model, the one exception to classical CV here); without it the step is skipped.
- Object detection needs the front face's outline to be mostly visible (not hidden behind something else). Its depth comes from the receding edges, so a box whose side matches the background in color can come out too shallow.
- The photo has no data close to the camera along the side walls, so even a small sideways step reveals large holes there (see the left/right views).
- The focal length is an assumption (26 mm equivalent) unless the floor shows diagonal tiles (distance points).
- Paintings: Carpaccio's *St Augustine* works end to end. On the six other paintings the room was set by hand; the back-wall search has since been improved (mean IoU 0.508 → 0.630, see [Making the back wall automatic](#making-the-back-wall-automatic)) but is still wrong on three of them, and the hand annotations remain better than what it produces. On Vermeer's *Music Lesson* the VP and focal length are right, but the back wall still comes out wrong (about half its true width): the right side of that room is out of frame, and the search only tries rectangles inside the image.
- Completion fills holes but does not repair geometry. A mesh silhouette, a misplaced cutout, a stretched texture or a mask that left part of an object on the wall all survive the fill, because every observed texel is preserved exactly by design.
- The completion prompts are written per scene and per surface, by hand. Diffusion also gets a hand-placed inference rectangle on the hallway's right wall and patch copying a hand-picked donor rectangle, so the two are not an untuned head-to-head benchmark.
- Stable Diffusion's safety checker refuses some perfectly ordinary textures. It rejects Van Gogh's bedroom floor on every seed tried, and the pipeline then refuses to save that surface rather than writing a black image.
- On a surface the picture barely shows (the Arnolfini's right wall is 99.96% hole), both methods are extrapolating, not completing. The output can look convincing and still be invented; nothing in the pipeline reports that difference.
- There is still no held-out-view evaluation. `checks.json` measures that known pixels were preserved, not that the fill is right, and the eight-mask pilot scores synthetic holes in one image whose prompts were tuned on it.

## Next steps

- [x] Solids on real photos: OpenCV GrabCut on room-background proposals, wired into `auto_annotate`
- [x] Wall boxes (signs, alarm boxes, hanging signs) and ceiling pipes, automatic and classical
- [x] Back wall on paintings (surface split, colour across the room edge, where
      the depth lines stop): mean IoU 0.508 → 0.630 over 11 scenes
- [ ] Tell a floor/wall junction ray from a spurious one — the two must meet
      *at* the vanishing point ([`tip/floor_junction.py`](tip/floor_junction.py))
- [x] Standing cutouts (people, chairs): geometry decides, SAM traces
- [x] Six more famous paintings end to end, with the room set by hand and the objects automatic
- [ ] Back walls that run out of frame (Vermeer's *Music Lesson*)
- [ ] Back walls whose floor junction is hidden by furniture or a crowd (every painting in the gallery): score the top edge and the side corners when the bottom one is missing
- [ ] Tell "no room here" from "a room I fitted badly" — the *Mona Lisa* currently gets a confident back wall
- [ ] Cutouts for things that do not reach the floor (the apostles behind the table, the billiard table)
- [ ] Cross pipes along X, door casings as frames, and splitting touching proposals
- [ ] Solids: tilted axes, and the SAM tracer for shapes GrabCut can't separate
- [ ] Diffusion inpainting on the rectified plane textures vs. on the original photo (the main experiment)
- [x] Eight-mask known-region reconstruction pilot on one hallway (not held-out-view evaluation)
- [ ] Photograph about 6 scenes, plus held-out nearby views for evaluation
- [x] Completion on two more paintings (Arnolfini, *The Bedroom*), where the holes are far larger than in the photo
- [ ] Hole/seam/line-continuity comparison: unfilled vs. push-pull vs. diffusion
- [ ] Decide between copying and generating per surface instead of per scene: copying wins where the surface repeats, generating where it is plain
