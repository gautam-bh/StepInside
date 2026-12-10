"""Collect every built scene into site/examples.json (and thumbnails) for the gallery.

    python scripts/build_site.py      # run automatically by scripts/serve.py

An example is any folder in scenes/ with a scene.json. Its title and blurb come
from EXAMPLES below when listed there; anything else is discovered from disk:
the annotation (data/annotations/<scene>.json), the annotation drawing, the
novel views rendered by scripts/render_views.py, and extra figures.
"""

import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"

# Shown in this order; scenes not listed here follow, alphabetically.
EXAMPLES = {
    "st_augustine": dict(
        title="Saint Augustine in His Study",
        medium="Vittore Carpaccio, c. 1502 · tempera on canvas",
        kind="Painting",
        annotated="Automatic",
        outputs="st_augustine",
        blurb=(
            "A Renaissance painting turned into a room you can step into, with no hand input. "
            "The vanishing point lands on the saint's desk. The back wall is the far wall around the "
            "altar niche, found by checking that each room surface keeps one colour along rays from "
            "the vanishing point. The saint, his chair, the lectern and the dog stand up as cutouts on the floor, "
            "so moving the camera shows him in front of the cabinet and back wall, not painted on them."
        ),
    ),
    "hallway_auto": dict(
        title="Hallway",
        medium="iPhone photograph",
        kind="Photograph",
        annotated="Automatic",
        outputs="hallway_auto",
        annotation_image="outputs/hallway/auto_annotation.jpg",
        figures=[
            ("outputs/hallway/solids_auto.jpg",
             "Round objects: the empty-room background, what differs from it, the traced silhouettes, "
             "and a moved camera where both extinguishers stand off the wall."),
            ("outputs/hallway/wall_things_auto.jpg",
             "Wall boxes and ceiling pipes: the sign and strobe become thin boxes, six pipes become cylinders."),
        ],
        blurb=(
            "The whole pipeline, untouched by hand. Vanishing point, back wall, the doorway and three "
            "corridor stretches behind it, both fire extinguishers as 3D solids, the sign and strobe "
            "as boxes on the wall, and six pipes hanging under the ceiling."
        ),
    ),
    "hallway": dict(
        title="Hallway, by hand",
        medium="iPhone photograph",
        kind="Photograph",
        annotated="By hand",
        outputs="hallway",
        figures=[
            ("outputs/hallway/faces_unfolded.jpg",
             "Every face of the room, perspective-corrected and unfolded at true scale. Holes (no photo data) in magenta."),
            ("outputs/hallway/trash_bin_object.jpg",
             "The trash bin 27 m down the corridor, added in the editor, standing out from the wall as a box."),
        ],
        blurb=(
            "The reference annotation, made in the editor: seven boxes from the camera through the "
            "doorway to the corridor's end wall, about 49 m away. The extinguishers are flat cutouts "
            "here, which is how classic Tour Into the Picture handles foreground."
        ),
    ),
    "furnished_room": dict(
        title="Furnished room",
        medium="Synthetic test room, known geometry",
        kind="Synthetic",
        annotated="Automatic",
        outputs="furnished_room",
        figures=[
            ("outputs/furnished_room/objects_demo.jpg",
             "Furniture square to the room becomes solid boxes; the poster and the door correctly do not."),
        ],
        blurb=(
            "A rendered room whose true geometry is known, used to test the detectors. Both pieces of "
            "furniture are found as 3D boxes; moving the camera shows their sides and the floor they hid."
        ),
    ),
}

# More paintings (images from Wikimedia Commons, see data/images/paintings_sources.json).
# How each was annotated: "Automatic" (no hand input), "Back wall fixed by hand"
# (VP and back-wall corners from configs/hand_fixes.json, everything else
# re-detected automatically), or a failed automatic run kept for the record.
AUTO = "Automatic"
HAND = "Back wall fixed by hand"
FAIL = "Automatic · poor fit"
HAND_NOTE = (" The automatic search picked the wrong back wall here, so the vanishing point and back-wall corners "
             "were set by hand (configs/hand_fixes.json); objects and cutouts were then re-detected automatically.")
FAIL_NOTE = (" Kept as a failure case: the automatic result doesn't match the painting's space, which a single "
             "box room can't represent well.")
PAINTINGS = {
    # name: (title, artist and date, annotated, blurb)
    "de_hooch_linen": ("Interior with Women beside a Linen Chest", "Pieter de Hooch, 1663", AUTO,
                       "Found with no hand input: the two women, the basket and the child stand up as cutouts, "
                       "and the doorway at the right opens onto the street."),
    "durer_st_jerome": ("Saint Jerome in His Study", "Albrecht Dürer, 1514 · engraving", AUTO,
                        "Found with no hand input. The vanishing point sits far to the right of center, "
                        "and the engraving's fine hatching doesn't throw off the line search."),
    "annunciation_crivelli": ("The Annunciation, with Saint Emidius", "Carlo Crivelli, 1486", AUTO,
                              "A street rather than a room, found with no hand input: the street is the box, "
                              "and its far arch is the back wall."),
    "flagellation": ("The Flagellation of Christ", "Piero della Francesca, c. 1455–60", AUTO,
                     "Found with no hand input. Piero's loggia is a carefully constructed perspective space, "
                     "and the back wall lands around Christ at the column."),
    "caillebotte_floor_scrapers": ("The Floor Scrapers", "Gustave Caillebotte, 1875", AUTO,
                                   "Found with no hand input, despite the steep downward view: the horizon is near "
                                   "the top of the canvas."),
    "st_ursula": ("The Dream of Saint Ursula", "Vittore Carpaccio, 1495", HAND,
                  "Carpaccio again, a bedroom this time. The vanishing point is near the right edge, which is "
                  "why the left wall looks so large." + HAND_NOTE),
    "hammershoi_open_doors": ("Open Doors", "Vilhelm Hammershøi, 1905", HAND,
                              "A wall seen straight on, with a deeper box through the doorway into the next room." + HAND_NOTE),
    "hammershoi_strandgade": ("Interior, Strandgade 30", "Vilhelm Hammershøi, 1900", HAND,
                              "A wall seen straight on; the reading woman stands up in front of it." + HAND_NOTE),
    "antonello_st_jerome": ("Saint Jerome in His Study", "Antonello da Messina, c. 1475", HAND,
                            "A study built inside a large hall, seen through a stone arch. The horizon is low, "
                            "found from the spacing of the floor tiles." + HAND_NOTE),
    "van_gogh_bedroom": ("The Bedroom", "Vincent van Gogh, 1888–89", HAND,
                         "Van Gogh's room is not rectangular and its perspective is deliberately skewed, so the "
                         "box is only an approximation." + HAND_NOTE),
    "carpaccio_birth_virgin": ("The Birth of the Virgin", "Vittore Carpaccio, c. 1504–08", HAND,
                               "The ceiling beams converge far to the left." + HAND_NOTE),
    "vermeer_music_lesson": ("The Music Lesson", "Johannes Vermeer, c. 1662–65", HAND,
                             "The vanishing point lands on the woman's sleeve, where Vermeer's pinhole has been "
                             "found; the back wall was set by hand and the figures and carpeted table cut out "
                             "with SAM box prompts." + HAND_NOTE),
    "hoogstraten_corridor": ("View of a Corridor", "Samuel van Hoogstraten, 1662", HAND,
                             "A trompe-l'oeil corridor: the near room, then two deeper boxes through the doorways." + HAND_NOTE),
    "las_meninas": ("Las Meninas", "Diego Velázquez, 1656", FAIL, "The dark room defeats the edge search." + FAIL_NOTE),
    "school_of_athens": ("The School of Athens", "Raphael, 1509–11", FAIL,
                         "The fresco's painted frame and vaults pull the search to the edge." + FAIL_NOTE),
    "arnolfini": ("The Arnolfini Portrait", "Jan van Eyck, 1434", FAIL,
                  "The figures fill the room, and van Eyck's perspective has several vanishing points." + FAIL_NOTE),
    "van_gogh_night_cafe": ("The Night Café", "Vincent van Gogh, 1888", FAIL, "Strong brushwork misleads the line search." + FAIL_NOTE),
    "saenredam_bavo": ("Interior of St Bavo, Haarlem", "Pieter Saenredam", FAIL,
                       "A church nave with arcades is far from a box." + FAIL_NOTE),
    "ideal_city_urbino": ("The Ideal City", "Anonymous, c. 1480–90, Urbino", FAIL,
                          "The vanishing point is right, but the piazza is open space, so the box is just a "
                          "flat street front." + FAIL_NOTE),
}
_good = {k: v for k, v in PAINTINGS.items() if v[2] != FAIL}
_fail = {k: v for k, v in PAINTINGS.items() if v[2] == FAIL}
_entry = lambda t, m, a, b: dict(title=t, medium=m, kind="Painting", annotated=a, blurb=b)  # noqa: E731
_fill = "Holes filled · press V for diffusion, C for patch copy, F for simple fill"
COMPLETIONS = {
    "st_augustine_completion": dict(title="Saint Augustine, holes filled", medium="Vittore Carpaccio, c. 1502",
                                    kind="Painting", annotated=_fill,
                                    blurb="The same painting with the hidden parts of five room surfaces filled: "
                                          "Stable Diffusion inpainting and patch copying, compared with the simple fill. "
                                          "Every original pixel is kept; only the holes are filled."),
    "de_hooch_linen_completion": dict(title="de Hooch, holes filled", medium="Pieter de Hooch, 1663",
                                      kind="Painting", annotated=_fill,
                                      blurb="Back wall and foreground objects fixed by hand, then the hidden parts of "
                                            "the room filled by diffusion and patch copying."),
    "hoogstraten_corridor_completion": dict(title="Hoogstraten, holes filled", medium="Samuel van Hoogstraten, 1662",
                                            kind="Painting", annotated=_fill,
                                            blurb="Back wall and foreground objects fixed by hand, then the hidden "
                                                  "parts of the corridor filled by diffusion and patch copying."),
    "vermeer_music_lesson_completion": dict(title="The Music Lesson, holes filled", medium="Johannes Vermeer, c. 1662–65",
                                           kind="Painting", annotated=_fill,
                                           blurb="Floor and walls filled by diffusion; the ceiling keeps the simple "
                                                 "fill (the safety checker flagged it)."),
    "night_cafe_completion": dict(title="The Night Café, holes filled", medium="Vincent van Gogh, 1888",
                                  kind="Painting", annotated=_fill,
                                  blurb="Room set by hand (Gautam's branch), objects re-cut with SAM box prompts, "
                                        "then floor, ceiling and side walls filled by diffusion."),
    "van_gogh_bedroom_completion": dict(title="The Bedroom, holes filled", medium="Vincent van Gogh, 1888–89",
                                        kind="Painting", annotated=_fill,
                                        blurb="Room set by hand (Gautam's branch), the bed cut out as one piece, "
                                              "walls filled by diffusion; the floor keeps the simple fill."),
    "hallway_clean_completion": dict(title="Hallway, holes filled", medium="iPhone photograph", kind="Photograph",
                                     annotated=_fill,
                                     blurb="The automatic hallway with hose and tag masks cleaned up, then the first "
                                           "room's walls, floor and ceiling filled by diffusion and by patch copying."),
    "hallway_auto_completion": dict(title="Hallway, holes filled (raw masks)", medium="iPhone photograph",
                                    kind="Photograph", annotated=_fill),
    "hallway_diffusion": dict(title="Hallway by hand, diffusion fill", medium="iPhone photograph",
                              kind="Photograph", annotated=_fill),
    "hallway_auto_clean": dict(title="Hallway, cleaned masks", medium="iPhone photograph", kind="Photograph",
                               annotated="Automatic + hand-traced accessory masks"),
}
EXAMPLES = ({"st_augustine": EXAMPLES["st_augustine"],
             "st_augustine_completion": COMPLETIONS.pop("st_augustine_completion"),
             "de_hooch_linen_completion": COMPLETIONS.pop("de_hooch_linen_completion"),
             "hoogstraten_corridor_completion": COMPLETIONS.pop("hoogstraten_corridor_completion"),
             "vermeer_music_lesson_completion": COMPLETIONS.pop("vermeer_music_lesson_completion"),
             "night_cafe_completion": COMPLETIONS.pop("night_cafe_completion"),
             "van_gogh_bedroom_completion": COMPLETIONS.pop("van_gogh_bedroom_completion")}
            | {k: _entry(*v) for k, v in _good.items()}
            | {k: v for k, v in EXAMPLES.items() if k != "st_augustine"}
            | COMPLETIONS
            | {k: _entry(*v) for k, v in _fail.items()})

VIEWS = [  # (file stem, label) as written by scripts/render_views.py
    ("original", "Original camera"),
    ("left_0.3m", "0.3 m left"),
    ("right_0.3m", "0.3 m right"),
    ("up_0.3m", "0.3 m up"),
    ("forward_1.5m", "1.5 m forward"),
    ("through_door_9m", "9 m forward"),
]


def rel(p: Path) -> str:
    return "../" + p.relative_to(ROOT).as_posix()


def stats(scene: dict, ann: dict | None) -> list:
    kinds = [p["kind"] for p in scene["planes"]]
    boxes = scene["boxes"]
    out = [("Room boxes", len(boxes))]
    if ann is not None:
        for key, label in (("solids", "Round solids"), ("reliefs", "Wall boxes"), ("tubes", "Pipes"),
                           ("objects", "Furniture boxes"), ("foreground", "Cutouts")):
            if ann.get(key):
                out.append((label, len(ann[key])))
    elif kinds.count("tube"):
        out.append(("Pipes", kinds.count("tube")))
    depth = -boxes[-1]["z"][1]
    out.append(("Depth", f"{depth:.1f} m"))
    b0 = boxes[0]
    out.append(("Width × height", f"{b0['x'][1] - b0['x'][0]:.1f} × {b0['y'][1] - b0['y'][0]:.1f} m"))
    if ann is not None and ann.get("focal_35mm"):
        out.append(("Lens", f"{ann['focal_35mm']:.0f} mm equiv."))
    return [[k, str(v)] for k, v in out]


def thumbnail(src: Path, name: str) -> str:
    dst = SITE / "thumbs" / f"{name}.jpg"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
        im = Image.open(src).convert("RGB")
        im.thumbnail((480, 480))
        im.save(dst, quality=84)
    return "thumbs/" + dst.name


def main():
    scenes = sorted(p.parent.name for p in (ROOT / "scenes").glob("*/scene.json"))
    order = [s for s in EXAMPLES if s in scenes] + [s for s in scenes if s not in EXAMPLES]
    examples = []
    for name in order:
        meta = EXAMPLES.get(name, {})
        sdir = ROOT / "scenes" / name
        scene = json.loads((sdir / "scene.json").read_text())
        ann_path = ROOT / "data" / "annotations" / f"{name}.json"
        ann = json.loads(ann_path.read_text()) if ann_path.exists() else None
        odir = ROOT / "outputs" / meta.get("outputs", name)

        annotation = meta.get("annotation_image")
        if annotation is None:
            for cand in ("annotation.jpg", "auto_annotation.jpg"):
                if (odir / cand).exists():
                    annotation = (odir / cand).relative_to(ROOT).as_posix()
                    break
        views = []
        for stem, label in VIEWS:
            if stem == "through_door_9m" and len(scene["boxes"]) < 2:
                continue  # one room, nothing to walk through
            h, f = odir / f"{stem}_holes.jpg", odir / f"{stem}_filled.jpg"
            if h.exists() and f.exists():
                views.append({"label": label, "holes": rel(h), "filled": rel(f)})
        figures = [{"src": "../" + src, "caption": cap} for src, cap in meta.get("figures", [])
                   if (ROOT / src).exists()]
        sweep = odir / "sweep.gif"

        examples.append({
            "id": name,
            "title": meta.get("title", name.replace("_", " ").capitalize()),
            "medium": meta.get("medium", ""),
            "kind": meta.get("kind", "Scene"),
            "annotated": meta.get("annotated", "Automatic" if name.endswith("_auto") else ""),
            "blurb": meta.get("blurb", ""),
            "width": scene["width"],
            "height": scene["height"],
            "input": rel(sdir / "input.jpg"),
            "thumb": thumbnail(sdir / "input.jpg", name),
            "annotation": "../" + annotation if annotation else None,
            "views": views,
            "sweep": rel(sweep) if sweep.exists() else None,
            "figures": figures,
            "stats": stats(scene, ann),
        })
    SITE.mkdir(exist_ok=True)
    (SITE / "examples.json").write_text(json.dumps(examples, indent=1))
    print(f"wrote site/examples.json ({len(examples)} examples: {', '.join(order)})")


if __name__ == "__main__":
    sys.exit(main())
