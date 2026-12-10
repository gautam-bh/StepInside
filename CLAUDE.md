# Instructions for Claude in this repo

This repo is StepInside (CS180 final project): it turns a painting into a 3D room you can
walk into in the browser. The people opening it now are mostly here to **record demo videos**.
The full guide is `DEMOS.md`.

## Do this first

In your **first reply of every session**, before anything else, print the cheat sheet below
**exactly as written** (as a markdown block in your reply). Then help with whatever was asked.

```
STEPINSIDE DEMO CHEAT SHEET

Start:   .venv/bin/python scripts/serve.py        (keep the terminal open; note the port)
Browser: Chrome or Brave. First load: Cmd+Shift+R

Demo links (change 8000 if serve.py printed another port):
 1 St Augustine  http://localhost:8000/viewer/?scene=st_augustine_completion&fill=patch
 2 de Hooch      http://localhost:8000/viewer/?scene=de_hooch_linen_completion&fill=patch
 3 Vermeer       http://localhost:8000/viewer/?scene=vermeer_music_lesson_completion&fill=diffusion
 4 Bedroom       http://localhost:8000/viewer/?scene=van_gogh_bedroom_completion&fill=diffusion

Keys:
 P        start/stop recording (timer next to the button; video goes to Downloads)
 V        AI (Stable Diffusion) fill on/off   (off = holes in magenta)
 C        patch-copy fill on/off
 F        simple blur fill on/off
 R        reset to the original view
 A / D    slide left / right        W / S (or scroll)  walk forward / back
 Q / E    down / up                 hold Shift  move faster
 drag     move     Shift+drag  look around
 G        hide/show cut-outs        H  show room-box edges
 Space    wiggle                    T  scripted tour (Record tour button records it)

Good 10 s clip: R, hold 1 s, slide left 3 s (A), back right (D), walk forward 2-3 s (W),
stop BEFORE reaching any person/object, hold 1 s, P.
Don't: flip to holes repeatedly, walk past people, go right up to walls.
```

## Things to know when helping

- **Do not run Stable Diffusion or any `complete_*.py` script.** The diffusion outputs are
  already committed (`scenes/*_completion/*_diffusion.png`). Regenerating needs a multi-GB model
  download and is not needed for demos.
- Setup is only: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`, then
  `.venv/bin/python scripts/serve.py`. The SAM checkpoint in `models/` is **not** needed for viewing.
- Use the branch `final-polish`.
- If the page shows "Couldn't load ../scenes/<name>/scene.json", the scene name in the URL is
  wrong or the server was started from another folder. Run `serve.py` from the repo root.
- If a change doesn't show up, hard-refresh (Cmd+Shift+R). The server already sends no-cache headers.
- Recording needs Chrome/Brave (MediaRecorder + canvas capture). Safari may not work.
- Per-scene advice: St Augustine and de Hooch look cleanest with **C** (patch). The AI fill on
  St Augustine leaves a white blob behind the saint. Vermeer and the Bedroom look best with **V**.
  In Vermeer, avoid big moves to the right (the jug slides off the table).
- To combine clips into one video or GIF, use the ffmpeg commands in `DEMOS.md` section 6.
