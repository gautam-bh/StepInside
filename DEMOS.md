# Recording the demos

Everything needed is already in the repo, including the Stable Diffusion outputs
(`scenes/*_completion/*_diffusion.png`). You do **not** need to run diffusion,
download any model, or have a GPU. You only serve the files and record in the browser.

## 1. Setup (once)

```bash
git clone https://github.com/gautam-bh/StepInside.git
cd StepInside
git checkout final-polish
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## 2. Start the viewer

```bash
.venv/bin/python scripts/serve.py
```

It prints the port, usually `http://localhost:8000/site/`. If 8000 is busy it picks
another one (for example 8001). Use that port in the links below. Leave this terminal open.

Use **Chrome or Brave** (recording needs them). The first time, hard-refresh with
**Cmd+Shift+R** (Ctrl+Shift+R on Windows).

## 3. The four demo scenes

| # | Painting | Link | Best fill |
|---|---|---|---|
| 1 | Carpaccio, *Saint Augustine in His Study* | http://localhost:8000/viewer/?scene=st_augustine_completion&fill=patch | **C** (patch copy). The AI fill leaves a white blob behind the saint. |
| 2 | de Hooch, *Interior with Women beside a Linen Chest* | http://localhost:8000/viewer/?scene=de_hooch_linen_completion&fill=patch | **C**, or **V** if it looks clean from where you stand |
| 3 | Vermeer, *The Music Lesson* | http://localhost:8000/viewer/?scene=vermeer_music_lesson_completion&fill=diffusion | **V** (AI fill) |
| 4 | Van Gogh, *The Bedroom* | http://localhost:8000/viewer/?scene=van_gogh_bedroom_completion&fill=diffusion | **V** (AI fill) |

`&fill=diffusion` opens with the AI fill on, and `&fill=patch` opens with patch copy on.
Without either, holes show in magenta.

## 4. Controls

| Key / action | What it does |
|---|---|
| **P** (or the ● Record button) | Start / stop recording. A red timer shows next to the button. The video downloads when you stop. |
| **V** | AI (Stable Diffusion) fill on / off. Off shows the holes in magenta. |
| **C** | Patch-copy fill on / off |
| **F** | Simple (blur) fill on / off |
| **R** | Reset to the original painting view |
| **A / D** (or ← / →) | Slide left / right |
| **W / S** (or ↑ / ↓, or scroll) | Walk forward / back |
| **Q / E** | Move down / up |
| hold **Shift** | Move faster |
| drag | Move sideways and up/down |
| **Shift + drag** | Look around (turn the camera) |
| **G** | Hide / show the cut-out people and objects |
| **H** | Show the 3D room-box edges |
| **Space** | Wiggle (automatic small side-to-side motion) |
| **T** | Play the scripted camera tour (● Record tour records it) |
| Original / Left / Right / Up buttons | Jump to preset viewpoints |

Only the 3D view is recorded. The side panel, timer and mouse pointer are not in the video.
Files go to your Downloads folder as `<scene>_walk_<time>.mp4` (or `.webm`).

## 5. How to record a good clip (about 10 s each)

1. Press **R**, pick the fill (see the table), and hold the original view for about 1 s.
2. Slide left slowly with **A** for about 3 s, then back right with **D** to slightly past the centre.
   The keys move at a steady speed, so they look smoother than dragging.
3. Walk forward gently with **W** for 2–3 s. **Stop before you reach any person or object.**
4. Hold for about 1 s, then press **P**.

Avoid these, because they expose the trick:
- Toggling to holes (magenta) over and over. If you want to show holes, do it once, briefly.
- Walking past or right up to people. Cut-outs are flat, so they look like cardboard up close.
- Going very close to a wall. The paint turns into blurry low-res texture.
- Big moves to the right in Vermeer (the jug slides off the table) and in St Augustine (the AI fill blob).

## 6. Turning clips into one GIF or MP4 (optional)

With ffmpeg installed, from the folder with the four clips (in order):

```bash
ffmpeg -i 1.mp4 -i 2.mp4 -i 3.mp4 -i 4.mp4 -filter_complex \
"[0:v]fps=30,scale=-2:1080,pad=1634:1080:(ow-iw)/2:0:color=0x111111,setsar=1[a];\
[1:v]fps=30,scale=-2:1080,pad=1634:1080:(ow-iw)/2:0:color=0x111111,setsar=1[b];\
[2:v]fps=30,scale=-2:1080,pad=1634:1080:(ow-iw)/2:0:color=0x111111,setsar=1[c];\
[3:v]fps=30,scale=-2:1080,pad=1634:1080:(ow-iw)/2:0:color=0x111111,setsar=1[d];\
[a][b][c][d]concat=n=4:v=1:a=0,format=yuv420p" -c:v libx264 -crf 20 demos.mp4
```

For a GIF, replace the last line's output part with
`...concat=n=4:v=1:a=0,split[x][y];[x]palettegen[p];[y][p]paletteuse" demos.gif`
(use `fps=10` and `scale=-2:396`, `pad=600:396` to keep it small).
