# North Star V2

[Watch North Star](https://thepeeps191.github.io/xmasasciireel1/) · [Download the full-resolution MP4](https://thepeeps191.github.io/xmasasciireel1/North-Star-V2.mp4) · [Original cover](out/North%20Star%20V2%20-%20Cover.jpg)

A gold asterisk lifts out of a Python editor and draws the northern lights around a fir. Its reflection returns to the same line of code at the end of the loop.

The final video is a 20-second, 1080 × 1920 portrait MP4 with 600 frames of H.264 video at 30 fps and stereo AAC audio. Its SHA-256 digest is `a48765c489d74903e8ef05dcee60a969e38247ad8d7089083ce456deb8ad1434`.

## Project files

- [north_star.py](north_star.py) projects the branches, lights, snow, aurora and reflections onto a 120-column character grid. The editor in the animation reads its source directly from this file.
- [winter_score.py](winter_score.py) generates the twelve-bar score. The [24-bit stereo mix](work/north-star.wav) is included so the animation can be rendered without the piano sample library.
- [export.py](export.py) renders three exposures per frame, encodes the [final video](out/North%20Star%20V2.mp4) and saves frame 448 as the cover.
- [site](site/) contains the mobile video player and its lightweight poster. GitHub Pages publishes only the player, poster and full-resolution MP4.
- [work](work/) also includes optional comparison utilities used during production. These expect local draft renders and reference clips that are outside the final project. They are not required for the export.

## Render on macOS

Use Python 3.12, the system Menlo font and FFmpeg with libx264 available on your path. Run these commands from the repository root.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python north_star.py 0 235 448
.venv/bin/python export.py
```

The preview frames appear in `work/`. The export replaces the MP4 and cover in `out/`. Changes to the lines shown in the editor will be visible in the render.

To change the arrangement, run `.venv/bin/python winter_score.py` before exporting. That optional step uses the Logic Steinway Piano sample bank installed locally on the composer's Mac. The bank and system font are not distributed here.

## Inspiration

The project was inspired by [ASCII Christmas Tree](https://www.instagram.com/p/DfoWsojSWA2/) and [Your favorite place](https://www.instagram.com/p/Df5AMo0yPrt/) by @dwcminh.ascii. North Star uses its own procedural visuals and original score.
