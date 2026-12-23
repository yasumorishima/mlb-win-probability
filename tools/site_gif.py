"""docs/images/site_review.gif and site_phone.png from the frames of tools/site_gif.js: python tools/site_gif.py <dir>.
The frames are screenshots of the site, nothing added."""
import sys
from pathlib import Path

from PIL import Image

SRC, DST = Path(sys.argv[1]), Path(__file__).resolve().parents[1] / "docs/images"
fs = sorted(SRC.glob("f*.jpg"))
ims = [Image.open(f).convert("RGB").resize((800, 555), Image.LANCZOS) for f in fs]
pal = Image.new("RGB", (800, 555 * 4 + 120))               # one palette for the whole film: no flicker
for i, c in enumerate(("#ee7474", "#4a94ea", "#ffd166")):  # the colours of the two teams and the marks must stay
    pal.paste(c, (0, 555 * 4 + 40 * i, 800, 555 * 4 + 40 * i + 40))
for i in range(4):
    pal.paste(ims[(len(ims) - 1) * i // 3], (0, 555 * i))
pal = pal.quantize(colors=200)
frames = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in ims]
frames[0].save(DST / "site_review.gif", save_all=True, append_images=frames[1:], duration=[125] * (len(frames) - 1) + [3500], loop=0, optimize=True)
ph = [Image.open(SRC / f"p{i}.png").convert("RGB") for i in range(3)]
w = Image.new("RGB", (sum(p.width for p in ph) + 80, ph[0].height), "white")
for i, p in enumerate(ph):
    w.paste(p, (i * (p.width + 40), 0))
w.resize((w.width // 2, w.height // 2), Image.LANCZOS).save(DST / "site_phone.png", optimize=True)
