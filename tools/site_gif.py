"""docs/images/site_review.gif and site_phone.png from the frames of tools/site_gif.js: python tools/site_gif.py <dir>.
The frames are screenshots; only the captions are added."""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SRC, DST = Path(sys.argv[1]), Path(__file__).resolve().parents[1] / "docs/images"
FONT = ImageFont.truetype("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 22)
CAPS = ["① 開くとすぐ、結果・勝率の動き・勝負を分けた3つの場面", "② 場面を押すと、そのときの状況と結果", "③ そこで何ができたか（勝率の増減）", "④ 両監督の采配を一覧で"]
frames = []
for i, cap in enumerate(CAPS):
    im = Image.open(SRC / f"f{i}.png").convert("RGB").resize((900, 720), Image.LANCZOS)
    fr = Image.new("RGB", (900, 766), "#2b2b4a")
    fr.paste(im, (0, 46))
    ImageDraw.Draw(fr).text((14, 10), cap, font=FONT, fill="white")
    frames.append(fr.quantize(colors=256))
frames[0].save(DST / "site_review.gif", save_all=True, append_images=frames[1:], duration=[3200, 2800, 2800, 4000], loop=0, optimize=True)
ph = [Image.open(SRC / f"p{i}.png").convert("RGB") for i in range(3)]
w = Image.new("RGB", (sum(p.width for p in ph) + 80, ph[0].height), "white")
for i, p in enumerate(ph):
    w.paste(p, (i * (p.width + 40), 0))
w.resize((w.width // 2, w.height // 2), Image.LANCZOS).save(DST / "site_phone.png", optimize=True)
