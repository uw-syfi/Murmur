from PIL import Image, ImageDraw
import os, subprocess
d = os.path.dirname(os.path.abspath(__file__))
iconset = "/tmp/AppIcon.iconset"; os.makedirs(iconset, exist_ok=True)
def draw(s):
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0)); g = ImageDraw.Draw(im)
    m = s * 0.1; g.rounded_rectangle([m, m, s - m, s - m], radius=s * 0.18, fill=(250, 250, 249, 255), outline=(231, 229, 228, 255), width=max(1, s // 128))
    for i, h in enumerate((0.18, 0.32, 0.22, 0.38, 0.26)):
        x = s * (0.24 + i * 0.075)
        g.rounded_rectangle([x, s * (0.5 - h / 2), x + s * 0.04, s * (0.5 + h / 2)], radius=s * 0.02, fill=(28, 25, 23, 255))
    r = s * 0.09; cx, cy = s * 0.7, s * 0.5
    g.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(239, 68, 68, 255))
    return im
for base in (16, 32, 128, 256, 512):
    draw(base).save(f"{iconset}/icon_{base}x{base}.png")
    draw(base * 2).save(f"{iconset}/icon_{base}x{base}@2x.png")
subprocess.run(["iconutil", "-c", "icns", iconset, "-o", f"{d}/AppIcon.icns"], check=True)
print("icon ok")
