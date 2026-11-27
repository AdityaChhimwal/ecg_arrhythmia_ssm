"""Render the actual calibrated samples on identical scales for both leads."""
from PIL import Image, ImageDraw, ImageFont


def draw_beat(beat, leads, fs, sample, symbol, label, path):
    image = Image.new("RGB", (1110, 680), "#ffffff")
    draw = ImageDraw.Draw(image)
    ink, muted, grid = "#172d3c", "#496270", "#e0e8ea"

    def label_at(x, y, message, size=20, color=ink, anchor="la"):
        draw.text((x, y), message, fill=color, font=ImageFont.load_default(size=size), anchor=anchor)

    label_at(75, 32, f"MIT-BIH record 100   |   Annotated beat at sample {sample}", 32)
    label_at(75, 85, f"Raw ECG in millivolts   /   WFDB symbol {symbol}   /   AAMI class {label}", 21, muted)
    left, right = 130, 1050
    x = lambda offset: left + (offset + 72) / 216 * (right - left)
    # Keep both channels on the same scale. Expand it if a different beat needs more room.
    import math
    bottom = min(-1.0, math.floor(float(beat.min()) * 2) / 2)
    top = max(1.0, math.ceil(float(beat.max()) * 2) / 2)
    for channel, name in enumerate(leads):
        y0 = 155 + channel * 224
        y = lambda value: y0 + 138 * (top - value) / (top - bottom)
        label_at(48, y0 - 25, name, 23)
        for tick in range(round(bottom*2), round(top*2)+1):
            value = tick/2
            draw.line((left, y(value), right, y(value)), fill=grid)
            label_at(left-14, y(value), f"{value:.1f}", 17, muted, "rm")
        for ms in range(-200, 401, 100):
            xx = x(ms * fs / 1000)
            draw.line((xx, y(top), xx, y(bottom)), fill=grid)
            if channel == 1:
                label_at(xx, y(bottom)+11, str(ms), 17, muted, "ma")
        for yy in range(y0, y0+139, 10):
            draw.line((x(0), yy, x(0), yy+5), fill="#b75935", width=2)
        pts = [(x(i-72), y(v)) for i, v in enumerate(beat[channel])]
        draw.line(pts, fill=("#076d79", "#364d81")[channel], width=3)
        cx, cy = pts[72]
        draw.ellipse((cx-4, cy-4, cx+4, cy+4), fill="#b75935")
    label_at(590, 568, "Time relative to the reference annotation (ms)", 22, anchor="ma")
    label_at(75, 621, "The dotted line marks the supplied annotation. The right boundary at +400 ms is excluded.", 19, muted)
    image.save(path)
