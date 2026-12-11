"""figlib.py - shared figure helpers for the analysis scripts."""
from pathlib import Path

# MSO-X 4024G screenshots are 800 x 632: channel scales across the top (y 33-90), graticule
# x 0-658, y 92-572, measurement panel on the right, soft keys along the bottom.
SCOPE_CROP = (0, 33, 660, 575)


def scope_panel(ax, png, title, note=None, style=None, crop=SCOPE_CROP):
    """Show a scope screenshot in an axes, cropped to the channel scales and the graticule."""
    import matplotlib.image as mpimg
    img = mpimg.imread(str(png))
    h, w = img.shape[:2]
    x0, y0, x1, y1 = crop if (w, h) == (800, 632) else (0, 0, w, h)
    ax.imshow(img[y0:y1, x0:x1], interpolation="lanczos")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if style:
        style(ax, title, "", "")
        ax.grid(False)
    else:
        ax.set_title(title, loc="left", fontsize=11)
    if note:
        ax.text(0.0, -0.02, note, transform=ax.transAxes, ha="left", va="top", fontsize=8, color="#666666")
    return ax


def find_scope_png(folder, names):
    """First existing screenshot among names (stems) in folder."""
    for n in names:
        p = Path(folder) / f"{n}.png"
        if p.exists():
            return p
    return None
