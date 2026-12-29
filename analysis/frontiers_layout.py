"""Format the existing study panels at the journal's final print width."""

import re

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np
import pymupdf
import tifffile


def export_figure(figure, name, directory, dpi):
    figure.set_figheight(figure.get_figheight() * 1.35)
    figure.canvas.draw()
    for label in figure.findobj(Text):
        if label.get_visible() and label.get_text().strip():
            size = 9.3 if "$" in label.get_text() else 8.2
            label.set_fontsize(max(label.get_fontsize(), size))

    for line in figure.findobj(Line2D):
        if line.get_visible() and line.get_linestyle() not in ("None", "none", ""):
            line.set_linewidth(max(2, line.get_linewidth()))
    for axes in figure.axes:
        for spine in axes.spines.values():
            if spine.get_visible():
                spine.set_linewidth(2)

    number = re.search(r"\d+", name).group()
    prefix = "Figure_S" if name.startswith("ED_") else "Figure_"
    path = directory / f"{prefix}{number}.pdf"
    figure.savefig(
        path,
        dpi=dpi,
        metadata={"Creator": "Matplotlib", "Title": prefix.replace("_", " ") + number},
    )
    plt.close(figure)

    if dpi >= 300:
        with pymupdf.open(path) as document:
            raster = document[0].get_pixmap(
                dpi=dpi, colorspace=pymupdf.csRGB, alpha=False
            )
            image = np.frombuffer(raster.samples_mv, dtype=np.uint8).reshape(
                raster.height, raster.width, 3
            )
            tifffile.imwrite(
                path.with_suffix(".tif"),
                image,
                photometric="rgb",
                compression="deflate",
                resolution=(dpi, dpi),
                resolutionunit="INCH",
                metadata=None,
            )
    print(path.name, flush=True)
