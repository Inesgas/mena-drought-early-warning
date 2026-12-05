"""Maps of grid-cell values over Natural Earth coastlines and borders.

Land and border outlines come from Natural Earth 1:50m (public domain), stored in
data/naturalearth_50m_countries_region.geojson.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PatchCollection, PolyCollection

SEA = "#e8eef2"
LAND = "#f3f0ea"
STUDY = "#e6e0d5"
BORDER = "#8c8478"
COAST = "#6f7c86"
from .grid import step as _step

INK = "#1d2b36"
MUTED = "#5f6b73"
FONT = ["Fira Sans", "DejaVu Sans"]

GEOJSON = Path(__file__).resolve().parents[2] / "data" / "naturalearth_50m_countries_region.geojson"

# Places named in the text, for labels on the maps (lon, lat, label, text offset in degrees)
PLACES = {
    "nile_delta": (31.0, 30.5, "Nile Delta", (-6.5, 3.0)),
    "fayoum": (30.5, 28.5, "Fayoum and Nile valley", (-11.5, -1.2)),
    "khuzestan": (48.5, 30.5, "Khuzestan", (-2.0, -2.8)),
    "kerman": (57.0, 29.5, "Kerman–Rafsanjan", (-1.0, -3.2)),
    "qassim": (43.5, 26.5, "Qassim", (-4.5, -2.4)),
    "jouf": (38.5, 29.5, "Al-Jouf", (0.8, -2.6)),
    "jordan": (37.5, 32.5, "Mafraq–Azraq", (-6.5, 3.0)),
    "zagros": (51.0, 32.5, "Zagros valleys", (-5.5, 3.6)),
    "caspian": (54.0, 36.5, "Caspian lowlands", (-1.0, 3.2)),
    "mesopotamia": (44.0, 33.0, "Mesopotamia", (-7.5, 4.6)),
    "gezira": (33.0, 14.2, "Gezira", (3.0, 1.8)),
}


@lru_cache(maxsize=1)
def _layers():
    """Land polygons and border lines. Historic Palestine is drawn as one territory."""
    if not GEOJSON.exists():
        return [], []
    gj = json.loads(GEOJSON.read_text())
    land, borders = [], []
    for f in gj["features"]:
        if f["properties"].get("layer") == "land":
            land = [np.asarray(p[0]) for p in f["geometry"]["coordinates"]]
        elif f["properties"].get("layer") == "borders":
            borders = [np.asarray(l) for l in f["geometry"]["coordinates"]]
    return land, borders


def style():
    plt.rcParams.update({"font.family": FONT, "font.size": 9.5, "axes.titlesize": 12,
                         "axes.titleweight": "semibold", "axes.edgecolor": "#c9c3b8",
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "text.color": INK})


def base_map(ax, extent, cells: pd.DataFrame | None = None):
    """Sea, land, the study area's own cells in a slightly darker tone, borders and coastlines."""
    ax.set_facecolor(SEA)
    land, _ = _layers()
    if land:
        ax.add_collection(PolyCollection(land, facecolors=LAND, edgecolors="none", zorder=1))
    if cells is not None:
        h = _step(cells)
        ax.add_collection(PatchCollection([plt.Rectangle((x - h / 2, y - h / 2), h, h) for x, y in zip(cells.lon, cells.lat)],
                                          facecolor=STUDY, edgecolor="none", zorder=2))
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect(1 / np.cos(np.radians((extent[2] + extent[3]) / 2)))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def overlay(ax):
    _, borders = _layers()
    if borders:
        ax.add_collection(LineCollection(borders, colors=BORDER, linewidths=0.45, zorder=6))


def cell_map(ax, values: pd.DataFrame, column: str, cmap, norm, cells: pd.DataFrame, title: str = "",
             extent=None, dots: pd.DataFrame | None = None, labels: list[str] | None = None):
    """values: one row per cell (lon, lat, column). cells: every study-area land cell."""
    extent = extent or (cells.lon.min() - 1.5, cells.lon.max() + 1.5, cells.lat.min() - 1.5, cells.lat.max() + 1.5)
    base_map(ax, extent, cells)
    cm = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap
    v = values.dropna(subset=[column])
    h = _step(cells)
    pc = PatchCollection([plt.Rectangle((x - h / 2, y - h / 2), h, h) for x, y in zip(v.lon, v.lat)],
                         facecolor=cm(norm(v[column].to_numpy())), edgecolor="white", linewidth=0.15, zorder=3)
    ax.add_collection(pc)
    overlay(ax)
    if dots is not None and len(dots):
        ax.scatter(dots.lon, dots.lat, s=9, color=INK, edgecolor="white", linewidth=0.4, zorder=7)
    for key in labels or []:
        x, y, text, (dx, dy) = PLACES[key]
        ax.annotate(text, (x, y), (x + dx, y + dy), fontsize=8, color=INK, zorder=8,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=0, shrinkB=2),
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
    if title:
        ax.set_title(title, loc="left", color=INK, pad=8)
    return plt.cm.ScalarMappable(norm=norm, cmap=cm)
