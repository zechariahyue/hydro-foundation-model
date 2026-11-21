"""
Regenerate the geographic / spatial-skill figures with REAL per-basin locations
(was: approximate dataset centroids). Assembles per-basin lat/lon from the raw
CAMELS-family archives on D:, joins to per-basin TimesFM zero-shot NSE (_l5s7),
and renders two maps:
  * figure_7_geographic_distribution.png  -- points coloured by dataset
  * P1_spatial_skill_map.png              -- points coloured by TimesFM NSE
cartopy/geopandas are not installed, so this draws a clean lon/lat scatter
(global extent, graticule) -- still a genuine per-basin distribution.
"""
import os
import io, json, re, zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

RES = Path("experiments/results")
FIG = Path(os.environ.get("FIGURES_DIR", "figures"))


def norm(x):
    s = str(x).strip().upper()
    s = re.sub(r"^ID[_-]?", "", s)   # LamaH 'ID_1' -> '1'
    s = s.lstrip("0")
    return s or "0"


# ---- per-dataset coordinate loaders -> dict{norm_id: (lat, lon)} ----
def coords_us():
    df = pd.read_csv(str(Path(os.environ.get("CAMELS_RAW_DIR", "data/raw")) / "CAMELS/camels_topo.txt"), sep=";")
    return {norm(r.gauge_id): (r.gauge_lat, r.gauge_lon) for r in df.itertuples()}


def coords_br():
    zf = zipfile.ZipFile(str(Path(os.environ.get("CAMELS_RAW_DIR", "data/raw")) / "CAMELS-BR/01_CAMELS_BR_attributes.zip"))
    df = pd.read_csv(io.BytesIO(zf.read("01_CAMELS_BR_attributes/camels_br_location.txt")),
                     sep=r"\s+")
    return {norm(r.gauge_id): (r.gauge_lat, r.gauge_lon) for r in df.itertuples()}


def coords_cl():
    # transposed: rows = attributes, columns = gauge_id
    df = pd.read_csv(str(Path(os.environ.get("CAMELS_RAW_DIR", "data/raw")) / "CAMELS-CL/extracted/1_CAMELScl_attributes.txt"),
                     sep="\t", index_col=0)
    lat = df.loc["gauge_lat"].astype(float)
    lon = df.loc["gauge_lon"].astype(float)
    return {norm(c): (lat[c], lon[c]) for c in df.columns}


def coords_aus():
    df = pd.read_csv(str(Path(os.environ.get("CAMELS_RAW_DIR", "data/raw")) / "CAMELS-AUS/CAMELS_AUS_Attributes&Indices_MasterTable.csv"))
    return {norm(r.station_id): (r.lat_outlet, r.long_outlet) for r in df.itertuples()}


def laea_europe_to_lonlat(x, y):
    """Inverse of ETRS89-LAEA Europe (EPSG:3035) on the authalic sphere.
    ponytail: spherical, not ellipsoidal -- a few km off at most, invisible on a world map;
    use pyproj if these coordinates are ever needed for anything but plotting."""
    R, lat0, lon0 = 6371007.18, np.radians(52.0), np.radians(10.0)
    xp, yp = np.asarray(x, float) - 4321000.0, np.asarray(y, float) - 3210000.0
    rho = np.hypot(xp, yp)
    c = 2 * np.arcsin(rho / (2 * R))
    lat = np.arcsin(np.cos(c) * np.sin(lat0) + yp * np.sin(c) * np.cos(lat0) / rho)
    lon = lon0 + np.arctan2(xp * np.sin(c), rho * np.cos(lat0) * np.cos(c) - yp * np.sin(lat0) * np.sin(c))
    return np.degrees(lon), np.degrees(lat)


def coords_lamah():
    # LamaH-CE's "lon"/"lat" columns are EPSG:3035 metres, not degrees. Read as degrees they put
    # all 880 gauges millions of units off the map, so earlier versions silently plotted none.
    df = pd.read_csv(str(Path(os.environ.get("CAMELS_RAW_DIR", "data/raw")) / "LamaH-CE/extracted/D_gauges/1_attributes/Gauge_attributes.csv"),
                     sep=";")
    lon, lat = laea_europe_to_lonlat(df.lon, df.lat)
    return {norm(i): (la, lo) for i, la, lo in zip(df.ID, lat, lon)}


def coords_ind():
    zf = zipfile.ZipFile(str(Path(os.environ.get("CAMELS_RAW_DIR", "data/raw")) / "Camels-IND/CAMELS_IND_All_Catchments.zip"))
    df = pd.read_csv(io.BytesIO(zf.read("attributes_csv/camels_ind_topo.csv")))
    return {norm(r.gauge_id): (r.cwc_lat, r.cwc_lon) for r in df.itertuples()}


LOADERS = {
    "CAMELS-US": coords_us, "CAMELS-BR": coords_br, "CAMELS-CL": coords_cl,
    "CAMELS-AUS": coords_aus, "LamaH-CE": coords_lamah, "CAMELS-IND": coords_ind,
}
COLORS = {
    "CAMELS-US": "#4477AA", "CAMELS-BR": "#228833", "CAMELS-CL": "#CCBB44",
    "CAMELS-AUS": "#EE6677", "LamaH-CE": "#AA3377", "CAMELS-IND": "#66CCEE",
}


def assemble():
    rows = []
    for ds, loader in LOADERS.items():
        cm = loader()
        res = pd.read_csv(RES / f"timesfm_zero_shot_{ds}_l5s7.csv").dropna(subset=["NSE"])
        hit = 0
        for r in res.itertuples():
            c = cm.get(norm(r.basin_id))
            if c is None or pd.isna(c[0]) or pd.isna(c[1]):
                continue
            rows.append({"dataset": ds, "lat": float(c[0]), "lon": float(c[1]),
                         "nse": float(r.NSE)})
            hit += 1
        print(f"  {ds:12s} matched {hit:5d} / {len(res):5d} evaluated basins")
    return pd.DataFrame(rows)


def base_ax(ax, title):
    # cropped to the gauged span (no gauge lies outside 130W-160E, 57S-62N): larger points, less ocean
    ax.set_xlim(-130, 160)
    ax.set_ylim(-57, 62)
    ax.set_xticks(range(-120, 161, 40))
    ax.set_yticks(range(-40, 61, 20))
    ax.grid(True, ls=":", lw=0.5, color="0.7", zorder=0)
    ax.set_xlabel("Longitude ($^\\circ$E)")
    ax.set_ylabel("Latitude ($^\\circ$N)")
    if title:
        ax.set_title(title)
    ax.set_facecolor("#f7fbff")
    # Natural Earth 110m coastline (public domain), drawn directly: no cartopy needed
    coast = json.loads((Path(__file__).parent / "ne_110m_coastline.geojson").read_text())
    for f in coast["features"]:
        g = f["geometry"]
        for line in ([g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]):
            xy = np.asarray(line)
            ax.plot(xy[:, 0], xy[:, 1], color="0.45", lw=0.5, zorder=1)


def plot_distribution(df):
    fig, ax = plt.subplots(figsize=(12, 5.6))
    base_ax(ax, "")                      # the caption carries the counts; no in-figure title
    assert df.lon.between(-130, 160).all() and df.lat.between(-57, 62).all(), "gauge outside the cropped map"
    for ds in ["CAMELS-US", "CAMELS-BR", "CAMELS-CL", "CAMELS-AUS", "CAMELS-IND", "LamaH-CE"]:   # caption order
        g = df[df.dataset == ds]
        # BR has 3,836 gauges: smaller, more transparent markers so they do not fuse into a block
        ax.scatter(g.lon, g.lat, s=4 if ds == "CAMELS-BR" else 7, c=COLORS[ds], label=ds,
                   alpha=0.35 if ds == "CAMELS-BR" else 0.7, edgecolors="none", zorder=3)
    # anchored south of Africa, where there are no gauges to hide
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 0.02), fontsize=11, framealpha=0.9,
              markerscale=3.5, ncol=3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"figure_7_geographic_distribution.{ext}",
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[OK] figure_7_geographic_distribution")


def plot_skill(df):
    fig, ax = plt.subplots(figsize=(12, 5.6))
    base_ax(ax, "Zero-shot skill by basin (TimesFM NSE)")
    d = df.copy()
    d["nse_c"] = d["nse"].clip(-0.2, 1.0)
    d = d.sort_values("nse_c")  # plot low first so high-skill points sit on top
    sc = ax.scatter(d.lon, d.lat, s=6, c=d.nse_c, cmap="RdYlBu",
                    vmin=-0.2, vmax=1.0, alpha=0.75, edgecolors="none", zorder=3)
    cb = fig.colorbar(sc, ax=ax, shrink=0.85, pad=0.02)
    cb.set_label("TimesFM zero-shot NSE (clipped at $-0.2$)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"P1_spatial_skill_map.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[OK] P1_spatial_skill_map")


if __name__ == "__main__":
    # gauge 1 (Bangs, Rhine, Vorarlberg) must land near 9.5 E, 47.3 N
    _lo, _la = laea_europe_to_lonlat(4285776, 2684573)
    assert abs(_lo - 9.53) < 0.1 and abs(_la - 47.27) < 0.1, (_lo, _la)
    df = assemble()
    assert df.lat.between(-60, 78).all() and df.lon.between(-180, 180).all(), "point off the map"
    print(f"TOTAL mapped basins: {len(df)}")
    plot_distribution(df)
    plot_skill(df)
