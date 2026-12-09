"""
REVISION DATA DOWNLOADER (TAAC revision, Reviewer 1 and Reviewer 2)
===================================================================
Run this on your own computer with normal internet (not in Claude's sandbox).
It is resumable: files that already exist are skipped, so you can stop and
restart it at any time.

What it downloads (into the folder revision_data/ next to this script):

  1. POWER neighbour cells  ->  revision_data/power_neighbours/
     For each of the ten sites, the four NASA POWER cells around it
     (Reviewer 1: grid-cell edges, neighbouring cells, bilinear interpolation).
     Same variables and period as the paper (1996-2025). ~40 small requests.

  2. ERA5-Land  ->  revision_data/era5land_ts/
     Reviewer 1: re-run with a finer, land-only product (0.1 deg).
     Needs a Copernicus CDS account and the file  %USERPROFILE%\\.cdsapirc.
     Accept once, on the CDS web page, the licence of
       "ERA5-Land hourly time-series data from 1950 to present".
     One request per site (10 requests), hourly 1996-2025, nine variables.

  2b. Natural Earth land polygons -> revision_data/naturalearth/  (coastlines, land fraction)

  3. NOAA GSOD stations  ->  revision_data/gsod/
     Reviewer 2: compare POWER with ground stations. All stations in the study box
     found in the NOAA station list; daily precipitation and temperature.

Install once:   pip install cdsapi pandas
Run:            python download_revision_data.py            (all three parts)
                python download_revision_data.py era5 coast  (only some parts)
"""
import os, sys, json, time, urllib.parse, urllib.request, urllib.error
import pandas as pd

OUT = "revision_data"
START_YEAR, END_YEAR = 1996, 2025
AREA = [-7.8, 115.8, -10.7, 124.9]          # N, W, S, E (whole study region)

SITES = [  # same coordinates as data/cells.csv
    ("lombok", -8.6, 116.3), ("sumbawaB", -8.8, 116.9), ("sumbawaC", -8.5, 117.4),
    ("bima", -8.5, 118.5), ("manggarai", -8.6, 120.4), ("ende", -8.7, 121.6),
    ("floresT", -8.4, 122.9), ("sumba", -9.6, 120.2), ("kupang", -10.1, 123.6),
    ("soe", -9.9, 124.2),
]

def get(url, path, timeout=180, retries=3):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return True
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for k in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                data = r.read()
            with open(path + ".part", "wb") as f:
                f.write(data)
            os.replace(path + ".part", path)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            time.sleep(5 * k)
        except Exception:
            time.sleep(5 * k)
    print("   failed:", url)
    return False

# ------------------------------------------------------------------ 1. POWER
def power_neighbours():
    import math
    vars_ = "PRECTOTCORR,T2M,RH2M,ALLSKY_SFC_SW_DWN,WS2M,GWETROOT"
    base = "https://power.larc.nasa.gov/api/temporal/daily/point"
    done = set()
    for cid, lat, lon in SITES:
        lat0 = math.floor(lat / 0.5) * 0.5          # MERRA-2 grid: 0.5 deg lat x 0.625 deg lon
        lon0 = math.floor(lon / 0.625) * 0.625
        for la in (lat0, lat0 + 0.5):
            for lo in (lon0, lon0 + 0.625):
                key = f"{la:.3f}_{lo:.3f}"
                if key in done:
                    continue
                done.add(key)
                q = urllib.parse.urlencode(dict(parameters=vars_, community="AG", latitude=la,
                                                longitude=lo, start=f"{START_YEAR}0101",
                                                end=f"{END_YEAR}1231", format="JSON"))
                path = os.path.join(OUT, "power_neighbours", f"power_{key}.json")
                print(" POWER", key, "ok" if get(f"{base}?{q}", path) else "FAILED")
                time.sleep(1.5)
    with open(os.path.join(OUT, "power_neighbours", "sites.json"), "w") as f:
        json.dump(SITES, f)

# ------------------------------------------------------------------ 2. ERA5-Land
# Point time series from the CDS "ERA5-Land hourly time-series" dataset (ARCO store,
# built for long single-point series; much faster than the gridded daily-statistics
# requests, which took about 20 minutes per variable and year in the queue).
# The nearest 0.1 deg ERA5-Land grid point to each site is used. If that point is
# sea (no data), the script tries the neighbouring 0.1 deg points.
ERA5_VARS = ["2m_temperature", "2m_dewpoint_temperature", "10m_u_component_of_wind",
             "10m_v_component_of_wind", "surface_solar_radiation_downwards",
             "total_precipitation", "volumetric_soil_water_layer_1",
             "volumetric_soil_water_layer_2", "volumetric_soil_water_layer_3"]

def _read_any(path):
    """Read a CSV the CDS returned, also when it arrives inside a zip file."""
    import zipfile
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".csv")]
            return pd.concat([pd.read_csv(z.open(n)) for n in names], axis=1)
    return pd.read_csv(path)

def era5land():
    import cdsapi
    # Always use the Copernicus Climate Data Store; the key is read from your own .cdsapirc.
    c = cdsapi.Client(url="https://cds.climate.copernicus.eu/api")
    d = os.path.join(OUT, "era5land_ts"); os.makedirs(d, exist_ok=True)
    offsets = [(0, 0), (0.1, 0), (-0.1, 0), (0, 0.1), (0, -0.1),
               (0.1, 0.1), (0.1, -0.1), (-0.1, 0.1), (-0.1, -0.1)]
    for cid, lat, lon in SITES:
        final = os.path.join(d, f"era5land_{cid}.csv.gz")
        if os.path.exists(final):
            print(" ERA5-Land", cid, "already done"); continue
        for dla, dlo in offsets:
            la, lo = round(lat + dla, 2), round(lon + dlo, 2)
            raw = os.path.join(d, f"raw_{cid}_{la}_{lo}.dat")
            if not os.path.exists(raw):
                print(f" ERA5-Land {cid} at {la}, {lo} (1996-2025, hourly)")
                c.retrieve("reanalysis-era5-land-timeseries",
                           {"variable": ERA5_VARS,
                            "location": {"longitude": lo, "latitude": la},
                            "date": [f"{START_YEAR}-01-01/{END_YEAR}-12-31"],
                            "data_format": "csv"}, raw)
            df = _read_any(raw)
            num = df.select_dtypes("number")
            frac = num.notna().mean().min() if len(num.columns) else 0
            print(f"   rows {len(df)}, columns {list(df.columns)[:12]}, min fraction with data {frac:.2f}")
            if frac > 0.9:
                df.to_csv(final, index=False, compression="gzip")
                print("   saved", final); break
            print("   looks like a sea point, trying a neighbouring point")
        else:
            print("   NO land point found near", cid)

def era5land_soil():
    """Soil water layers 1-3 at the same points as the saved ERA5-Land files. The first
    run returned no soil water (the variable names were silently ignored), so this tries
    the alternative API spellings and keeps the first that returns swvl columns."""
    import cdsapi, glob, re
    c = cdsapi.Client(url="https://cds.climate.copernicus.eu/api")
    d = os.path.join(OUT, "era5land_ts")
    names = [[f"volumetric_soil_water_level_{k}" for k in (1, 2, 3)],
             [f"volumetric_soil_water_layer_{k}" for k in (1, 2, 3)],
             [f"swvl{k}" for k in (1, 2, 3)]]
    for cid, lat, lon in SITES:
        final = os.path.join(d, f"era5soil_{cid}.csv.gz")
        if os.path.exists(final):
            print(" soil", cid, "already done"); continue
        # use the point that gave land data in the first run
        pts = [p for p in glob.glob(os.path.join(d, f"raw_{cid}_*.dat"))]
        good = None
        for p in pts:
            try:
                df = _read_any(p); num = df.select_dtypes("number")
                if num.notna().mean().min() > 0.9: good = p
            except Exception:
                pass
        m = re.search(r"raw_.+?_(-?[0-9.]+)_(-?[0-9.]+)\.dat$", good or "")
        la, lo = (float(m.group(1)), float(m.group(2))) if m else (lat, lon)
        for vs in names:
            raw = os.path.join(d, f"soilraw_{cid}_{vs[0]}.dat")
            try:
                if not os.path.exists(raw):
                    print(f" soil {cid} at {la}, {lo} with names {vs[0]}...")
                    c.retrieve("reanalysis-era5-land-timeseries",
                               {"variable": vs, "location": {"longitude": lo, "latitude": la},
                                "date": [f"{START_YEAR}-01-01/{END_YEAR}-12-31"], "data_format": "csv"}, raw)
                df = _read_any(raw)
                cols = [c_ for c_ in df.columns if "swvl" in c_.lower() or "soil" in c_.lower()]
                print("   columns:", list(df.columns)[:10])
                if cols:
                    df.to_csv(final, index=False, compression="gzip"); print("   saved", final); break
                print("   no soil water in this reply, trying another spelling")
            except Exception as e:
                print("   request refused:", str(e)[:200])
        else:
            print("   NO soil water obtained for", cid)

def natural_earth():
    """Natural Earth 1:10m land polygons (public domain): coastlines for Fig. 1 and the
    land fraction of each POWER cell (Reviewer 1)."""
    d = os.path.join(OUT, "naturalearth")
    ok = get("https://naciscdn.org/naturalearth/10m/physical/ne_10m_land.zip",
             os.path.join(d, "ne_10m_land.zip"))
    print(" Natural Earth land", "ok" if ok else "FAILED")

# ------------------------------------------------------------------ 3. GSOD
def gsod():
    d = os.path.join(OUT, "gsod"); os.makedirs(d, exist_ok=True)
    hist = os.path.join(d, "isd-history.csv")
    get("https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv", hist)
    st = pd.read_csv(hist)
    st = st[(st.LAT <= AREA[0]) & (st.LAT >= AREA[2]) & (st.LON >= AREA[1]) & (st.LON <= AREA[3])]
    st = st[pd.to_numeric(st.END, errors="coerce") >= START_YEAR * 10000]
    st["ID"] = st.USAF.astype(str).str.zfill(6) + st.WBAN.astype(str).str.zfill(5)
    st.to_csv(os.path.join(d, "stations_in_box.csv"), index=False)
    print(f" GSOD: {len(st)} stations in the box")
    for sid in st.ID:
        for y in range(START_YEAR, END_YEAR + 1):
            url = f"https://www.ncei.noaa.gov/data/global-summary-of-the-day/access/{y}/{sid}.csv"
            get(url, os.path.join(d, str(y), f"{sid}.csv"))
        print("  station", sid, "done")

if __name__ == "__main__":
    parts = sys.argv[1:] or ["power", "gsod", "era5", "coast"]
    os.makedirs(OUT, exist_ok=True)
    if "power" in parts: power_neighbours()
    if "gsod" in parts: gsod()
    if "coast" in parts: natural_earth()
    if "era5" in parts: era5land()
    if "soil" in parts: era5land_soil()
    print("Finished. Tell Claude the folder", os.path.abspath(OUT), "is ready.")
