
import datetime as dt
from pathlib import Path

import geopandas as gpd
import pandas as pd

USDM_SHAPE_DIR = Path(r"/path/to/usdm_shapefiles")
STATES_SHP = Path(r"/path/to/us_states_shapefile.shp")
OUT_CSV = Path(r"./data/usdm_by_state_weekly.csv")

EQUAL_AREA_CRS = "EPSG:5070"
USDM_CATEGORY_FIELD = "DM"

USDM_CATEGORY_MAP = {
    "None": -1,
    "D0": 0,
    "D1": 1,
    "D2": 2,
    "D3": 3,
    "D4": 4,
}


def load_states():
    states = gpd.read_file(STATES_SHP)
    states = states.rename(columns={"NAME": "state", "STUSPS": "abbr"})
    allowed = {
        "AL","AK","AZ","AR","CA","CO","CT","DE","FL","GA",
        "HI","ID","IL","IN","IA","KS","KY","LA","ME","MD",
        "MA","MI","MN","MS","MO","MT","NE","NV","NH","NJ",
        "NM","NY","NC","ND","OH","OK","OR","PA","RI","SC",
        "SD","TN","TX","UT","VT","VA","WA","WV","WI","WY",
    }
    states = states[states["abbr"].isin(allowed)].copy()
    states = states.to_crs(EQUAL_AREA_CRS)
    states["state_area_m2"] = states.geometry.area
    return states


def parse_usdm_date(shp_path: Path) -> dt.date:
    stem = shp_path.stem
    digits = "".join(ch for ch in stem if ch.isdigit())
    if len(digits) >= 8:
        y, m, d = int(digits[:4]), int(digits[4:6]), int(digits[6:8])
        return dt.date(y, m, d)
    return dt.date.fromtimestamp(shp_path.stat().st_mtime)


def process_one_usdm(shp_path: Path, states: gpd.GeoDataFrame) -> pd.DataFrame:
    map_date = parse_usdm_date(shp_path)
    print(f"Processing {shp_path.name} ({map_date})")

    usdm = gpd.read_file(shp_path)
    if USDM_CATEGORY_FIELD not in usdm.columns:
        raise ValueError(f"Field {USDM_CATEGORY_FIELD} not found in {shp_path.name}")

    usdm = usdm[[USDM_CATEGORY_FIELD, "geometry"]].copy()
    usdm["cat_str"] = usdm[USDM_CATEGORY_FIELD].astype(str)
    usdm["cat_num"] = usdm["cat_str"].map(USDM_CATEGORY_MAP).fillna(-1).astype(int)
    usdm = usdm.to_crs(EQUAL_AREA_CRS)

    inter = gpd.overlay(usdm, states, how="intersection")
    inter["area_m2"] = inter.geometry.area
    inter = inter[inter["area_m2"] > 0].copy()

    rows = []
    for (state, abbr), g in inter.groupby(["state", "abbr"]):
        state_area = states.loc[
            (states["state"] == state) & (states["abbr"] == abbr),
            "state_area_m2",
        ].iloc[0]

        drought = g["cat_num"] >= 0
        if drought.any():
            mean_usdm = (g.loc[drought, "cat_num"] * g.loc[drought, "area_m2"]).sum() / g.loc[drought, "area_m2"].sum()
            max_usdm = g.loc[drought, "cat_num"].max()
        else:
            mean_usdm = 0.0
            max_usdm = 0

        area_D0p = g.loc[g["cat_num"] >= 0, "area_m2"].sum()
        area_D1p = g.loc[g["cat_num"] >= 1, "area_m2"].sum()
        area_D2p = g.loc[g["cat_num"] >= 2, "area_m2"].sum()
        area_D3p = g.loc[g["cat_num"] >= 3, "area_m2"].sum()
        area_D4 = g.loc[g["cat_num"] == 4, "area_m2"].sum()

        rows.append(
            {
                "date": map_date.isoformat(),
                "state": state,
                "abbr": abbr,
                "usdm_mean": mean_usdm,
                "usdm_max": max_usdm,
                "pct_D0_plus": 100.0 * area_D0p / state_area,
                "pct_D1_plus": 100.0 * area_D1p / state_area,
                "pct_D2_plus": 100.0 * area_D2p / state_area,
                "pct_D3_plus": 100.0 * area_D3p / state_area,
                "pct_D4": 100.0 * area_D4 / state_area,
            }
        )

    return pd.DataFrame(rows)


def main():
    states = load_states()
    shp_files = sorted(USDM_SHAPE_DIR.glob("*.shp"))
    if not shp_files:
        raise FileNotFoundError(f"No .shp files found in {USDM_SHAPE_DIR}")

    all_rows = []
    for shp in shp_files:
        df_week = process_one_usdm(shp, states)
        all_rows.append(df_week)

    full = pd.concat(all_rows, ignore_index=True)
    full["date"] = pd.to_datetime(full["date"])
    full = full.sort_values(["date", "state", "abbr"])

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(OUT_CSV, index=False)
    print(f"Saved {len(full)} rows to {OUT_CSV}")


if __name__ == "__main__":
    main()
