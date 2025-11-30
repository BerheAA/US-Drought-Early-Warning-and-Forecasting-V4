
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import Point

CHIRPS_SPI_FILE = Path(r"/path/to/CHIRPS_SPI_US.nc")
SOIL_FILE = Path(r"/path/to/soil_moisture_percentile_US.nc")
STATES_SHP = Path(r"/path/to/us_states_shapefile.shp")
OUT_CSV = Path(r"./data/spi_soil_by_state_weekly.csv")

TIME_NAME = "time"
LAT_NAME = "lat"
LON_NAME = "lon"

SPI30_VAR = "spi_30"
SPI90_VAR = "spi_90"
SOIL_PCT_VAR = "soil_pct"


def load_states_latlon():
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
    states = states.to_crs("EPSG:4326")
    return states


def build_grid_points(ds: xr.Dataset):
    states = load_states_latlon()

    lats = ds[LAT_NAME].values
    lons = ds[LON_NAME].values
    lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
    flat_lat = lat_grid.ravel()
    flat_lon = lon_grid.ravel()

    df_pts = pd.DataFrame({"lat": flat_lat, "lon": flat_lon})
    geometry = [Point(lon, lat) for lat, lon in zip(flat_lat, flat_lon)]
    gdf_pts = gpd.GeoDataFrame(df_pts, geometry=geometry, crs="EPSG:4326")

    joined = gpd.sjoin(gdf_pts, states[["state", "abbr", "geometry"]], how="left", predicate="within")
    joined = joined.dropna(subset=["state", "abbr"]).copy().reset_index(drop=True)
    joined["point_idx"] = np.arange(len(joined))
    return joined, states


def ds_to_state_means(ds_spi: xr.Dataset, ds_soil: xr.Dataset) -> pd.DataFrame:
    ds_spi = ds_spi.rename({LAT_NAME: "lat", LON_NAME: "lon"}).sortby(["lat", "lon"])
    ds_soil = ds_soil.rename({LAT_NAME: "lat", LON_NAME: "lon"}).sortby(["lat", "lon"])

    gdf_pts, states = build_grid_points(ds_spi)

    spi = ds_spi[[SPI30_VAR, SPI90_VAR]].stack(points=("lat", "lon"))
    soil = ds_soil[[SOIL_PCT_VAR]].stack(points=("lat", "lon"))

    df_spi = spi.to_dataframe().reset_index()
    df_soil = soil.to_dataframe().reset_index()
    df_all = df_spi.merge(df_soil, on=["time", "points"], how="inner")

    lat_vals = ds_spi["lat"].values
    lon_vals = ds_spi["lon"].values
    lat_grid, lon_grid = np.meshgrid(lat_vals, lon_vals, indexing="ij")
    flat_lat = lat_grid.ravel()
    flat_lon = lon_grid.ravel()

    df_points = pd.DataFrame({"points": np.arange(flat_lat.size), "lat": flat_lat, "lon": flat_lon})
    gdf_pts["lat_r"] = gdf_pts["lat"].round(4)
    gdf_pts["lon_r"] = gdf_pts["lon"].round(4)
    df_points["lat_r"] = df_points["lat"].round(4)
    df_points["lon_r"] = df_points["lon"].round(4)

    df_pts_states = df_points.merge(
        gdf_pts[["point_idx", "lat_r", "lon_r", "state", "abbr"]],
        how="inner",
        on=["lat_r", "lon_r"],
    )

    df_all = df_all.merge(df_pts_states[["points", "state", "abbr"]], how="inner", on="points")

    df_state = (
        df_all.groupby(["time", "state", "abbr"], as_index=False)[[SPI30_VAR, SPI90_VAR, SOIL_PCT_VAR]]
        .mean()
    )
    df_state = df_state.rename(
        columns={
            "time": "date",
            SPI30_VAR: "spi30",
            SPI90_VAR: "spi90",
            SOIL_PCT_VAR: "soil_pct",
        }
    )
    df_state["date"] = pd.to_datetime(df_state["date"])
    return df_state


def main():
    print(f"Loading CHIRPS-SPI: {CHIRPS_SPI_FILE}")
    ds_spi = xr.open_dataset(CHIRPS_SPI_FILE)
    print(f"Loading soil moisture: {SOIL_FILE}")
    ds_soil = xr.open_dataset(SOIL_FILE)

    common_times = np.intersect1d(ds_spi[TIME_NAME].values, ds_soil[TIME_NAME].values)
    if common_times.size == 0:
        raise ValueError("No overlapping time steps between CHIRPS-SPI and soil datasets.")
    ds_spi = ds_spi.sel({TIME_NAME: common_times})
    ds_soil = ds_soil.sel({TIME_NAME: common_times})

    df_state = ds_to_state_means(ds_spi, ds_soil)
    df_state = df_state.sort_values(["date", "state", "abbr"])

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_state.to_csv(OUT_CSV, index=False)
    print(f"Saved {len(df_state)} rows to {OUT_CSV}")


if __name__ == "__main__":
    main()
