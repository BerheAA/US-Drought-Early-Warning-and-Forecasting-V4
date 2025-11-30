
from pathlib import Path

import xarray as xr
import xclim as xc

CHIRPS_INPUT = Path(r"/path/to/CHIRPS_daily.nc")
CHIRPS_SPI_OUTPUT = Path(r"/path/to/CHIRPS_SPI_US.nc")

PRECIP_VAR = "precip"
TIME_NAME = "time"
LAT_NAME = "lat"
LON_NAME = "lon"

SCALE_30 = 30
SCALE_90 = 90
FREQ = "D"


def open_chirps_dataset(path: Path) -> xr.Dataset:
    if path.is_file():
        ds = xr.open_dataset(path)
    elif path.is_dir():
        files = sorted(path.glob("*.nc"))
        if not files:
            raise FileNotFoundError(f"No .nc files found in directory {path}")
        ds = xr.open_mfdataset(files, combine="by_coords")
    else:
        raise FileNotFoundError(f"{path} does not exist")

    if PRECIP_VAR not in ds.data_vars:
        raise KeyError(f"Variable '{PRECIP_VAR}' not found, available: {list(ds.data_vars)}")

    ds = ds.sortby(TIME_NAME)
    return ds


def compute_spi_from_chirps(ds: xr.Dataset) -> xr.Dataset:
    pr = ds[PRECIP_VAR]
    pr.attrs.setdefault("units", "mm/d")

    print("Computing SPI-30 ...")
    spi30 = xc.indices.spi(pr, freq=FREQ, scale=SCALE_30)
    spi30.name = "spi_30"
    spi30.attrs["long_name"] = "Standardized Precipitation Index (30-day)"
    spi30.attrs["scale_days"] = SCALE_30

    print("Computing SPI-90 ...")
    spi90 = xc.indices.spi(pr, freq=FREQ, scale=SCALE_90)
    spi90.name = "spi_90"
    spi90.attrs["long_name"] = "Standardized Precipitation Index (90-day)"
    spi90.attrs["scale_days"] = SCALE_90

    ds_spi = xr.Dataset({"spi_30": spi30, "spi_90": spi90})
    ds_spi.attrs.update(
        {
            "source": "Computed from CHIRPS daily precipitation",
            "spi_method": "xclim.indices.spi",
            "freq": FREQ,
        }
    )
    return ds_spi


def main():
    print(f"Opening CHIRPS dataset from {CHIRPS_INPUT} ...")
    ds_chirps = open_chirps_dataset(CHIRPS_INPUT)

    print("Computing SPI-30 and SPI-90 ...")
    ds_spi = compute_spi_from_chirps(ds_chirps)

    CHIRPS_SPI_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving to {CHIRPS_SPI_OUTPUT} ...")
    encoding = {v: {"zlib": True, "complevel": 4} for v in ds_spi.data_vars}
    ds_spi.to_netcdf(CHIRPS_SPI_OUTPUT, encoding=encoding)
    print("Done.")


if __name__ == "__main__":
    main()
