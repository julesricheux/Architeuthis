# -*- coding: utf-8 -*-
"""
Topography and weather forecasts, as differentiable lookup tables.

Each data source follows the `load_data` pipeline of `ArchiteuthisData`.

Created on Thu Jan 15 14:02:43 2026

@author: jrich
"""

from __future__ import annotations

import os
import logging
import warnings
import contextlib

import cdsapi
import requests

import casadi as ca
import xarray as xr
import pandas as pd
import architeuthis.numpy as np

from herbie.misc import ANSI
from matplotlib.path import Path
from typing import Sequence, Union
from herbie import Herbie, HerbieLatest, FastHerbie
from scipy.ndimage import distance_transform_edt
from architeuthis.toolbox.string_formatting import get_request_id
from architeuthis.common import ArchiteuthisData, ArchiteuthisSpatialData, Datetime, ENSEMBLE_KEYS, FORECAST_KEYS, TOPOGRAPHY_KEYS, _CDS_URL, _HOME, _TOPOGRAPHY_URL, _USER_HOME, status
from architeuthis.copernicus import ANGLE_TOLERANCE, TIME_TOLERANCE, CopernicusMarineData, request_time
from architeuthis.credentials import MissingCredentialError, require_credentials


logging.getLogger("cdsapi").handlers.clear()


def preprocess(ds):
    """
    Drop the `step` variable, so that the files can be concatenated.
    """
    return ds.drop_vars("step", errors="ignore")


@contextlib.contextmanager
def _cfgrib_merge_defaults():
    """
    Keep the xarray merge defaults that cfgrib relies on, quietly.

    `cfgrib.open_datasets` groups the fields of a file by merging them
    with the default `compat`, and keeps apart those that conflict.
    xarray will change this default from "no_conflicts" to "override",
    which would merge conflicting fields, and warns at each such merge
    meanwhile: for the IFS 10 m gust with the 10 m wind, for example.
    The current default is pinned and this warning silenced, inside
    this context only.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="In a future version of xarray the default value for compat",
            category=FutureWarning,
        )
        try:
            pinned = xr.set_options(use_new_combine_kwarg_defaults=False)
        except ValueError:  # xarray before this option: nothing to pin
            pinned = contextlib.nullcontext()
        with pinned:
            yield


def open_grib(path: str, **kwargs) -> xr.Dataset:
    """
    Open a GRIB file as one dataset, whatever the levels of its fields.

    cfgrib reads one hypercube per level: the 10 m wind and the 2 m
    temperature of IFS, for example, each with its height as a scalar
    `heightAboveGround` coordinate. These level coordinates are dropped,
    the names of the variables (`u10`, `t2m`) telling the levels apart,
    so that the hypercubes merge into one dataset.

    Args:
        path: Path of the GRIB file.
        **kwargs: Arguments of `xarray.open_dataset`.

    Returns:
        The fields of the file, without their level coordinates.
    """
    import cfgrib  # loads ecCodes: on first use, not at import

    with _cfgrib_merge_defaults():
        grouped = cfgrib.open_datasets(path, **kwargs)

    datasets = []
    for dataset in grouped:
        levels = {variable.attrs.get("GRIB_typeOfLevel") for variable in dataset.data_vars.values()}
        scalar_levels = [name for name in levels if name in dataset.coords and dataset[name].ndim == 0]
        datasets.append(preprocess(dataset.drop_vars(scalar_levels)))

    return xr.merge(datasets, compat="override", combine_attrs="drop_conflicts")


class Topography(ArchiteuthisSpatialData):
    """
    ETOPO 2022 topography, as a signed distance to the boundary.

    `distance_to_iso0`, normally registered with `var_key="z"`, is in
    nautical miles: positive on land or inside exclusion zones and
    negative at sea. Coordinates are `lat` and `lon`.

    Args:
        name: Name of this object, used in status messages.
        min_lon: Western bound of the domain, in degrees.
        max_lon: Eastern bound of the domain, in degrees.
        min_lat: Southern bound of the domain, in degrees.
        max_lat: Northern bound of the domain, in degrees.
        depth_offset: Treats water shallower than this as land, in m.
        z_margin: Clearance added to the distance, in nm.
        exclusion_zones: `ExclusionZone` objects or lists of `[lat,
            lon]` points, rasterized into the field.
        verbose: Whether to report progress.
    """
    
    def __init__(
        self,
        name: str,
        min_lon: float = -180.,
        max_lon: float = 180.,
        min_lat: float = -90.,
        max_lat: float = 90.,
        depth_offset: float = 0.,
        z_margin: float = 0.,
        exclusion_zones: Sequence = [], # ExclusionZone objects or lists of [lat, lon] points
        verbose: bool = True,
    ):
        super().__init__(name, min_lon, max_lon, min_lat, max_lat, verbose)
        
        self.depth_offset = depth_offset
        self.z_margin = z_margin
        
        self.exclusion_zones = exclusion_zones
    
    def _locate_data(self):
        self.path = os.path.join(
            _HOME,
            "topo",
            "ETOPO_2022_v1_60s_N90W180_surface.nc"
        )
        
    def _download_data(self):
        url = _TOPOGRAPHY_URL
        
        if os.path.exists(self.path):
            self.info("🗺️ Topography already downloaded.")
        else:
            self.info("🗺️ Downloading topography...")
            try:
                # Send a GET request with stream=True to handle large files efficiently
                with requests.get(url, stream=True) as response:
                    # Raise an error if the download failed (e.g., 404 or 500 errors)
                    response.raise_for_status()
                    
                    # Open the local file in 'write binary' mode
                    with open(self.path, 'wb') as f:
                        # Iterate over the response data in 8KB chunks
                        for chunk in response.iter_content(chunk_size=8192):
                            if chunk: # Filter out keep-alive new chunks
                                f.write(chunk)
                
            except requests.exceptions.RequestException as e:
                status(f"💔 Topography could not be downloaded {e}")

    def _read_data(self):
        self.data = xr.open_dataset(self.path)[["z",]]

    def _convert_data(self):
        # =====================================================================
        # INITIAL CONVERSION
        # =====================================================================
        
        suffix = "z"
        lat = "lat"
        lon = "lon"
    
        self.data = self.data.transpose(lat, lon)
    
        self.data[lon] = ((self.data[lon] + 180.) % 360.) - 180.
        self.data = self.data.sortby(lon)
        self.data = self.data.sortby(lat)
    
        self.data = self.data.sel({
            lat: slice(self.min_lat, self.max_lat),
            lon: slice(self.min_lon, self.max_lon),
        })
        
        # Extract the topography variable
        topo = self.data[suffix].to_numpy()
        
        # =====================================================================
        # ADD EXCLUSION ZONES
        # =====================================================================
        
        # Flatten coordinate grids
        # 1D coordinates
        LATS_1D = self.data[lat].values  # shape (nlat,)
        LONS_1D = self.data[lon].values  # shape (nlon,)
        
        # Create 2D meshgrid
        LONS, LATS = np.meshgrid(LONS_1D, LATS_1D)  # shapes (nlat, nlon)
        
        # Flatten into N x 2 array of (lat, lon)
        points = np.column_stack((LATS.ravel(), LONS.ravel()))
        
        # Compute mask for all exclusion zones
        mask_total = np.zeros(LATS.shape, dtype=bool)
        for polygon_coords in self.exclusion_zones:
            if len(polygon_coords) < 3:
                # e.g. the iceberg zone when no IIP bulletin could be fetched
                zone_name = getattr(polygon_coords, "name", "an exclusion zone")
                status(f"⚠️ Warning: skipping {zone_name}, which has fewer than 3 points.")
                continue
            poly_path = Path(polygon_coords)
            mask_total |= poly_path.contains_points(points).reshape(LATS.shape)
        
        # Apply z value inside exclusion zones
        z_exclude = 1e3
        topo[mask_total] = z_exclude
        
        if mask_total.sum():
            self.info(f"⛔ Updated {mask_total.sum()} points inside exclusion zones.")
            
        # =====================================================================
        # COMPUTE DISTANCE TO SHORE
        # =====================================================================
        
        white = (topo >= -self.depth_offset)
        black = ~white
        
        dlat_deg = float(np.abs(np.mean(np.diff(LATS_1D))))
        dlon_deg = float(np.abs(np.mean(np.diff(LONS_1D))))
        mean_lat = float(np.mean(LATS_1D))

        NM_PER_DEG_LAT = 60.
        
        # Anisotropic sampling (nm per grid step) so the "which pixel is
        # nearest" search isn't fooled by longitude cells shrinking at
        # higher latitude.
        sampling = (
            dlat_deg * NM_PER_DEG_LAT,
            dlon_deg * NM_PER_DEG_LAT * np.cos(np.radians(mean_lat)),
        )
    
        # dist_to_black = np.sqrt(distance_transform_edt(white))
        dist_to_black = distance_transform_edt(white, sampling=sampling)
        dist_to_white = distance_transform_edt(black, sampling=sampling)
    
        signed_dist_np = np.where(
            white,
            dist_to_black,
            -dist_to_white
        ) + self.z_margin
        
        # signed_dist_np = np.fmax(signed_dist_np, 0.)
    
        signed_dist = xr.DataArray(
            signed_dist_np,
            dims=(lat, lon),
            coords={
                lat: self.data[lat],
                lon: self.data[lon],
            },
            name="distance_to_iso0",
        )
    
        self.data["distance_to_iso0"] = signed_dist
        
    def add_interpolator(
        self,
        var_dim: str,
        latitude_dim: str,
        longitude_dim: str,
        var_key: str = None,
        latitude_slice: slice = slice(None, None, None),
        longitude_slice: slice = slice(None, None, None),
        method: str = "linear",
    ):
        """
        Build the lookup table of a variable of the topography.

        It is queried with a dict keyed by `latitude` and `longitude`,
        whatever the names of the coordinates.

        Args:
            var_dim: Name of the variable, normally `distance_to_iso0`.
            latitude_dim: Name of the latitude coordinate.
            longitude_dim: Name of the longitude coordinate.
            var_key: Key of the lookup table, by default `var_dim`.
            latitude_slice: Slice of the latitudes.
            longitude_slice: Slice of the longitudes.
            method: Interpolation method, "linear", "bspline" or
                "nearest".
        """
        if var_key is None:
            var_key = var_dim
        
        coord_dims = [latitude_dim, longitude_dim]
        coord_slices = [latitude_slice, longitude_slice]
        
        super().add_interpolator(
            var_dim,
            coord_dims,
            coord_slices,
            var_key,
            method,
            coord_keys=TOPOGRAPHY_KEYS,
        )


class Forecast(ArchiteuthisSpatialData):
    """
    Base class of the forecasts, on a time, latitude and longitude grid.

    Args:
        name: Name of this object, used in status messages.
        date: Base time of the forecast. If None, the latest one is
            found by `_find_latest`.
        fxx: Lead times of the forecast.
        min_lon: Western bound of the domain, in degrees.
        max_lon: Eastern bound of the domain, in degrees.
        min_lat: Southern bound of the domain, in degrees.
        max_lat: Northern bound of the domain, in degrees.
        time_unit: Resolution used to convert times to floats, "s" for
            epoch seconds.
        verbose: Whether to report progress.
    """
    
    def __init__(
        self,
        name: str,
        date: Union[Datetime, list[Datetime]],
        fxx: Union[int, list[int]],
        min_lon: float = -180.,
        max_lon: float = 180.,
        min_lat: float = -90.,
        max_lat: float = 90.,
        time_unit: str = "s",
        verbose: bool = True,
    ):
        super().__init__(name, min_lon, max_lon, min_lat, max_lat, verbose)
        
        if date is None:
            date = self._find_latest()
            
        self.f00: Sequence[float] = date
        self.fxx: Sequence[float] = fxx
        
        self.time_unit = time_unit
    
    @property
    def forecast_time(self):
        """
        The base time of the forecast, `f00`.
        """
        return self.f00
    
    @property
    def valid_time(self):
        """
        The lead times of the forecast, `fxx`.
        """
        return self.fxx
    
    def _find_latest(self):
        pass
    
    def add_interpolator(
        self,
        var_dim: str,
        time_dim: str,
        latitude_dim: str,
        longitude_dim: str,
        var_key: str = None,
        time_slice: slice = slice(None, None, None),
        latitude_slice: slice = slice(None, None, None),
        longitude_slice: slice = slice(None, None, None),
        method: str = "linear",
        fac: float = 1.0,
        
    ):
        """
        Build the lookup table of a variable of the forecast.

        It is queried with a dict keyed by `valid_time`, `latitude` and
        `longitude`, whatever the names of the coordinates.

        Args:
            var_dim: Name of the variable in the data.
            time_dim: Name of the time coordinate.
            latitude_dim: Name of the latitude coordinate.
            longitude_dim: Name of the longitude coordinate.
            var_key: Key of the lookup table, by default `var_dim`.
            time_slice: Slice of the times.
            latitude_slice: Slice of the latitudes.
            longitude_slice: Slice of the longitudes.
            method: Interpolation method, "linear", "bspline" or
                "nearest".
            fac: Factor applied to the values, to correct or convert
                them.
        """
        if var_key is None:
            var_key = var_dim
        
        coord_dims = [time_dim, latitude_dim, longitude_dim]
        coord_slices = [time_slice, latitude_slice, longitude_slice]
        
        super().add_interpolator(
            var_dim,
            coord_dims,
            coord_slices,
            var_key,
            method,
            fac,
            coord_keys=FORECAST_KEYS,
        )

    def add_wave_components(
        self,
        swh_dim: str = "swh",
        mwd_dim: str = "mwd",
        u_dim: str = "uw",
        v_dim: str = "vw",
    ):
        """
        Add the east and north components of the waves to the data.

        Interpolating a direction jumps from 360 to 0 deg, so the
        routing interpolates these components instead and takes the
        direction back with `arctan2`, as for the wind. They point where
        the waves go, like `u10` and `v10`, and are weighted by the wave
        energy:

            uw = -swh**2 * sin(mwd)
            vw = -swh**2 * cos(mwd)

        in m². With this weight, a large sea sets the direction between
        grid points rather than a calm cell, and land and missing
        values, where `swh` is NaN and becomes 0, do not count. `swh` is
        still interpolated on its own for the height, because the norm
        of interpolated components underestimates it where directions
        differ. Call this method after `load_data` and before
        `add_interpolator`.

        Args:
            swh_dim: Name of the significant wave height, in m.
            mwd_dim: Name of the mean wave direction, in degrees, where
                the waves come from: `mwd` for IFS, `dirpw` for GFS.
            u_dim: Name given to the east component.
            v_dim: Name given to the north component.

        Example:
            >>> wave.load_data()
            >>> wave.add_wave_components()
            >>> for key in ("swh", "uw", "vw"):
            ...     wave.add_interpolator(
            ...         key, "valid_time", "latitude", "longitude"
            ...     )
        """
        energy = self.data[swh_dim] ** 2
        direction = self.data[mwd_dim]

        self.data[u_dim] = -energy * np.sind(direction)
        self.data[v_dim] = -energy * np.cosd(direction)
        for dim in (u_dim, v_dim):
            self.data[dim].attrs = {"units": "m**2"}

        self.info(f"➕ Added {u_dim} and {v_dim}: {swh_dim}² components along {mwd_dim} to {self.name} data.")


# The fields that the routing reads from each source of the environment, in m/s
# for the wind and current, m and m² for the waves (see add_wave_components).
ENVIRONMENT_FIELDS = {
    "atmosphere": ("u10", "v10"),
    "wave": ("swh", "uw", "vw"),
    "current": ("uo", "vo"),
}


def _calm_field(x: dict):
    """
    Zero at each point of a query, as a column.

    The zeros do not depend on the query, so the routing takes no
    derivative of them, even where the direction of a zero vector, the
    wind or the waves, is undefined. They are MX for a symbolic query,
    so that the routing computes with CasADi only: NumPy functions turn
    DM into NumPy arrays from casadi 3.8, which a table query would then
    broadcast to a square. DM otherwise.
    """
    size = max(
        value.shape[0] if isinstance(value, (ca.MX, ca.SX, ca.DM)) else int(np.size(value))
        for value in x.values()
    )
    symbolic = next((value for value in x.values() if isinstance(value, (ca.MX, ca.SX))), None)
    return ca.DM.zeros(size, 1) if symbolic is None else type(symbolic).zeros(size, 1)


def calm_forecast(
    source: str,
    name: str = None,
    verbose: bool = False,
) -> Forecast:
    """
    A forecast without data whose routing fields are zero.

    It stands for a missing source of the environment: a calm wind, a
    flat sea or no current. Its models are the fields that the routing
    reads from that source, `ENVIRONMENT_FIELDS[source]`, defined with
    `add_function` on the `valid_time`, `latitude` and `longitude` of
    the queries. `RoutingAnalysis` builds one for each of `atmosphere`,
    `wave` and `current` left to None. Other models can be added to
    it, a constant air temperature for example.

    Args:
        source: "atmosphere" (`u10`, `v10`), "wave" (`swh`, `uw`, `vw`)
            or "current" (`uo`, `vo`).
        name: Name of the forecast, by default `calm_<source>`.
        verbose: Whether to report the models added.

    Returns:
        A `Forecast` whose `data` is None.

    Example:
        >>> wave = calm_forecast("wave")
        >>> wave("swh", {
        ...     "valid_time": t,
        ...     "latitude": 47.,
        ...     "longitude": -5.,
        ... })
    """
    if source not in ENVIRONMENT_FIELDS:
        raise ValueError(f"calm_forecast: source is one of {list(ENVIRONMENT_FIELDS)}, not {source!r}.")

    forecast = Forecast(f"calm_{source}" if name is None else name, date=None, fxx=None, verbose=verbose)
    for key in ENVIRONMENT_FIELDS[source]:
        forecast.add_function(key, _calm_field, FORECAST_KEYS)
    return forecast


class HerbieForecast(Forecast):
    """
    Base class of the GRIB2 forecasts downloaded with Herbie.

    Args:
        name: Name of this object, used in status messages.
        model: Herbie model, such as "ifs" or "gfs".
        product: Herbie product of this model.
        regex: Search string that selects the GRIB2 variables.
        date: Base time of the forecast, by default the latest one.
        fxx: Lead times of the forecast, in hours.
        min_lon: Western bound of the domain, in degrees.
        max_lon: Eastern bound of the domain, in degrees.
        min_lat: Southern bound of the domain, in degrees.
        max_lat: Northern bound of the domain, in degrees.
        time_unit: Resolution used to convert times to floats, "s" for
            epoch seconds.
        verbose: Whether to report progress.
    """

    def __init__(
        self,
        name: str,
        model: str,
        product: str,
        regex: str = None,
        date: Union[Datetime, list[Datetime]] = None,
        fxx: Union[int, list[int]] = [0],
        min_lon: float = -180.,
        max_lon: float = 180.,
        min_lat: float = -90.,
        max_lat: float = 90.,
        time_unit: str = "s",
        verbose: bool = True,
    ):
        self.model = model
        self.product = product
        self.regex = regex
        
        # TODO use the regex parser to separate variables and levels, provisioning the implementation of HRDPS
        
        self.__FH = None
        
        super().__init__(name, date, fxx, min_lon, max_lon, min_lat, max_lat, time_unit, verbose)
        
    def _find_latest(self):
        self.info(f"📅 Date is not specified. Retrieving latest {self.model.upper()} {ANSI.orange}GRIB2 files.{ANSI.reset}")
        # print(f"📅 Date is not specified. Retrieving latest {self.model.upper()} {self.product.upper()} {ANSI.orange}GRIB2 files.{ANSI.reset}")
        return HerbieLatest(model=self.model, product=self.product).valid_date
        
    def _locate_data(self):
        self.__FH = FastHerbie(
            [self.f00],
            model=self.model,
            product=self.product,
            fxx=self.fxx,
        )
        
    def _download_data(self):
        if self.__FH is None:
            self.locate_data()
        self.info(f"⬇️ Downloading {self.name} data ...")
        self.path = self.__FH.download(self.regex,)
        self.info("✅ Download completed.")
        
    def _convert_data(self):
        self.data["longitude"] = ((self.data["longitude"] + 180.) % 360.) - 180.
        self.data = self.data.sortby("valid_time")
        self.data = self.data.sortby("latitude")
        self.data = self.data.sortby("longitude")
        
        self.data = (
            self.data
            .sel(
                latitude=slice(self.min_lat, self.max_lat),
                longitude=slice(self.min_lon, self.max_lon),
            )
            .load()
            .squeeze()
        )
        
        self.data["valid_time"] = self.data["valid_time"].astype(f"datetime64[{self.time_unit}]").astype(float)
        
        time = self.data["valid_time"].to_numpy()
        expanded_time = np.append(time, [time.max()+1e6, time.max()+1e7])

        self.data = self.data.reindex(
            {"valid_time": expanded_time},
            fill_value=0.
        )
        

class DeterministicHerbieForecast(HerbieForecast):
    """
    A forecast of a single member, downloaded with Herbie.

    Args:
        name: Name of this object, used in status messages.
        model: Herbie model, such as "ifs" or "gfs".
        product: Herbie product of this model.
        regex: Search string that selects the GRIB2 variables.
        date: Base time of the forecast, by default the latest one.
        fxx: Lead times of the forecast, in hours.
        min_lon: Western bound of the domain, in degrees.
        max_lon: Eastern bound of the domain, in degrees.
        min_lat: Southern bound of the domain, in degrees.
        max_lat: Northern bound of the domain, in degrees.
        time_unit: Resolution used to convert times to floats, "s" for
            epoch seconds.
        verbose: Whether to report progress.
    """

    def __init__(
        self,
        name: str,
        model: str,
        product: str = None,
        regex: str = None,
        date: Union[Datetime, list[Datetime]] = None,
        fxx: Union[int, list[int]] = [0],
        min_lon: float = -180.,
        max_lon: float = 180.,
        min_lat: float = -90.,
        max_lat: float = 90.,
        time_unit: str = "s",
        verbose: bool = True,
    ):
        super().__init__(name, model, product, regex, date, fxx, min_lon, max_lon, min_lat, max_lat, time_unit, verbose)
        
    def _read_data(self):
        # One dataset per file, whatever the levels of its fields (10 m wind and
        # 2 m temperature, for example), then concatenated along valid_time.
        # No .idx files: Herbie rewrites the subsets at each download, so cfgrib
        # found its index files incompatible and warned at every read.
        datasets = [
            open_grib(
                path,
                backend_kwargs={"indexpath": ""},
                decode_timedelta=False,
                decode_times=True,
            )
            for path in self.path
        ]
        self.data = xr.combine_nested(
            datasets,
            concat_dim=["valid_time"],
            coords="minimal", # for concatenation compatibility
            compat="no_conflicts",
        )

        
def _regrid_to_lat_lon(data: xr.Dataset, crs, latitude, longitude, skip: int = 5) -> xr.Dataset:
    """
    Interpolate a dataset on a regular latitude and longitude grid.

    The dataset is on a projected `x`, `y` grid, with 2D `latitude` and
    `longitude` coordinates.

    Args:
        data: The dataset, with `x` and `y` dimensions.
        crs: Coordinate reference system of the projected grid.
        latitude, longitude: The target coordinates.
        skip: Keeps one point out of `skip` of the 2D coordinates to
            find the extent of the grid.
    """
    import pyproj

    # Geographic lat/lon towards the projected grid
    transformer = pyproj.Transformer.from_crs(pyproj.CRS("EPSG:4326"), crs, always_xy=True)

    x_raw, y_raw = transformer.transform(
        data.longitude[::skip, ::skip],
        data.latitude[::skip, ::skip],
    )

    lon2d, lat2d = np.meshgrid(longitude, latitude)
    x_target, y_target = transformer.transform(lon2d, lat2d)

    # Target points in grid indices
    x_target = (x_target - x_raw.min()) / (x_raw.max() - x_raw.min()) * data.sizes["x"]
    y_target = (y_target - y_raw.min()) / (y_raw.max() - y_raw.min()) * data.sizes["y"]

    coords = {"lat_new": latitude, "lon_new": longitude}
    regridded = data.interp(
        x=xr.DataArray(x_target, dims=("lat_new", "lon_new"), coords=coords),
        y=xr.DataArray(y_target, dims=("lat_new", "lon_new"), coords=coords),
        method="linear",
    )

    return (
        regridded
        .drop_vars(["latitude", "longitude"], errors="ignore")
        .rename({"lat_new": "latitude", "lon_new": "longitude"})
        .transpose("valid_time", "latitude", "longitude")
    )


class HRDPSForecast(DeterministicHerbieForecast):
    """
    The 10 m wind of HRDPS continental.

    It is regridded from its rotated grid on a regular latitude and
    longitude grid, as routing requires.

    The positions and the wind speed are right, but not yet the wind
    direction: the components of the files are relative to the rotated
    grid (`uvRelativeToGrid` = 1) and are not rotated here, about 45 deg
    off around Saint-Pierre-et-Miquelon.

    Args:
        name: Name of the forecast.
        date: Forecast base time. The latest run by default.
        fxx: Lead times, in hours.
        min_lon, max_lon, min_lat, max_lat: Area to keep, inside the
            area of the model.
        resolution: Step of the regular grid, in degrees. About 2.5 km
            by default.
    """

    VARIABLES = ("UGRD", "VGRD")
    LEVEL = "AGL-10m"

    def __init__(
        self,
        name: str = "wind_hrdps",
        date: Union[Datetime, list[Datetime]] = None,
        fxx: Union[int, list[int]] = tuple(range(0, 49)),
        min_lon: float = -180.,
        max_lon: float = 180.,
        min_lat: float = -90.,
        max_lat: float = 90.,
        resolution: float = 0.0225,
        time_unit: str = "s",
        verbose: bool = True,
    ):
        self.resolution = resolution

        super().__init__(
            name,
            model="hrdps",
            product="continental",
            date=date,
            fxx=list(fxx),
            min_lon=min_lon,
            max_lon=max_lon,
            min_lat=min_lat,
            max_lat=max_lat,
            time_unit=time_unit,
            verbose=verbose,
        )

    def _find_latest(self):
        # HerbieLatest only looks on AWS and NOMADS by default, and HRDPS is only on the MSC Datamart.
        return HerbieLatest(
            model=self.model,
            product=self.product,
            priority=["msc"],
            variable="TMP",
            level="AGL-2m",
        ).valid_date

    def _locate_data(self):
        pass

    def _download_data(self):
        self.info(f"⬇️ Downloading {self.name} data ...")
        self.path = [
            FastHerbie(
                [self.f00],
                model=self.model,
                product=self.product,
                fxx=self.fxx,
                variable=variable,
                level=self.LEVEL,
            ).download()
            for variable in self.VARIABLES
        ]
        self.info("✅ Download completed.")

    def _read_data(self):
        data = xr.merge([
            xr.open_mfdataset(
                paths,
                engine="cfgrib",
                decode_timedelta=False,
                decode_times=True,
                combine="nested",
                concat_dim=["valid_time"],
                coords="different",
                compat="no_conflicts",
            )
            for paths in self.path
        ])

        # The files of the wind do not give the projection of the grid: it is read from another field.
        crs = Herbie(
            self.f00,
            model=self.model,
            product=self.product,
            fxx=0,
            variable="TMP",
            level="AGL-2m",
        ).xarray().herbie.crs

        self.data = _regrid_to_lat_lon(
            data,
            crs,
            np.arange(self.min_lat, self.max_lat + self.resolution, self.resolution),
            np.arange(self.min_lon, self.max_lon + self.resolution, self.resolution),
        )


class EnsembleHerbieForecast(HerbieForecast):
    """
    A forecast of several members, downloaded with Herbie.

    Args:
        name: Name of this object, used in status messages.
        model: Herbie model, such as "ifs" or "gfs".
        product: Herbie product of this model, an ensemble one.
        regex: Search string that selects the GRIB2 variables.
        date: Base time of the forecast, by default the latest one.
        fxx: Lead times of the forecast, in hours.
        min_lon: Western bound of the domain, in degrees.
        max_lon: Eastern bound of the domain, in degrees.
        min_lat: Southern bound of the domain, in degrees.
        max_lat: Northern bound of the domain, in degrees.
        time_unit: Resolution used to convert times to floats, "s" for
            epoch seconds.
        verbose: Whether to report progress.
    """

    def __init__(
        self,
        name: str,
        model: str,
        product: str,
        regex: str = None,
        date: Union[Datetime, list[Datetime]] = None,
        fxx: Union[int, list[int]] = [0],
        min_lon: float = -180.,
        max_lon: float = 180.,
        min_lat: float = -90.,
        max_lat: float = 90.,
        time_unit: str = "s",
        verbose: bool = True,
    ):
        super().__init__(name, model, product, regex, date, fxx, min_lon, max_lon, min_lat, max_lat, time_unit, verbose)
        self.members = []
        self.m = self.members
    
    def _read_data(self):
        self.data = xr.open_mfdataset(
            list(self.path),
            engine="cfgrib",
            decode_timedelta=False,
            decode_times=True,
            combine="nested",
            concat_dim=["valid_time"],
            # coords="different",
            coords="minimal", # for concatenation compatibility
            compat="no_conflicts",
            preprocess=preprocess, # for concatenation compatibility
            filter_by_keys={"dataType": "pf"},
        )
    
    def add_interpolator(
        self,
        var_dim: str,
        time_dim: str,
        member_dim: str,
        latitude_dim: str,
        longitude_dim: str,
        var_key: str = None,
        time_slice: slice = slice(None, None, None),
        member_slice: slice = slice(None, None, None),
        latitude_slice: slice = slice(None, None, None),
        longitude_slice: slice = slice(None, None, None),
        method: str = "linear",
        fac: float = 1.0,
    ):
        """
        Build the lookup table of a variable of the ensemble.

        The array is positional: its order must be (time, member, lat,
        lon). It is queried with a dict keyed by `valid_time`, `member`,
        `latitude` and `longitude`, whatever the names of the
        coordinates.

        Args:
            var_dim: Name of the variable in the data.
            time_dim: Name of the time coordinate.
            member_dim: Name of the member coordinate.
            latitude_dim: Name of the latitude coordinate.
            longitude_dim: Name of the longitude coordinate.
            var_key: Key of the lookup table, by default `var_dim`.
            time_slice: Slice of the times.
            member_slice: Slice of the members.
            latitude_slice: Slice of the latitudes.
            longitude_slice: Slice of the longitudes.
            method: Interpolation method, "linear", "bspline" or
                "nearest".
            fac: Factor applied to the values, to correct or convert
                them.
        """
        if var_key is None:
            var_key = var_dim

        # The array is positional: this order must be the one of the data,
        # (time, member, lat, lon).
        coord_dims = [time_dim, member_dim, latitude_dim, longitude_dim]
        coord_slices = [time_slice, member_slice, latitude_slice, longitude_slice]

        ArchiteuthisData.add_interpolator(
            self,
            var_dim,
            coord_dims,
            coord_slices,
            var_key,
            method,
            fac,
            coord_keys=ENSEMBLE_KEYS,
        )

          
# Points per dimension of the grid of an empty Copernicus dataset, enough for
# the slices of an interpolator, and its period when the request has no end.
EMPTY_GRID_SIZE = 25
EMPTY_PERIOD = pd.Timedelta(10, unit="D")


class CopernicusForecast(CopernicusMarineData, Forecast):
    """
    A forecast of the Copernicus Marine Service (CMEMS).

    Credentials come from `CMEMS_USER` and `CMEMS_PWD`, read from the
    environment or the credential store when downloading (see
    `architeuthis.credentials`), else from `copernicusmarine login`.

    The files of `~/data/cmems/` are searched before the server is
    asked, by their own coordinates: a request with a `date` and an
    `end` that was downloaded before is read from its file, without a
    connection or credentials. When the download fails, the forecast
    falls back on a file that covers the domain and the start of the
    period, and without one on an empty dataset (`empty` is then True):
    the variables without values on a coarse grid of the domain and the
    period, which the interpolators read as zero, so that a routing
    still runs, without this forecast. Both come with a ⚠️ status.
    Missing credentials are still an error when no file can be used.

    Args:
        name: Name of this object, used in status messages.
        dataset: Identifier of the CMEMS dataset.
        variables: Variables to download.
        date: Start of the period to download.
        end: End of the period to download.
        min_lon: Western bound of the domain, in degrees.
        max_lon: Eastern bound of the domain, in degrees.
        min_lat: Southern bound of the domain, in degrees.
        max_lat: Northern bound of the domain, in degrees.
        time_unit: Resolution used to convert times to floats, "s" for
            epoch seconds.
        verbose: Whether to report progress.
        compression_level: Compression level of the NetCDF file.
        engine: The xarray engine that reads the file.
    """

    def __init__(
        self,
        name: str,
        dataset: str,
        variables: Sequence[str],
        date: Union[Datetime, list[Datetime]] = None,
        end: Union[Datetime, list[Datetime]] = None,
        min_lon: float = -180.,
        max_lon: float = 180.,
        min_lat: float = -90.,
        max_lat: float = 90.,
        time_unit: str = "s",
        verbose: bool = True,
        compression_level: int = 1,
        engine: str = "netcdf4",
    ):
        self.dataset = dataset
        self.variables = variables
        
        self.f99 = end
        
        self._compression_level = compression_level
        self.engine = engine
        
        # TODO how to handle depth properly?
        self.min_depth = 0.49402499198913574
        self.max_depth = 0.49402499198913574
        
        self.output_path = os.path.join(_HOME, "cmems")

        # Whether the data could neither be found nor downloaded
        self.empty = False
        
        super().__init__(name, date, None, min_lon, max_lon, min_lat, max_lat, time_unit, verbose)
        
    def _find_latest(self):
        self.info(f"📅 Date is not specified. Retrieving latest {self.dataset} {ANSI.orange}NetCDF4 files.{ANSI.reset}")
        return pd.Timestamp.today().normalize()
        
    def _download_data(self):
        self.empty = False
        try:
            self.path = self._subset(
                self.dataset,
                self.variables,
                self.f00,
                self.f99,
                min_depth=self.min_depth,
                max_depth=self.max_depth,
                compression_level=self._compression_level,
            )
        except MissingCredentialError:
            raise
        except Exception as error:
            status(
                f"⚠️ {self.name}: {self.dataset} is not in {self.output_path} and could not be downloaded "
                f"({type(error).__name__}: {error}). Its dataset is empty: {', '.join(self.variables)} read as zero."
            )
            self.path = None
            self.empty = True

    def _empty_data(self) -> xr.Dataset:
        """
        The requested variables without values, over the request.

        They are NaN on `EMPTY_GRID_SIZE` latitudes, longitudes and
        times of the domain and the period, `EMPTY_PERIOD` long without
        an end: a dataset that converts and interpolates as a real one,
        its interpolators reading zero.
        """
        start = request_time(self.f00)
        end = request_time(self.f99)
        if end is None or end <= start:
            end = start + EMPTY_PERIOD

        coords = {
            "time": pd.date_range(start, end, periods=EMPTY_GRID_SIZE),
            "latitude": np.linspace(self.min_lat, self.max_lat, EMPTY_GRID_SIZE),
            "longitude": np.linspace(self.min_lon, self.max_lon, EMPTY_GRID_SIZE),
        }
        values = np.full((EMPTY_GRID_SIZE,) * 3, np.nan)
        return xr.Dataset(
            {variable: (tuple(coords), values) for variable in self.variables},
            coords=coords,
        )

    def _select_request(self, data: xr.Dataset) -> xr.Dataset:
        """
        Keep the domain and the period of the request in a dataset.

        A file found without the server may hold more: the result is
        then what the server would have sent. Other files are left as
        they are.
        """
        start = request_time(self.f00)
        end = request_time(self.f99)
        bounds = {
            "latitude": (self.min_lat - ANGLE_TOLERANCE, self.max_lat + ANGLE_TOLERANCE),
            "longitude": (self.min_lon - ANGLE_TOLERANCE, self.max_lon + ANGLE_TOLERANCE),
            "time": (
                start - pd.Timedelta(TIME_TOLERANCE, unit="s"),
                None if end is None else end + pd.Timedelta(TIME_TOLERANCE, unit="s"),
            ),
        }
        for name, (low, high) in bounds.items():
            values = data[name].to_numpy()
            if name == "time":
                low = np.datetime64(low)
                high = None if high is None else np.datetime64(high)
            inside = values >= low
            if high is not None:
                inside = inside & (values <= high)
            if inside.any() and not inside.all():
                data = data.isel({name: np.flatnonzero(inside)})
        return data

    def _read_data(self):
        if self.path is None:
            self.data = self._empty_data()
        else:
            self.data = self._select_request(xr.open_dataset(self.path, engine=self.engine))
        
    def _convert_data(self):
        self.data["time"] = self.data["time"].astype(f"datetime64[{self.time_unit}]").astype(float)
        
        time = self.data["time"].to_numpy()
        expanded_time = np.append(time, [time.max()+1e6, time.max()+1e7])

        self.data = self.data.reindex(
            {"time": expanded_time},
            fill_value=0.
        )
        
        self.data = self.data.rename({"time": "valid_time"})


class CDSForecast(Forecast):
    """
    Data of the Copernicus Climate Data Store (CDS), such as ERA5.

    The key comes from `CDS_API_KEY`, read from the environment or the
    credential store when downloading (see `architeuthis.credentials`),
    else from `~/.cdsapirc`.

    Args:
        name: Name of this object, used in status messages.
        dataset: Identifier of the CDS dataset.
        products: Product or products of this dataset.
        variables: Variables to download.
        start: Start of the period to download.
        end: End of the period to download, by default one hour after
            `start`.
        freq: Pandas frequency of the times to download.
        min_lon: Western bound of the domain, in degrees.
        max_lon: Eastern bound of the domain, in degrees.
        min_lat: Southern bound of the domain, in degrees.
        max_lat: Northern bound of the domain, in degrees.
        time_unit: Resolution used to convert times to floats, "s" for
            epoch seconds.
        verbose: Whether to report progress.
        compression_level: Compression level of the download.
        file_format: Format of the download, "grib" or "netcdf".
    """

    def __init__(
        self,
        name: str,
        dataset: str,
        products: Union[str, Sequence[str]],
        variables: Sequence[str],
        start: Union[Datetime, list[Datetime]] = None,
        end: Union[Datetime, list[Datetime]] = None,
        freq: str = "h",
        min_lon: float = -180.,
        max_lon: float = 180.,
        min_lat: float = -90.,
        max_lat: float = 90.,
        time_unit: str = "s",
        verbose: bool = True,
        compression_level: int = 1,
        file_format: str = "grib",
    ):
        if file_format == "netcdf":
            self._ext = "nc"
            self.engine = "netcdf4"
        elif file_format == "grib":
            self._ext = "grib"
            self.engine = "cfgrib"
        else:
            raise(ValueError, f"{name} file_format is {file_format} but should be in ['netcdf', 'grib']")
        
        if type(products) == str:
            products = [products]
        
        self.file_format = file_format
        
        self.dataset = dataset
        self.products = products
        self.variables = variables
        
        self.freq = freq
        
        super().__init__(name, start, None, min_lon, max_lon, min_lat, max_lat, time_unit, verbose)
        
        if end == None:
            self.f99 = self.f00 + pd.Timedelta(1, unit="h")
        else:
            self.f99 = end
        
    def _find_latest(self):
        self.info(f"📅 Date is not specified. Retrieving latest {self.dataset} {ANSI.orange}NetCDF4 files{ANSI.reset}.")
        return (pd.Timestamp.today() - pd.Timedelta(5, unit="D")).floor("6h").normalize()
    
    def _generate_request(self):
        DATE_RANGE = pd.date_range(
            self.f00.floor("h"),
            self.f99.ceil("h"),
            freq=self.freq
        )
        
        self.request = {
            "product_type": self.products,
            "variable": self.variables,
            "year":  sorted(DATE_RANGE.strftime("%Y").unique().tolist()),
            "month": sorted(DATE_RANGE.strftime("%m").unique().tolist()),
            "day":   sorted(DATE_RANGE.strftime("%d").unique().tolist()),
            "time":  sorted(DATE_RANGE.strftime("%H:%M").unique().tolist()),
            "data_format": self.engine,
            "download_format": "unarchived",
            "area": [
                self.max_lat,
                self.min_lon,
                self.min_lat,
                self.max_lon
            ]
        }
    
    def _download_data(self):
        self._generate_request()
        
        local_filename = f"cds_{get_request_id(self.request)}.{self._ext}"
        directory = os.path.join(_HOME, "cds")
        path = os.path.join(directory, local_filename)

        # Check existence locally
        if os.path.exists(path):
            self.info(f"💾 {self.name} data already downloaded.")
        else:
            self.info(f"⬇️ Downloading {self.name} data ...")
            # Talk to the server
            os.makedirs(directory, exist_ok=True)
            
            (key,) = require_credentials(
                "CDS_API_KEY",
                provider="The Climate Data Store",
                fallback_files=[os.environ.get("CDSAPI_RC") or os.path.join(_USER_HOME, ".cdsapirc")],
            )
            # Without a key, cdsapi reads the ~/.cdsapirc of the user.
            client = cdsapi.Client() if key is None else cdsapi.Client(url=_CDS_URL, key=key)
            client.retrieve(self.dataset, self.request).download(target=path)
            
            self.info("✅ Download completed.")
            
        self.path = path
        
    def _read_data(self):
        self.data = xr.open_dataset(self.path, engine=self.engine)

    def _convert_data(self):
        self.data = self.data.drop_vars(["valid_time", "step"], errors="ignore")
        self.data["time"] = self.data["time"].astype(f"datetime64[{self.time_unit}]").astype(float)
        
        self.data["longitude"] = ((self.data["longitude"] + 180.) % 360.) - 180.
        self.data = self.data.sortby("time")
        self.data = self.data.sortby("latitude")
        self.data = self.data.sortby("longitude")
        
        self.data = self.data.rename({"time": "valid_time"})
        
    # def _extend_data(self):
    #     time = self.data["valid_time"].to_numpy()
    #     expanded_time = np.append(time, [time.max()+1e6, time.max()+1e7])

    #     self.data = self.data.reindex(
    #         {"valid_time": expanded_time},
    #         fill_value=0.
    #     )
        
# for images and data not reachable Herbie or another API
# TODO generalize to RasterForecast?
class ECMWFForecast(Forecast):
    """
    A forecast of ECMWF. Not functional yet.

    Args:
        name: Name of this object, used in status messages.
        date: Base time of the forecast.
        min_lon: Western bound of the domain, in degrees.
        max_lon: Eastern bound of the domain, in degrees.
        min_lat: Southern bound of the domain, in degrees.
        max_lat: Northern bound of the domain, in degrees.
    """

    def __init__(
        self,
        name: str,
        date: Union[Datetime, list[Datetime]] = None,
        min_lon: float = -180.,
        max_lon: float = 180.,
        min_lat: float = -90.,
        max_lat: float = 90.,
    ):
        
        super().__init__(name, date, min_lon, max_lon, min_lat, max_lat)


# TODO: see if it has any interest
class AtmosphericForecast(Forecast):
    """
    An atmospheric forecast. Not functional yet.
    """

    def __init__(
        self,
    ):
        super().__init__()
        
        
# TODO: see if it has any interest
class OceanographicForecast(Forecast):
    """
    An oceanographic forecast. Not functional yet.
    """

    def __init__(
        self,
    ):
        super().__init__()

#%%
if __name__ == "__main__":
    
    # IFS atmospheric data
    fh = DeterministicHerbieForecast("test_herbie", model="ifs", product="oper", regex=r":10[u|v]:", fxx=[0, 3, 6])
    fh.load_data()
    
    fh.add_interpolator("u10", "valid_time", "latitude", "longitude", fac=1.)
    fh("u10", [[fh.data.valid_time[1], 0., 0.]])
    fh.remove_interpolator("u10")
    
    # Mercator SMOC data
    fc = CopernicusForecast("test_copernicus", dataset="cmems_mod_glo_phy_anfc_0.083deg_PT1H-m", variables=["uo"], min_lon=0., max_lon=1., min_lat=0., max_lat=1.,)
    fc.load_data()
    fc.add_interpolator("uo", "valid_time", "latitude", "longitude", latitude_slice=slice(None, None, 2))
    
    # Topography
    t = Topography("topo", min_lon=-80., max_lon=0., min_lat=30., max_lat=60., depth_offset=0.)
    t.load_data()
    t.add_interpolator(
        "distance_to_iso0",
        "lat",
        "lon",
        var_key="z"
    )
    
    # ERA5 Reanalysis
    era5 = CDSForecast(
        "test_era5",
        "reanalysis-era5-single-levels",
        "reanalysis",
        variables=["10m_u_component_of_wind"],
        min_lon=-80.,
        max_lon=0.,
        min_lat=30.,
        max_lat=60.
    )
    era5.load_data()
    
    era5.add_interpolator("u10", "valid_time", "latitude", "longitude",)
    