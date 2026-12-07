# -*- coding: utf-8 -*-
"""
Access to the Copernicus Marine Service (CMEMS).

Shared by the forecasts (`forecast.CopernicusForecast`) and the
satellite observations (`satellite.CopernicusSatelliteData`): the
subsetting on the server with the `copernicusmarine` toolbox, the
credentials it needs, and the search of the files already downloaded,
which needs neither the server nor the credentials.

Created on Thu Nov 19 2026

@author: jrich
"""

import os
import glob
import logging
import calendar
import datetime

import copernicusmarine

import pandas as pd

from typing import Optional, Sequence
from architeuthis.common import _USER_HOME, status
from architeuthis.credentials import require_credentials


logging.getLogger("copernicusmarine").handlers.clear()

# Tolerances when a request is compared with the coordinates of a file, which
# are 32-bit floats: degrees, metres and seconds.
ANGLE_TOLERANCE = 1e-4
DEPTH_TOLERANCE = 1e-2
TIME_TOLERANCE = 1.

_EPOCH = pd.Timestamp("1970-01-01")


def copernicusmarine_credentials_file() -> str:
    """
    The file written by `copernicusmarine login`.

    Returns:
        Its path, which may not exist.
    """
    directory = (
        os.environ.get("COPERNICUSMARINE_CREDENTIALS_DIRECTORY")
        or os.path.join(_USER_HOME, ".copernicusmarine")
    )
    return os.path.join(directory, ".copernicusmarine-credentials")


def request_time(value) -> Optional[pd.Timestamp]:
    """
    The time that the toolbox reads in a date of a request.

    The toolbox takes a naive datetime as a local time, and a naive
    string as UTC.

    Args:
        value: A date as given to the toolbox, or None.

    Returns:
        The time as a naive UTC timestamp, None for None.
    """
    if value is None:
        return None
    time = pd.Timestamp(value)
    if time.tzinfo is None:
        if isinstance(value, (datetime.datetime, datetime.date)):
            time = pd.Timestamp(time.to_pydatetime().astimezone(datetime.timezone.utc))
        else:
            return time
    return time.tz_convert("UTC").tz_localize(None)


def subset_extent(path: str) -> Optional[dict]:
    """
    The variables and the extent of a NetCDF file of Copernicus Marine.

    Only its coordinates are read, which takes a few milliseconds.

    Args:
        path: Path of the file.

    Returns:
        `variables`, the set of the names in the file, and `longitude`,
        `latitude`, `depth` and `time`, each the `(first, last, step)`
        of that coordinate, in degrees, metres and epoch seconds, the
        step being 0 for a single value, and `depth` None in a file
        without depths. None for a file that cannot be read or that has
        no longitude, latitude and time.
    """
    import netCDF4  # the engine that reads the files: on first use

    try:
        with netCDF4.Dataset(path) as file:
            extent = {"variables": set(file.variables), "depth": None}
            for name in ("longitude", "latitude", "depth", "time"):
                if name not in file.variables:
                    continue
                coordinate = file.variables[name]
                values = [float(value) for value in coordinate[:].ravel()]
                if name == "time":
                    dates = netCDF4.num2date(
                        [values[0], values[-1]],
                        coordinate.units,
                        getattr(coordinate, "calendar", "standard"),
                        only_use_cftime_datetimes=False,
                        only_use_python_datetimes=True,
                    )
                    first, last = (float(calendar.timegm(date.timetuple())) for date in dates)
                else:
                    first, last = min(values), max(values)
                step = (last - first) / (len(values) - 1) if len(values) > 1 else 0.
                extent[name] = (first, last, step)
    except Exception:  # not a NetCDF file, or one left by a download that stopped
        return None

    if any(name not in extent for name in ("longitude", "latitude", "time")):
        return None
    return extent


def _covers(extent: tuple, low: float, high: float, tolerance: float) -> bool:
    """
    Whether a coordinate of a file spans `low` to `high`.

    It then has every value of its dataset between them: the values
    next to its first and last ones would be outside.
    """
    first, last, step = extent
    return first - step < low - tolerance and last + step > high + tolerance


def _within(extent: tuple, low: float, high: float, tolerance: float) -> bool:
    """
    Whether a coordinate of a file stays between `low` and `high`.
    """
    first, last, _ = extent
    return first >= low - tolerance and last <= high + tolerance


class CopernicusMarineData:
    """
    Mixin of the data downloaded from Copernicus Marine.

    Combined with a data class, before it in the bases, it adds
    `_subset`, which downloads a subset of a dataset over the domain of
    the object (`min_lon`, `max_lon`, `min_lat`, `max_lat`) to its
    `output_path`, and reports progress if its `verbose` is True.

    The files of `output_path` are searched first, by their own
    coordinates (`_cached_subset`): a subset already there is found
    without the server, so offline too. When the download fails, a file
    that covers the request is used instead, with a warning.

    Credentials come from `CMEMS_USER` and `CMEMS_PWD`, read from the
    environment or the credential store when downloading (see
    `architeuthis.credentials`), else from `copernicusmarine login`.
    They are never kept on the object.
    """

    def _cached_subset(
        self,
        dataset: str,
        variables: Sequence[str],
        start: pd.Timestamp,
        end: Optional[pd.Timestamp],
        min_depth: Optional[float] = None,
        max_depth: Optional[float] = None,
        exact: bool = True,
    ) -> Optional[str]:
        """
        Find a subset among the files already downloaded.

        The files of `output_path` named after the dataset, as the
        toolbox names them, are compared with the request by their
        coordinates. Nothing is asked to the server.

        Args:
            dataset: Identifier of the CMEMS dataset.
            variables: Variables of the request.
            start: Start of the period, as `request_time` gives it.
            end: End of the period, None up to the end of the dataset.
            min_depth: Shallowest depth, in m, None without depth.
            max_depth: Deepest depth, in m.
            exact: If True, the file that the server would send: every
                point of the dataset inside the domain and the period,
                and no other. None without `end`, since only the server
                knows where the dataset ends. If False, a file that
                covers the domain and the start of the period, the one
                that goes the furthest in the period, then the last
                written.

        Returns:
            Path of the file, None without one.
        """
        if exact and end is None:
            return None

        start = (start - _EPOCH).total_seconds()
        end = float("inf") if end is None else (end - _EPOCH).total_seconds()
        domain = (
            ("longitude", self.min_lon, self.max_lon),
            ("latitude", self.min_lat, self.max_lat),
        )

        found = []
        pattern = os.path.join(glob.escape(self.output_path), glob.escape(dataset) + "_*.nc")
        for path in glob.glob(pattern):
            extent = subset_extent(path)
            if extent is None or not set(variables) <= extent["variables"]:
                continue
            if min_depth is not None and (
                extent["depth"] is None
                or not _within(extent["depth"], min_depth, max_depth, DEPTH_TOLERANCE)
            ):
                continue
            if not all(_covers(extent[name], low, high, ANGLE_TOLERANCE) for name, low, high in domain):
                continue

            first, last, step = extent["time"]
            if first - step >= start - TIME_TOLERANCE or last < start - TIME_TOLERANCE:
                continue
            if exact and not (
                all(_within(extent[name], low, high, ANGLE_TOLERANCE) for name, low, high in domain)
                and _within(extent["time"], start, end, TIME_TOLERANCE)
                and last + step > end + TIME_TOLERANCE
            ):
                continue
            found.append((min(last, end), os.path.getmtime(path), path))

        return max(found)[2] if found else None

    def _subset(
        self,
        dataset: str,
        variables: Sequence[str],
        start,
        end,
        min_depth: Optional[float] = None,
        max_depth: Optional[float] = None,
        compression_level: int = 1,
        selection: str = "strict-inside",
    ) -> str:
        """
        Give a subset of a dataset, downloaded unless already there.

        A "strict-inside" subset with an end is first searched among
        the files of `output_path`, without the server or the
        credentials. If the download fails, whatever the reason, a file
        that covers the domain and the start of the period is used
        instead, after a ⚠️ status; without one, the error is raised.

        Args:
            dataset: Identifier of the CMEMS dataset.
            variables: Variables to download.
            start: Start of the period; the toolbox takes a naive
                date as local time.
            end: End of the period.
            min_depth: Shallowest depth, in m, None for a dataset
                without depth.
            max_depth: Deepest depth, in m.
            compression_level: Compression level of the NetCDF file.
            selection: `coordinates_selection_method` of the toolbox:
                "strict-inside" refuses a request beyond the dataset,
                "inside" clips it to the dataset.

        Returns:
            Path of the NetCDF file.

        Raises:
            MissingCredentialError: If the credentials are missing and
                no file covers the request.
        """
        cached = (dataset, variables, request_time(start), request_time(end), min_depth, max_depth)

        # "inside" clips a request to the dataset: only the server knows whether
        # a file still holds all of it.
        if selection == "strict-inside":
            path = self._cached_subset(*cached)
            if path is not None:
                self.info(f"💾 {self.name} data already downloaded.")
                return path

        try:
            # Read here and not kept on the object, so that it can be copied,
            # pickled or inspected without exposing the credentials.
            username, password = require_credentials(
                "CMEMS_USER",
                "CMEMS_PWD",
                provider="Copernicus Marine",
                fallback_files=[copernicusmarine_credentials_file()],
            )
            depth = {}
            if min_depth is not None:
                depth = {"minimum_depth": min_depth, "maximum_depth": max_depth}

            request = copernicusmarine.subset(
                username=username,
                password=password,
                dataset_id=dataset,
                variables=variables,
                minimum_longitude=self.min_lon,
                maximum_longitude=self.max_lon,
                minimum_latitude=self.min_lat,
                maximum_latitude=self.max_lat,
                start_datetime=start,
                end_datetime=end,
                coordinates_selection_method=selection,
                netcdf_compression_level=compression_level,
                disable_progress_bar=not self.verbose,
                output_directory=self.output_path,
                skip_existing=True,  # do not download a file again
                **depth,
            )
            return request.file_path
        except Exception as error:
            path = self._cached_subset(*cached, exact=False)
            if path is None:
                raise
            status(
                f"⚠️ {self.name}: no download from Copernicus Marine ({type(error).__name__}), "
                f"using {os.path.basename(path)}, downloaded before."
            )
            return path
