# -*- coding: utf-8 -*-
"""
Base classes of the domain and data objects, and shared helpers.

It defines `ArchiteuthisObject`, `ArchiteuthisData` with its `load_data`
pipeline and its models (lookup tables or functions), `FunctionModel`
and `ArchiteuthisSpatialData`.
It holds the paths of the package and the `status` output. The
credentials are in `credentials`.

Created on Thu Jan 15 12:44:25 2026

@author: jrich
"""

import os
import re
import logging
from abc import ABC, abstractmethod

import casadi as ca
import numpy as onp

import architeuthis.numpy as np
from architeuthis.modeling import HybridInterpolatedModel

from casadi import DM

from typing import Any, Callable, Literal, Optional, Sequence, Union
from pandas import Timestamp
from datetime import datetime

log = logging.getLogger(__name__)

Datetime = Union[datetime, Timestamp, str]

_USER_HOME = os.path.expanduser("~")

# Where downloads, libraries and reports are kept. ARCHITEUTHIS_HOME moves it,
# read once at import like the other constants.
_HOME = os.path.expanduser(os.environ.get("ARCHITEUTHIS_HOME") or os.path.join(_USER_HOME, "data"))

_CDS_URL = "https://cds.climate.copernicus.eu/api"


# ------------------------------------------------------------------------------
# Status messages
# ------------------------------------------------------------------------------

_status_sink = None


def status(message: str = "") -> None:
    """
    Report progress to the user.

    It is printed by default, or sent to the function given to
    `set_status_sink`, for example to display it in a GUI.
    """
    if _status_sink is None:
        print(message)
    else:
        _status_sink(message)


def set_status_sink(sink: Optional[Callable[[str], Any]]) -> None:
    """
    Send `status` messages to `sink(message)`. `None` restores printing.
    """
    global _status_sink
    _status_sink = sink


# ------------------------------------------------------------------------------
# Setup done on first use, not at import: a GUI or a library importing Architeuthis
# keeps its own logging and files.
# ------------------------------------------------------------------------------

def setup_logging(level: int = logging.INFO, force: bool = False) -> None:
    """
    Log to the console.

    `load_data` calls this. It leaves logging alone if the application
    has already configured it, unless `force` is True.
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=force,
    )


_TOPOGRAPHY_URL = "https://www.ngdc.noaa.gov/thredds/fileServer/global/ETOPO2022/60s/60s_surface_elev_netcdf/ETOPO_2022_v1_60s_N90W180_surface.nc"

_banner = """
===================================================================
                  ▄▄                               ▄▄              
                  ██    ▀▀  ██                ██   ██    ▀▀        
 ▀▀█▄ ████▄ ▄████ ████▄ ██ ▀██▀▀ ▄█▀█▄ ██ ██ ▀██▀▀ ████▄ ██  ▄█▀▀▀ 
▄█▀██ ██ ▀▀ ██    ██ ██ ██  ██   ██▄█▀ ██ ██  ██   ██ ██ ██  ▀███▄ 
▀█▄██ ██    ▀████ ██ ██ ██▄ ██   ▀█▄▄▄ ▀██▀█  ██   ██ ██ ██▄ ▄▄▄█▀

                      I  S    A  L  I  V  E                        
===================================================================
"""

# North-going offset added to the wave components before arctan2, in m²
# (swh**2): it biases the direction by less than 0.6 deg from swh = 1 m.
WAVE_COMPONENTS_OFFSET = 1e-2

GUST_DEFAULT_RATIO = 1.23 # (https://cimmse.wordpress.com/2013/09/20/a-wind-gust-factor-database-of-marine-observations-from-10-tropical-cyclones-2/)

# Input names of the lookup tables, the keys of the queries
TOPOGRAPHY_KEYS = ("latitude", "longitude")
FORECAST_KEYS = ("valid_time", "latitude", "longitude")
ENSEMBLE_KEYS = ("valid_time", "member", "latitude", "longitude")
VESSEL_KEYS = ("stw", "tws", "twa", "hs", "wa")


def tall(array):
    """
    Reshape an array to a column vector.
    """
    return np.reshape(array, (-1, 1))

def wide(array):
    """
    Reshape an array to a row vector.
    """
    return np.reshape(array, (1, -1))


def to_timestamp(value: Union[Datetime, float, int]) -> float:
    """
    Convert a date to float epoch seconds.

    This is the time unit used throughout Architeuthis.

    Numbers are returned unchanged (as float). Datetimes, pandas
    Timestamps, numpy datetime64 values and ISO strings are converted;
    naive values are UTC.
    """
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        return float(value)

    timestamp = Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    return float(timestamp.timestamp())


def _constant(x: dict, value: float) -> float:
    """
    The function of a constant model: `value`, whatever `x`.
    """
    return value


# Relative step of the finite differences of numeric functions: an input x is
# moved by NUMERIC_STEP * (1 + |x|) on each side.
NUMERIC_STEP = 1e-4

# The latest calls of numeric functions: (function, args, names, X, result).
# Several models of one function, as the consumption and the brake power of a
# polar, are then computed in one call when queried at the same points.
_NUMERIC_CALLS = []
_NUMERIC_CALLS_KEPT = 4


def _call_numeric(function: Callable, args: dict, names: tuple, X):
    """
    A numeric function on the rows of `X`, one column per input.

    The result of the latest calls is kept, and given back for the same
    function, arguments and points.
    """
    for known_function, known_args, known_names, known_X, result in _NUMERIC_CALLS:
        if (
            known_function is function
            and known_names == names
            and known_args.keys() == args.keys()
            and all(known_args[key] is args[key] for key in args)
            and known_X.shape == X.shape
            and onp.array_equal(known_X, X)
        ):
            return result

    result = function({name: X[:, column] for column, name in enumerate(names)}, **args)
    _NUMERIC_CALLS.insert(0, (function, dict(args), names, X.copy(), result))
    del _NUMERIC_CALLS[_NUMERIC_CALLS_KEPT:]
    return result


def _casadi_name(text: str) -> str:
    """
    A valid name of CasADi function from any text.

    CasADi takes a letter, then letters, digits and single underscores:
    the name of a lambda, "<lambda>", is not one.
    """
    name = re.sub(r"[^0-9a-zA-Z]+", "_", text).strip("_")
    return name if name[:1].isalpha() else "f_" + name


class _NumericCallback(ca.Callback):
    """
    A numeric function of the rows of a matrix, as a CasADi function.

    Row i of the result only depends on row i of the inputs, one column
    per input. Its Jacobian then has one entry per row and input, and
    central differences on all the rows at once give it in one call of
    the function, whatever the number of rows.

    Args:
        name: Name of the CasADi function.
        values: Function of an array of shape (rows, n_inputs), giving
            an array of that many rows.
        n_rows: Number of rows of the inputs.
        n_inputs: Number of inputs.
        step: Relative step of the finite differences.
    """

    def __init__(
        self,
        name: str,
        values: Callable,
        n_rows: int,
        n_inputs: int,
        step: float,
    ):
        ca.Callback.__init__(self)
        self.values = values
        self.n_rows = n_rows
        self.n_inputs = n_inputs
        self.step = step
        self.jacobian_callback = None
        self.construct(name, {})

    def get_n_in(self):
        """
        One input: the matrix of the inputs.
        """
        return 1

    def get_n_out(self):
        """
        One output: the column of the values.
        """
        return 1

    def get_sparsity_in(self, i):
        """
        Dense matrix, a row per point and a column per input.
        """
        return ca.Sparsity.dense(self.n_rows, self.n_inputs)

    def get_sparsity_out(self, i):
        """
        Dense column, a row per point.
        """
        return ca.Sparsity.dense(self.n_rows, 1)

    def jacobian_sparsity(self):
        """
        One entry per row and input: row i, column i of each input.
        """
        rows = onp.tile(onp.arange(self.n_rows), self.n_inputs)
        columns = onp.arange(self.n_rows * self.n_inputs)
        return ca.Sparsity.triplet(
            self.n_rows,
            self.n_rows * self.n_inputs,
            rows.tolist(),
            columns.tolist(),
        )

    def has_jac_sparsity(self, oind, iind):
        """
        The sparsity of the Jacobian is known.
        """
        return True

    def get_jac_sparsity(self, oind, iind, symmetric):
        """
        The sparsity of the Jacobian, see `jacobian_sparsity`.
        """
        return self.jacobian_sparsity()

    def eval(self, arg):
        """
        The values on the rows of the inputs.
        """
        return [ca.DM(self.values(arg[0].full()))]

    def has_jacobian(self):
        """
        The Jacobian is computed here, by finite differences.
        """
        return True

    def get_jacobian(self, name, inames, onames, opts):
        """
        The CasADi function of the Jacobian.
        """
        function = self

        class Jacobian(ca.Callback):
            """
            Central differences of the function on all rows at once.
            """

            def __init__(self):
                ca.Callback.__init__(self)
                self.construct(name, opts)

            def get_n_in(self):
                """
                The inputs, and the values, which are not used.
                """
                return 2

            def get_n_out(self):
                """
                One output: the Jacobian.
                """
                return 1

            def get_sparsity_in(self, i):
                """
                The inputs as the function takes them, no values.
                """
                if i == 0:
                    return ca.Sparsity.dense(function.n_rows, function.n_inputs)
                return ca.Sparsity(function.n_rows, 1)

            def get_sparsity_out(self, i):
                """
                The sparsity of the Jacobian.
                """
                return function.jacobian_sparsity()

            def eval(self, arg):
                """
                The Jacobian, from two points per input and row.
                """
                X = arg[0].full()
                rows, n_inputs = X.shape
                steps = function.step * (1. + onp.abs(X))

                # All the moved points in one call: above then below, input by input
                points = onp.tile(X, (2 * n_inputs, 1))
                for column in range(n_inputs):
                    above = slice(2 * column * rows, (2 * column + 1) * rows)
                    below = slice((2 * column + 1) * rows, (2 * column + 2) * rows)
                    points[above, column] += steps[:, column]
                    points[below, column] -= steps[:, column]

                values = function.values(points).reshape(2 * n_inputs, rows)
                above, below = values[0::2], values[1::2]
                slopes = (above - below) / (2. * steps.T)
                if not onp.all(onp.isfinite(slopes)):
                    # At an edge of its domain, the function has values on one side only
                    here = function.values(X).reshape(1, rows)
                    forward = (above - here) / steps.T
                    backward = (here - below) / steps.T
                    one_sided = onp.where(onp.isfinite(forward), forward, backward)
                    slopes = onp.where(onp.isfinite(slopes), slopes, one_sided)
                # Its entries are stored input by input, as the columns of the sparsity
                return [ca.DM(function.jacobian_sparsity(), slopes.reshape(-1))]

        # CasADi does not keep the Python object alive
        self.jacobian_callback = Jacobian()
        return self.jacobian_callback


def _numeric_value(value):
    """
    A query value as a numeric function takes it: no CasADi DM.
    """
    if isinstance(value, ca.DM):
        value = value.full().reshape(-1)
    return value


class FunctionModel:
    """
    A model computed by a function, R^N -> R^1.

    It is called like a HybridInterpolatedModel, with a dict of inputs,
    and calls `function(x, **args)`, where `x` holds the inputs named
    in `inputs`, or the whole query without `inputs`. `args` are fixed
    arguments, such as fitted parameters. Written with
    `architeuthis.numpy`, the function takes CasADi inputs and the
    routing differentiates through it.

    A `numeric` function is plain Python or NumPy instead, a model of
    another library for example. It only sees numbers: asked with
    CasADi inputs, it becomes a CasADi function whose derivatives are
    central differences, at `step * (1 + |x|)` on each side of each
    input, or on one side where the other has no value. Row i of its
    result may only depend on row i of its inputs,
    which are arrays of the same length, so that one call gives all
    the derivatives. These have no second derivatives: IPOPT needs
    `hessian_approximation: limited-memory`, its default here.

    Args:
        function: Function of a dict of inputs, and of `args`.
        inputs: Names of the inputs, the keys of the queries. None for
            every key of the query: in a routing, every quantity that
            it has, see `RoutingAnalysis`.
        args: Fixed keyword arguments of `function`.
        output: Which part of the result is the value: None for the
            result itself, or the first item of a tuple result; a key,
            looked up in a dict result, else in the dicts of a tuple
            result such as `(value, components)`; an index of a tuple
            result; or a function of the result.
        name: Name of this model.
        numeric: Whether the function only takes numbers.
        step: Relative step of the finite differences of a `numeric`
            function.

    Example:
        >>> def power(x, p):
        ...     return p["k"] * x["stw"]**3
        >>> model = FunctionModel(power, ["stw"], {"p": {"k": 1.2}})
        >>> model({"stw": 10.})
    """

    def __init__(
        self,
        function: Callable,
        inputs: Optional[Sequence[str]] = None,
        args: Optional[dict] = None,
        output: Union[None, str, int, Callable] = None,
        name: Optional[str] = None,
        numeric: bool = False,
        step: float = NUMERIC_STEP,
    ):
        self.function = function
        self.inputs = list(inputs) if inputs is not None else None
        self.args = dict(args) if args is not None else {}
        self.output = output
        self.name = name if name is not None else getattr(function, "__name__", "function")
        self.numeric = bool(numeric)
        self.step = float(step)
        # CasADi functions of a numeric function, by inputs and number of rows
        self._callbacks = {}

    def __getstate__(self):
        """
        The state to copy or pickle: the CasADi functions are rebuilt.
        """
        return self.__dict__ | {"_callbacks": {}}

    def input_names(self) -> Optional[list[str]]:
        """
        Names of the inputs of this model.

        Returns:
            The keys that a query of this model takes, or None when it
            takes every key of the query.
        """
        return list(self.inputs) if self.inputs is not None else None

    def __call__(self, x: dict):
        """
        Evaluate the function and select its output.

        Args:
            x: Inputs keyed by name. Keys that are not inputs of this
                model are not passed to the function, unless it takes
                them all.

        Returns:
            The selected output of the function.
        """
        if self.inputs is None:
            x = dict(x)
        else:
            missing = [key for key in self.inputs if key not in x]
            if missing:
                raise KeyError(f"{self.name} needs the inputs {missing}.")
            x = {key: x[key] for key in self.inputs}

        if not self.numeric:
            return self._select(self.function(x, **self.args))
        if any(isinstance(value, ca.SX) for value in x.values()):
            raise TypeError(f"{self.name} is a numeric function: it takes numbers or CasADi MX, not SX.")
        if any(isinstance(value, ca.MX) for value in x.values()):
            return self._symbolic(x)
        x = {key: _numeric_value(value) for key, value in x.items()}
        return self._select(self.function(x, **self.args))

    def _values(self, names: tuple, X):
        """
        The output on the rows of `X`, one column per input.
        """
        result = self._select(_call_numeric(self.function, self.args, names, X))
        return onp.broadcast_to(onp.asarray(result, dtype=float).reshape(-1), (len(X),))

    def _symbolic(self, x: dict):
        """
        The output of a numeric function for CasADi inputs.
        """
        names = tuple(x)
        values = [value if isinstance(value, ca.MX) else _numeric_value(value) for value in x.values()]
        rows = max(value.numel() if isinstance(value, ca.MX) else onp.size(value) for value in values)

        columns = []
        for value in values:
            if isinstance(value, ca.MX):
                column = ca.reshape(value, -1, 1)
                if column.shape[0] == 1 and rows != 1:
                    column = ca.repmat(column, rows, 1)
            else:
                column = ca.DM(onp.broadcast_to(onp.asarray(value, dtype=float).reshape(-1), (rows,)))
            columns.append(column)

        key = (names, rows)
        if key not in self._callbacks:
            self._callbacks[key] = _NumericCallback(
                name=_casadi_name(f"{self.name}_{rows}x{len(names)}"),
                values=lambda X: self._values(names, X),
                n_rows=rows,
                n_inputs=len(names),
                step=self.step,
            )
        return self._callbacks[key](ca.horzcat(*columns))

    def _select(self, result):
        output = self.output
        if output is None:
            return result[0] if isinstance(result, tuple) else result
        if callable(output):
            return output(result)
        if isinstance(output, int):
            return result[output]
        if isinstance(result, dict):
            return result[output]
        if isinstance(result, tuple):
            for item in result:
                if isinstance(item, dict) and output in item:
                    return item[output]
        raise KeyError(f"{self.name} has no output {output!r}.")


class ArchiteuthisObject(ABC):
    """
    Base class of the domain objects.

    Args:
        name: Name of this object, used in status messages.
        verbose: Whether to report progress.
    """
    
    @abstractmethod
    def __init__(
        self,
        name: str,
        verbose: bool,
    ):
        self.name = name
        self.verbose = verbose

    def info(self, message: str) -> None:
        """
        Report an information `status`, only if `verbose`.

        Warnings and errors go to `status` whatever `verbose`.

        Args:
            message: The message, starting with its emoji.
        """
        if self.verbose:
            status(message)


class ArchiteuthisData(ArchiteuthisObject):
    """
    Base class of the objects backed by data or by models.

    Calling this object queries one of its `models`, by key. A model is
    any callable taking a dict of inputs, with an `input_names()`
    method: `add_interpolator` builds a lookup table from `data`, which
    `load_data` fills, `add_function` wraps a function and its fixed
    arguments, and `add_model` registers any other.

    Args:
        name: Name of this object, used in status messages.
        verbose: Whether to report progress.
    """
    
    @abstractmethod
    def __init__(
        self,
        name: str,
        verbose: bool,
    ):
        super().__init__(name, verbose)
        
        self.path = None
        self.data = None
        self.var_keys = set()
        self.models = {}

    @property
    def interpolators(self) -> dict:
        """
        The models of this object, interpolated or not.

        This is the former name of `models`, kept for compatibility.
        """
        return self.models

    def load_data(self):
        """
        Locate, download, read, convert and extend the data.

        This template method calls `_locate_data`, `_download_data`,
        `_read_data`, `_convert_data` and `_extend_data`, the hooks that
        a data source overrides.
        """
        setup_logging()

        self._locate_data()
        self._download_data()
        
        self.info(f"📦 Reading {self.name} data ...")
        self._read_data()
        self.info("✅ Reading completed.")
        
        self._convert_data()
        self._extend_data()

    def _locate_data(self):
        pass
    
    def _download_data(self):
        pass
    
    def _read_data(self):
        pass
    
    def _convert_data(self):
        pass
    
    def _extend_data(self):
        pass
        
    def add_interpolator(
        self,
        var_dim: str,
        coord_dims: Sequence[str],
        coord_slices: Sequence[slice],
        var_key: str,
        method: Literal["bspline", "linear", "nearest"] = "bspline",
        fac: float = 1.0,
        coord_keys: Optional[Sequence[str]] = None,
    ):
        """
        Build the lookup table of a variable of `data`.

        The table is a HybridInterpolatedModel, which takes NumPy and
        CasADi queries alike. Dimensions are positional: the array is
        squeezed and sliced, so its dimension order must be the one of
        `coord_dims`. NaN values become 0. Outside the grid, "linear"
        extrapolates and "bspline" keeps the value at the boundary. A
        `var_key` that already exists is left as it is.

        Args:
            var_dim: Name of the variable in `data`.
            coord_dims: Names of the coordinates, in the order of the
                array.
            coord_slices: One slice per coordinate, applied to the
                coordinates and the data.
            var_key: Key of the lookup table when calling this object.
            method: Interpolation method, "linear", "bspline" or
                "nearest" ("nearest" takes numeric queries only).
            fac: Factor applied to the values, to correct or convert
                them.
            coord_keys: Names of the inputs of the lookup table, one per
                coordinate, by default `coord_dims`. Queries are dicts
                with these keys.
        """
        if var_key in self.var_keys:
            self.info(f"🟦 {var_key} already in {self.name} models.")
            return

        if coord_keys is None:
            coord_keys = coord_dims
        if len(coord_keys) != len(coord_dims):
            raise ValueError(
                f"{self.name}: {len(coord_keys)} coord_keys "
                f"for {len(coord_dims)} coord_dims."
            )

        x = {
            key: np.asarray(self.data.coords[dim].values[sel], dtype=float)
            for key, dim, sel in zip(coord_keys, coord_dims, coord_slices)
        }

        f = np.nan_to_num(
            self.data[var_dim].to_numpy().squeeze()[*coord_slices],
            nan=0.,
        ) * fac  # apply correction factor if specified

        model = HybridInterpolatedModel(
            x_data_coordinates=x,
            y_data_structured=f,
            method=method,
            fill_value=None,  # extrapolate, as the former CasADi interpolant
            name=f"LUT_{var_dim}",
        )
        self.add_model(var_key, model, description=var_dim)

    def add_function(
        self,
        var_key: str,
        function: Callable,
        inputs: Optional[Sequence[str]] = None,
        args: Optional[dict] = None,
        output: Union[None, str, int, Callable] = None,
        numeric: bool = False,
    ):
        """
        Register a function as the model of a variable.

        It is called as `function(x, **args)`, where `x` is a dict of
        the `inputs` of the query, or of the whole query without
        `inputs`. Written with `architeuthis.numpy`, it takes CasADi
        inputs and the routing differentiates through it. A `numeric`
        function, plain Python or NumPy, is differentiated by finite
        differences instead, see `FunctionModel`. A `var_key` that
        already exists is left as it is.

        Args:
            var_key: Key of the model when calling this object.
            function: Function of a dict of inputs, and of `args`.
            inputs: Names of the inputs, the keys of the queries. None
                for every key of the query: for a vessel in a routing,
                every quantity that the routing has.
            args: Fixed keyword arguments, such as fitted parameters.
            output: Which part of the result is the value, see
                `FunctionModel`: for example a key of the components
                of a `(value, components)` result.
            numeric: Whether the function only takes numbers, as a
                model of another library: it is then differentiated by
                finite differences.

        Example:
            >>> vessel.add_function(
            ...     "bhp",
            ...     propulsion_power,
            ...     inputs=["stw", "tws", "twa", "swh", "mwa"],
            ...     args={"p": parameters},
            ... )
        """
        model = FunctionModel(
            function=function,
            inputs=inputs,
            args=args,
            output=output,
            name=f"{self.name}_{var_key}",
            numeric=numeric,
        )
        self.add_model(var_key, model, description=getattr(function, "__name__", None))

    def add_constant(
        self,
        var_key: str,
        value: float,
    ):
        """
        Register a constant as the model of a variable.

        The model takes no input and returns `value` for any query, a
        brake power or a hotel load for example. A `var_key` that
        already exists is left as it is.

        Args:
            var_key: Key of the model when calling this object.
            value: The value of the variable.

        Example:
            >>> vessel.add_constant("hotel_load", 180.)
        """
        model = FunctionModel(
            function=_constant,
            inputs=(),
            args={"value": float(value)},
            name=f"{self.name}_{var_key}",
        )
        self.add_model(var_key, model, description=f"constant {float(value):g}")

    def add_model(
        self,
        var_key: str,
        model: Callable,
        description: Optional[str] = None,
    ):
        """
        Register a model, queried by calling this object.

        A model is called with a dict of inputs, NumPy or CasADi, and
        its `input_names()` method gives their keys. A `var_key` that
        already exists is left as it is.

        Args:
            var_key: Key of the model when calling this object.
            model: A HybridInterpolatedModel, a FunctionModel or any
                object with the same interface.
            description: What the model is, for the status message.
        """
        if var_key in self.var_keys:
            self.info(f"🟦 {var_key} already in {self.name} models.")
            return

        self.models[var_key] = model
        self.var_keys.add(var_key)

        what = f": {description}" if description else ""
        self.info(f"➕ Added {var_key}{what} to {self.name} models.")

    def remove_model(
        self,
        var_key: str,
    ):
        """
        Remove a model, if it exists.

        Args:
            var_key: Key of the model.
        """
        if var_key in self.var_keys:
            del self.models[var_key]
            self.var_keys.remove(var_key)
            self.info(f"➖ Removed {var_key} from {self.name} models.")
        else:
            status(f"💔 {var_key} not found in {self.name} models.")

    def remove_interpolator(
        self,
        var_key: str,
    ):
        """
        Remove a model, if it exists, as `remove_model` does.

        Args:
            var_key: Key given to `add_interpolator`.
        """
        self.remove_model(var_key)

    def __call__(
        self,
        var_key,
        X,
    ):
        """
        Query a model: a lookup table, a function or another.

        Args:
            var_key: Key given to `add_interpolator`, `add_function`
                or `add_model`.
            X: Query points, as a dict of floats or arrays keyed by the
                input names of the model (see `input_names`), broadcast
                against each other. NumPy or CasADi. Other keys are
                ignored, so one query can serve several models. An
                array of shape (n_queries, n_dims), with columns in the
                order of the inputs, is also accepted.

        Returns:
            A CasADi column vector, DM for numeric queries, or None if
            this object has no model.

        Example:
            >>> forecast("u10", {
            ...     "valid_time": t,
            ...     "latitude": lat,
            ...     "longitude": lon,
            ... })
        """
        if not self.models:
            status(f"💔 {self.name} has no models and thus cannot be called.")
            return None

        model = self.models[var_key]
        names = model.input_names()

        if names is None:
            # The model takes the whole query
            if not isinstance(X, dict):
                raise TypeError(
                    f"{self.name}: {var_key} takes every key of a query, "
                    "which is then a dict."
                )
        elif not isinstance(X, dict):
            if np.is_casadi_type(X, recursive=False):
                if X.shape[1] != len(names):
                    raise ValueError(
                        f"{self.name}: queries of {var_key} have "
                        f"{len(names)} columns {names}, not {X.shape[1]}."
                    )
            else:
                X = np.reshape(np.asarray(X, dtype=float), (-1, len(names)))
            X = {name: X[:, i] for i, name in enumerate(names)}
        else:
            missing = [name for name in names if name not in X]
            if missing:
                raise KeyError(f"{self.name}: queries of {var_key} need {missing}.")
            X = {name: X[name] for name in names}

        result = tall(model(X))
        # Numeric queries are evaluated with NumPy, but return a DM column
        # as the former CasADi interpolant did, so float() and casadi
        # operations keep working on them.
        if not np.is_casadi_type(result, recursive=False):
            result = DM(result)
        return result

    def input_names(
        self,
        var_key: str,
    ) -> Optional[list[str]]:
        """
        Names of the inputs of a model.

        Args:
            var_key: Key of the model.

        Returns:
            The keys that a query of this model takes, or None when it
            takes every key of the query.
        """
        return self.models[var_key].input_names()

    
class ArchiteuthisSpatialData(ArchiteuthisData):
    """
    Base class of the datasets limited to a domain.

    Args:
        name: Name of this object, used in status messages.
        min_lon: Western bound of the domain, in degrees.
        max_lon: Eastern bound of the domain, in degrees.
        min_lat: Southern bound of the domain, in degrees.
        max_lat: Northern bound of the domain, in degrees.
        verbose: Whether to report progress.
    """
    
    @abstractmethod
    def __init__(
        self,
        name: str,
        min_lon: float,
        max_lon: float,
        min_lat: float,
        max_lat: float,
        verbose: bool,
    ):
        super().__init__(name, verbose)
        
        self.min_lon = min_lon
        self.max_lon = max_lon
        self.min_lat = min_lat
        self.max_lat = max_lat
