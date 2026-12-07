import logging

import casadi as ca
import numpy as np
import pytest
import xarray as xr

from architeuthis import common
from architeuthis.common import (
    ArchiteuthisData,
    ArchiteuthisObject,
    set_status_sink,
    setup_logging,
    status,
)
from architeuthis.modeling import HybridInterpolatedModel


class Table(ArchiteuthisData):
    """Minimal concrete data object holding `value = x + 10 * y`."""

    def __init__(self, values=None):
        super().__init__("table", verbose=False)
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0])
        if values is None:
            values = x[:, None] + 10.0 * y[None, :]
        self.data = xr.Dataset(
            {"value": (("x", "y"), values)},
            coords={"x": x, "y": y},
        )

    def add(self, var_key="value", x_slice=slice(None), y_slice=slice(None), **kwargs):
        self.add_interpolator("value", ["x", "y"], [x_slice, y_slice], var_key, **kwargs)


def evaluate(table, *queries, var_key="value"):
    return np.asarray(table(var_key, np.array(queries))).ravel()


def test_abstract_classes_cannot_be_instantiated():
    with pytest.raises(TypeError):
        ArchiteuthisObject("object", verbose=False)
    with pytest.raises(TypeError):
        ArchiteuthisData("data", verbose=False)


def test_load_data_runs_the_pipeline_in_order():
    calls = []

    class Recorder(ArchiteuthisData):
        def __init__(self):
            super().__init__("recorder", verbose=False)

        def _locate_data(self):
            calls.append("locate")

        def _download_data(self):
            calls.append("download")

        def _read_data(self):
            calls.append("read")

        def _convert_data(self):
            calls.append("convert")

        def _extend_data(self):
            calls.append("extend")

    Recorder().load_data()

    assert calls == ["locate", "download", "read", "convert", "extend"]


def test_interpolator_respects_dimension_order_on_non_square_data():
    table = Table()
    table.add()

    # Values differ for every (x, y), so a wrong raveling order cannot pass.
    assert evaluate(table, [2.0, 1.0], [1.0, 0.0]) == pytest.approx([12.0, 1.0])


def test_interpolator_is_linear_between_grid_points():
    table = Table()
    table.add()

    assert evaluate(table, [0.5, 0.5]) == pytest.approx([5.5])


def test_call_returns_one_row_per_query():
    table = Table()
    table.add()

    result = table("value", np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]]))

    assert result.shape == (3, 1)


def test_nan_is_replaced_by_zero():
    values = np.full((3, 2), np.nan)
    values[0, 0] = 1.0
    table = Table(values)
    table.add()

    assert evaluate(table, [0.0, 0.0], [2.0, 1.0]) == pytest.approx([1.0, 0.0])


def test_correction_factor_scales_the_values():
    table = Table()
    table.add(fac=2.0)

    assert evaluate(table, [2.0, 1.0]) == pytest.approx([24.0])


def test_coordinate_slices_subsample_the_grid():
    table = Table()
    table.add(x_slice=slice(None, None, 2))

    # Only x = 0 and x = 2 remain, and the field is linear in x.
    assert evaluate(table, [1.0, 1.0]) == pytest.approx([11.0])


def test_adding_an_existing_key_keeps_the_first_interpolator():
    table = Table()
    table.add(fac=1.0)
    table.add(fac=100.0)

    assert evaluate(table, [1.0, 0.0]) == pytest.approx([1.0])


def test_remove_interpolator():
    table = Table()
    table.add()

    table.remove_interpolator("value")

    assert table.interpolators == {}
    assert table.var_keys == set()


def test_call_without_interpolators_returns_none():
    assert Table()("value", np.array([[0.0, 0.0]])) is None


def test_interpolator_is_differentiable():
    table = Table()
    table.add()
    query = ca.MX.sym("query", 1, 2)

    gradient = ca.Function("gradient", [query], [ca.jacobian(table("value", query), query)])

    assert np.asarray(gradient([0.5, 0.5])).ravel() == pytest.approx([1.0, 10.0])


def test_interpolator_is_a_hybrid_interpolated_model():
    table = Table()
    table.add()

    assert isinstance(table.interpolators["value"], HybridInterpolatedModel)
    assert table.input_names("value") == ["x", "y"]


def test_call_takes_a_dict_of_broadcast_values():
    table = Table()
    table.add()

    result = table("value", {"x": np.array([0.0, 1.0, 2.0]), "y": 1.0})

    assert isinstance(result, ca.DM)
    assert result.shape == (3, 1)
    assert np.asarray(result).ravel() == pytest.approx([10.0, 11.0, 12.0])


def test_dict_and_array_queries_agree():
    table = Table()
    table.add()
    rng = np.random.default_rng(0)
    queries = rng.uniform(-0.5, 2.5, (20, 2))  # Inside and outside the grid

    from_array = table("value", queries)
    from_dict = table("value", {"x": queries[:, 0], "y": queries[:, 1]})

    assert np.asarray(from_dict) == pytest.approx(np.asarray(from_array))


def test_coord_keys_rename_the_inputs():
    table = Table()
    table.add_interpolator("value", ["x", "y"], [slice(None)] * 2, "value", coord_keys=["a", "b"])

    assert table.input_names("value") == ["a", "b"]
    assert float(table("value", {"a": 2.0, "b": 1.0})) == pytest.approx(12.0)
    with pytest.raises(ValueError):
        table.add_interpolator("value", ["x", "y"], [slice(None)] * 2, "other", coord_keys=["a"])


@pytest.mark.parametrize("method", ["linear", "bspline"])
def test_numeric_and_symbolic_queries_agree(method):
    table = Table()
    table.add(method=method)
    x, y = ca.MX.sym("x", 4), ca.MX.sym("y", 4)
    symbolic = ca.Function("f", [x, y], [table("value", {"x": x, "y": y})])
    xs, ys = np.array([0.1, 0.7, 1.9, 2.4]), np.array([0.0, 0.3, 0.9, 1.2])

    numeric = table("value", {"x": xs, "y": ys})

    assert np.asarray(symbolic(xs, ys)) == pytest.approx(np.asarray(numeric), rel=1e-10)


def test_bspline_interpolator_is_smooth():
    x = np.linspace(0.0, 4.0, 9)
    y = np.linspace(0.0, 2.0, 5)
    table = Table()
    table.data = xr.Dataset(
        {"value": (("x", "y"), x[:, None] ** 2 + y[None, :] ** 2)},
        coords={"x": x, "y": y},
    )
    table.add(method="bspline")
    query = ca.MX.sym("query", 1, 2)
    hessian = ca.Function("hessian", [query], [ca.hessian(table("value", query), query)[0]])

    # A cubic spline reproduces the quadratic, including its curvature.
    assert float(table("value", np.array([[1.3, 0.7]]))) == pytest.approx(1.3**2 + 0.7**2)
    assert np.asarray(hessian([1.3, 0.7])) == pytest.approx(np.diag([2.0, 2.0]))


# ------------------------------------------------------------------------------
# Status messages
# ------------------------------------------------------------------------------


@pytest.fixture
def default_sink():
    yield
    set_status_sink(None)


def test_status_is_printed_by_default(capsys, default_sink):
    status("done")

    assert capsys.readouterr().out == "done\n"


def test_status_can_go_elsewhere(capsys, default_sink):
    messages = []
    set_status_sink(messages.append)

    status("done")

    assert messages == ["done"]
    assert capsys.readouterr().out == ""


def test_status_can_be_restored(capsys, default_sink):
    set_status_sink(lambda message: None)
    set_status_sink(None)

    status("back")

    assert capsys.readouterr().out == "back\n"


def test_objects_report_through_status(default_sink):
    messages = []
    set_status_sink(messages.append)
    table = Table()
    table.verbose = True
    table.add_interpolator("value", ["x", "y"], [slice(None), slice(None)], "value", "linear")

    table.remove_interpolator("value")

    assert any("value" in message for message in messages)


def test_quiet_objects_report_only_their_errors(default_sink):
    messages = []
    set_status_sink(messages.append)
    table = Table()

    table.add_interpolator("value", ["x", "y"], [slice(None), slice(None)], "value", "linear")
    table.add_constant("offset", 1.0)
    table.remove_interpolator("offset")
    assert messages == []

    table.remove_interpolator("missing")
    assert messages == ["💔 missing not found in table models."]


def test_info_follows_verbose(default_sink):
    messages = []
    set_status_sink(messages.append)
    table = Table()

    table.info("ℹ️ quiet")
    table.verbose = True
    table.info("ℹ️ loud")

    assert messages == ["ℹ️ loud"]


def test_calm_forecasts_are_quiet_by_default(default_sink):
    from architeuthis.forecast import calm_forecast

    messages = []
    set_status_sink(messages.append)

    calm_forecast("wave")
    assert messages == []
    calm_forecast("current", verbose=True)
    assert len(messages) == 2


# ------------------------------------------------------------------------------
# Setup on first use
# ------------------------------------------------------------------------------


@pytest.fixture
def clean_logging(monkeypatch):
    # The logging plugin of pytest adds its handlers around each phase of a test, so the tests
    # empty the list themselves, through this function.
    root = logging.getLogger()
    handlers = list(root.handlers)
    level = root.level

    def clean(*new_handlers):
        root.handlers[:] = new_handlers
        return root

    yield clean
    root.handlers[:] = handlers
    root.setLevel(level)


def test_setup_logging_configures_the_console(clean_logging):
    root = clean_logging()

    setup_logging()

    assert len(root.handlers) == 1
    assert root.level == logging.INFO


def test_setup_logging_keeps_the_logging_of_the_application(clean_logging):
    handler = logging.NullHandler()
    root = clean_logging(handler)

    setup_logging()

    assert root.handlers == [handler]


def test_setup_logging_can_force_its_configuration(clean_logging):
    handler = logging.NullHandler()
    root = clean_logging(handler)

    setup_logging(level=logging.WARNING, force=True)

    assert handler not in root.handlers
    assert root.level == logging.WARNING


def test_load_data_sets_logging_up(clean_logging):
    root = clean_logging()

    Table().load_data()

    assert len(root.handlers) == 1


# ------------------------------------------------------------------------------
# Function models
# ------------------------------------------------------------------------------


def cubic_power(x, p):
    return p["k"] * x["stw"] ** 3 + p["c"] * x["tws"]


def power_and_components(x, p):
    calm = p["k"] * x["stw"] ** 3
    wind = p["c"] * x["tws"]
    return calm + wind, {"calm_water": calm, "wind": wind}


PARAMETERS = {"k": 1.2, "c": 2.0}


def test_function_model_passes_its_inputs_and_args():
    model = common.FunctionModel(cubic_power, ["stw", "tws"], {"p": PARAMETERS})

    assert model.input_names() == ["stw", "tws"]
    assert model({"stw": 10.0, "tws": 5.0, "other": 1.0}) == pytest.approx(1210.0)


def test_function_model_reports_a_missing_input():
    model = common.FunctionModel(cubic_power, ["stw", "tws"], {"p": PARAMETERS})

    with pytest.raises(KeyError, match="tws"):
        model({"stw": 10.0})


@pytest.mark.parametrize(
    "output, expected",
    [
        (None, 1210.0),
        (0, 1210.0),
        ("calm_water", 1200.0),
        ("wind", 10.0),
        (lambda result: result[1]["calm_water"] / 2.0, 600.0),
    ],
)
def test_function_model_selects_its_output(output, expected):
    model = common.FunctionModel(
        power_and_components,
        ["stw", "tws"],
        {"p": PARAMETERS},
        output=output,
    )

    assert model({"stw": 10.0, "tws": 5.0}) == pytest.approx(expected)


def test_function_model_reports_an_unknown_output():
    model = common.FunctionModel(power_and_components, ["stw", "tws"], {"p": PARAMETERS}, output="waves")

    with pytest.raises(KeyError, match="waves"):
        model({"stw": 10.0, "tws": 5.0})


def test_add_function_registers_a_model_queried_like_a_table():
    table = Table()
    table.add_function("power", cubic_power, inputs=["stw", "tws"], args={"p": PARAMETERS})

    result = table("power", {"stw": np.array([1.0, 2.0]), "tws": 5.0, "unused": np.zeros(3)})

    assert isinstance(result, ca.DM)
    assert np.asarray(result).ravel() == pytest.approx([11.2, 19.6])
    assert table.input_names("power") == ["stw", "tws"]
    assert table.var_keys == {"power"}
    assert table.interpolators is table.models


def test_function_model_takes_array_queries():
    table = Table()
    table.add_function("power", cubic_power, inputs=["stw", "tws"], args={"p": PARAMETERS})

    result = table("power", np.array([[1.0, 5.0], [2.0, 0.0]]))

    assert np.asarray(result).ravel() == pytest.approx([11.2, 9.6])


def test_function_model_is_differentiable():
    table = Table()
    table.add_function("power", cubic_power, inputs=["stw", "tws"], args={"p": PARAMETERS})
    stw = ca.MX.sym("stw")

    power = table("power", {"stw": stw, "tws": 5.0})
    gradient = ca.Function("gradient", [stw], [ca.gradient(power, stw)])

    assert float(gradient(10.0)) == pytest.approx(3.0 * 1.2 * 100.0)


def test_query_missing_an_input_names_it():
    table = Table()
    table.add_function("power", cubic_power, inputs=["stw", "tws"], args={"p": PARAMETERS})

    with pytest.raises(KeyError, match="tws"):
        table("power", {"stw": 10.0})


def test_table_queries_ignore_other_keys():
    table = Table()
    table.add()

    result = table("value", {"x": 1.0, "y": 1.0, "z": np.zeros(4)})

    assert float(result) == pytest.approx(11.0)


def test_interpolators_and_functions_share_the_models():
    table = Table()
    table.add()
    table.add_function("power", cubic_power, inputs=["stw", "tws"], args={"p": PARAMETERS})
    table.add_function("power", lambda x: 0.0, inputs=["stw"])

    assert set(table.models) == {"value", "power"}
    assert isinstance(table.models["value"], HybridInterpolatedModel)
    assert isinstance(table.models["power"], common.FunctionModel)

    table.remove_model("power")
    table.remove_interpolator("value")

    assert table.models == {}
    assert table.var_keys == set()


# ------------------------------------------------------------------------------
# Functions of the whole query, numeric functions
# ------------------------------------------------------------------------------


def numeric_power(x, p):
    """Plain NumPy, as a model of another library: it fails on CasADi symbols."""
    calm = p["k"] * np.asarray(x["stw"], dtype=float) ** 3
    wind = p["c"] * np.asarray(x["tws"], dtype=float) * np.cos(np.radians(x["twa"]))
    return calm + wind, {"calm_water": calm}


def numeric_model(output=None):
    return common.FunctionModel(numeric_power, ["stw", "tws", "twa"], {"p": PARAMETERS}, output=output, numeric=True)


def test_function_without_inputs_takes_the_whole_query():
    seen = {}

    def power(x):
        seen.update(x)
        return 1.2 * x["stw"] ** 3

    table = Table()
    table.add_function("power", power)

    assert table.input_names("power") is None
    assert float(table("power", {"stw": 10.0, "tws": 5.0})) == pytest.approx(1200.0)
    assert set(seen) == {"stw", "tws"}


def test_function_of_the_whole_query_needs_a_dict():
    table = Table()
    table.add_function("power", lambda x: x["stw"])

    with pytest.raises(TypeError, match="dict"):
        table("power", np.array([[1.0, 5.0]]))


def test_numeric_function_takes_numbers():
    model = numeric_model()

    assert model({"stw": 10.0, "tws": 5.0, "twa": 0.0}) == pytest.approx(1210.0)
    # A DM, as the queries of the other models give, is read as an array
    assert model({"stw": ca.DM([10.0, 0.0]), "tws": 5.0, "twa": 0.0}) == pytest.approx([1210.0, 10.0])


def test_numeric_function_is_differentiated_by_finite_differences():
    stw, tws = ca.MX.sym("stw", 4), ca.MX.sym("tws", 4)
    speeds, winds = np.linspace(6.0, 12.0, 4), np.linspace(10.0, 25.0, 4)

    power = numeric_model()({"stw": stw, "tws": tws, "twa": 60.0})
    function = ca.Function("f", [stw, tws], [power, ca.jacobian(power, stw), ca.jacobian(power, tws)])
    value, by_speed, by_wind = (np.asarray(result) for result in function(speeds, winds))

    assert value.ravel() == pytest.approx(1.2 * speeds**3 + 2.0 * winds * 0.5)
    # Each point only depends on its own inputs
    assert by_speed == pytest.approx(np.diag(3.0 * 1.2 * speeds**2), rel=1e-6, abs=1e-6)
    assert by_wind == pytest.approx(np.eye(4), rel=1e-6, abs=1e-6)


def test_numeric_function_selects_its_output():
    stw = ca.MX.sym("stw", 2)

    calm = numeric_model(output="calm_water")({"stw": stw, "tws": 5.0, "twa": 0.0})

    assert np.asarray(ca.Function("f", [stw], [calm])([10.0, 0.0])).ravel() == pytest.approx([1200.0, 0.0])


def test_numeric_function_gives_all_its_derivatives_in_one_call():
    calls = []

    def power(x):
        calls.append(len(x["stw"]))
        return 1.2 * x["stw"] ** 3 + x["tws"]

    model = common.FunctionModel(power, ["stw", "tws"], numeric=True)
    stw, tws = ca.MX.sym("stw", 5), ca.MX.sym("tws", 5)
    jacobian = ca.Function("j", [stw, tws], [ca.jacobian(model({"stw": stw, "tws": tws}), ca.vertcat(stw, tws))])

    jacobian(np.linspace(6.0, 12.0, 5), np.full(5, 10.0))

    # Two points per input and row, whatever the number of rows
    assert calls == [20]


def test_numeric_function_is_differentiated_on_one_side_at_the_edge_of_its_domain():
    def root(x):
        with np.errstate(invalid="ignore"):
            return np.sqrt(x["swh"]) + 2.0 * x["swh"]

    swh = ca.MX.sym("swh", 2)
    model = common.FunctionModel(root, ["swh"], numeric=True)
    slope = ca.Function("slope", [swh], [ca.jacobian(model({"swh": swh}), swh)])

    slopes = np.diag(np.asarray(slope([0.0, 1.0])))

    # The square root has no value below 0
    assert np.isfinite(slopes).all()
    assert slopes[1] == pytest.approx(2.5, rel=1e-6)


def test_models_of_one_numeric_function_share_its_calls():
    calls = []

    def polar(x, p):
        calls.append(len(x["stw"]))
        power = p["k"] * x["stw"] ** 3
        return 0.2 * power, {"bhp": power}

    table = Table()
    table.add_function("hourly_consumption", polar, ["stw"], args={"p": PARAMETERS}, numeric=True)
    table.add_function("bhp", polar, ["stw"], args={"p": PARAMETERS}, output="bhp", numeric=True)
    stw = ca.MX.sym("stw", 3)
    both = ca.Function("both", [stw], [table("hourly_consumption", {"stw": stw}), table("bhp", {"stw": stw})])

    consumption, bhp = (np.asarray(result).ravel() for result in both([8.0, 10.0, 12.0]))

    assert calls == [3]
    assert bhp == pytest.approx(1.2 * np.array([8.0, 10.0, 12.0]) ** 3)
    assert consumption == pytest.approx(0.2 * bhp)


def test_numeric_function_drives_an_optimization():
    opti = ca.Opti()
    stw = opti.variable(3)
    opti.set_initial(stw, 5.0)
    model = common.FunctionModel(lambda x: (x["stw"] - 9.0) ** 2 + 1.0, ["stw"], numeric=True)
    opti.minimize(ca.sum1(model({"stw": stw})))
    opti.solver("ipopt", {"print_time": False}, {"print_level": 0, "hessian_approximation": "limited-memory"})

    solution = opti.solve()

    assert np.asarray(solution.value(stw)) == pytest.approx(9.0, abs=1e-4)


def test_numeric_function_refuses_sx():
    with pytest.raises(TypeError, match="MX"):
        numeric_model()({"stw": ca.SX.sym("stw"), "tws": 5.0, "twa": 0.0})


def test_numeric_function_is_copied_without_its_casadi_functions():
    import copy

    model = numeric_model()
    model({"stw": ca.MX.sym("stw", 2), "tws": 5.0, "twa": 0.0})

    clone = copy.deepcopy(model)

    assert len(model._callbacks) == 1 and clone._callbacks == {}
    assert clone({"stw": 10.0, "tws": 5.0, "twa": 0.0}) == pytest.approx(1210.0)
