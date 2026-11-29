import logging
import tempfile
from pathlib import Path

from revoletion import run, simulation, utils
from revoletion import scenario as scn
from revoletion.blocks import ElectricFleetUnit
from revoletion.blocks.visitors import PlotTraces, VisualizationBlockVisitor
from revoletion.optimization import Solver

_LOGGER = logging.getLogger(__name__)
_SIM_DURATION_DAYS = 2  # duration is irrelevant as we only test that all fields are present


def test_plot_shows_all_lines_of_every_electric_fleet_unit(monkeypatch):
    """Every electric fleet unit must get all of its lines in the result plot.

    Regression test for a bug that led to missing external AC/DC charging info.

    The test runs a real scenario (bev_grid).
    """

    # Capture what the VisualizationBlockVisitor.create_plot_traces received and returned
    # during the run so that we can inspect it
    captured = {}
    create_plot_traces = VisualizationBlockVisitor.create_plot_traces

    def create_and_capture_plot_traces(self, block_registry) -> PlotTraces:
        plot_traces = create_plot_traces(self, block_registry)
        captured["block_registry"] = block_registry
        captured["plot_traces"] = plot_traces
        return plot_traces

    monkeypatch.setattr(VisualizationBlockVisitor, "create_plot_traces", create_and_capture_plot_traces)

    # Define and run the target scenario
    scenario_name = "bev_grid"
    example_scenarios_path = Path(__file__).resolve().parents[2] / "example" / "scenarios.csv"
    with tempfile.TemporaryDirectory() as tempdir_raw:
        simulation_paths = scn.SimulationPaths.from_plain_paths(
            scenario=example_scenarios_path,
            output=Path(tempdir_raw),
        )
        parameters = utils.read_scenario_from_file(simulation_paths.scenario)[scenario_name].copy()
        parameters[("scenario", "sim_duration")] = _SIM_DURATION_DAYS

        worker = run.ScenarioWorker(
            simulation_paths,
            simulation.SimulationSettings(solver=Solver.CBC),
            name=scenario_name,
            parameters=parameters,
            logger=_LOGGER,
            status_update=lambda status, queue: None,
        )
        worker.execute()

    assert "plot_traces" in captured, "the run did not create the result plot"

    names = {trace.name for trace in captured["plot_traces"].plot_lines}
    units: dict[str, ElectricFleetUnit] = captured["block_registry"].get("ElectricFleetUnit", {})
    assert units, "the scenario contains no electric fleet units"

    has_units_with_external_charging = False
    for unit_name, unit in units.items():
        assert any(name.startswith(f"{unit_name} (dis-)charge power") for name in names), (
            f"{unit_name} is missing (dis-)charge power trace"
        )
        assert f"{unit_name} SOC" in names, f"{unit_name} is missing SOC trace"
        assert f"{unit_name} SOH" in names, f"{unit_name} is missing SOH trace"
        assert f"{unit_name} consumption power" in names, f"{unit_name} is missing consumption power trace"

        for mode in ["ac", "dc"]:
            pwr = getattr(unit, f"pwr_ext_{mode}_max")  # avoid silent failures by attribute renaming
            line = f"{unit_name} external {mode.upper()} charging power (max. {pwr / 1e3:.1f} kW)"
            if pwr > 0:
                has_units_with_external_charging = True
                assert line in names, f"{unit_name} is missing external {mode.upper()} charging trace"
            else:
                # a mode the unit cannot use must stay out of the plot
                assert not any(name.startswith(f"{unit_name} external {mode.upper()}") for name in names), (
                    f"{unit_name} has external {mode.upper()} charging disabled but is reported in the plot"
                )

    assert has_units_with_external_charging, "the scenario contains no electric fleet units with external charging"
