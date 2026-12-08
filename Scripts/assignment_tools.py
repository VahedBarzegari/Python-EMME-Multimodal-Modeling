"""Run SOLA and Extended Transit Assignment using working matrix bindings."""

import json
from pathlib import Path

SPEC_DIR = Path(__file__).resolve().parent / "Specifications"


def load_specification(name):

    with open(SPEC_DIR / f"{name}.json", encoding="utf-8") as f:
        return json.load(f)


def run_auto_assignment(modeller, scenario, matrix_ids):

    spec = load_specification("sola")

    spec["classes"][0]["demand"] = matrix_ids["auto_demand"]

    spec["classes"][0]["results"]["od_travel_times"][
        "shortest_paths"
    ] = matrix_ids["auto_time"]

    tool = modeller.tool(
        "inro.emme.traffic_assignment.sola_traffic_assignment"
    )

    report = tool(
        spec,
        scenario=scenario
    )

    return report


def run_transit_assignment(modeller, scenario, matrix_ids):

    spec = load_specification("transit_assignment")

    spec["demand"] = matrix_ids["transit_demand"]

    spec["od_results"]["total_impedance"] = (
        matrix_ids["transit_impedance"]
    )

    tool = modeller.tool(
        "inro.emme.transit_assignment.extended_transit_assignment"
    )

    report = tool(
        spec,
        scenario=scenario,
        add_volumes=False,
        save_strategies=True,
        class_name="coupled_transit"
    )

    return report
