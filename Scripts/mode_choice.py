"""Align local model inputs and predict auto vehicle trips and transit person trips."""

import json

import numpy as np
import pandas as pd

from emme_project import RESULTS_DIR

INPUT_DIR = RESULTS_DIR / "Mode_Choice"


def load_mode_choice_inputs(zones):

    with open(INPUT_DIR / "final_model.json", encoding="utf-8") as f:
        model = json.load(f)

    od = pd.read_csv(
        INPUT_DIR / "baseline_mode_choice_od.csv"
    )

    assert model["selected_model"] == "M6a"

    # Align OD records with EMME zone order
    index = pd.MultiIndex.from_product(
        [zones, zones],
        names=["origin", "destination"]
    )

    od = od.set_index(["origin", "destination"])

    assert od.index.is_unique
    assert len(od) == len(index)
    assert index.isin(od.index).all()

    od = od.reindex(index)

    n = len(zones)

    def get_array(column):
        return od[column].to_numpy(dtype=float).reshape(n, n)

    total = get_array("total_person_trips")
    occupancy = get_array("origin_occupancy")

    interzonal = ~np.eye(n, dtype=bool)
    active = interzonal & (total > 0)

    assert np.isfinite(total).all()
    assert np.isfinite(occupancy).all()
    assert (occupancy >= 1).all()

    beta = model["parameters"]

    # Utility components that remain fixed
    static_utility = (
        beta["ASC Transit"]
        + beta["Beta Car Ownership"]
        * get_array("car_ownership")
        - beta["Beta Parking Cost"]
        * get_array("parking_cost")
        + beta["Beta Multi-Family Share"]
        * get_array("multi_family_share")
        + beta["Beta Log Housing"]
        * get_array("log_housing")
        + beta["Beta Log Employment"]
        * get_array("log_employment")
    )

    assert np.isfinite(static_utility[active]).all()

    return {
        "total": total,
        "occupancy": occupancy,
        "active": active,
        "static_utility": static_utility,
        "beta_time": beta["Beta Generalized Time"],
        "observed_auto": get_array("auto_vehicle_trips"),
        "observed_transit": get_array("transit_person_trips"),
    }


def predict_mode_choice(auto_time, transit_impedance, inputs):

    active = inputs["active"]
    total = inputs["total"]

    auto_time = np.asarray(auto_time, dtype=float)
    transit_impedance = np.asarray(transit_impedance, dtype=float)

    assert auto_time.shape == total.shape
    assert transit_impedance.shape == total.shape

    assert np.isfinite(auto_time[active]).all()
    assert np.isfinite(transit_impedance[active]).all()

    assert ((auto_time[active] > 0)
            & (auto_time[active] < 1e19)).all()

    assert ((transit_impedance[active] > 0)
            & (transit_impedance[active] < 1e19)).all()

    utility = (
        inputs["static_utility"][active]
        + inputs["beta_time"]
        * (transit_impedance[active] - auto_time[active])
    )

    probability = np.exp(-np.logaddexp(0, -utility))

    transit = inputs["observed_transit"].copy()
    auto_vehicles = inputs["observed_auto"].copy()

    transit[active] = total[active] * probability

    auto_vehicles[active] = (
        (total[active] - transit[active])
        / inputs["occupancy"][active]
    )

    return auto_vehicles, transit
