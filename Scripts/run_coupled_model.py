"""Run the fixed-demand initialization through coupled mode choice and assignment."""

import numpy as np
import pandas as pd

from assignment_tools import (
    run_auto_assignment,
    run_transit_assignment,
)

from emme_project import (
    COUPLED_DETAIL,
    COUPLED_DIR,
    COUPLED_ID,
    connect_to_emme,
    load_coupled_mapping,
)
from export_scenario_results import export_scenario
from mode_choice import load_mode_choice_inputs, predict_mode_choice

# Coupled equilibrium settings
MAX_UPDATES = 20
TOLERANCE = 0.00001
DAMPING = 1.0
MAX_AUTO_GAP = 0.00015


def main():
    history_file = COUPLED_DIR / "convergence_history.csv"
    if history_file.exists() or COUPLED_DETAIL.exists():
        raise RuntimeError("Coupled model output already exists.")

    modeller, bank = connect_to_emme()
    scenario = bank.scenario(COUPLED_ID)
    if scenario is None:
        raise RuntimeError("Prepare the coupled scenario before running assignment.")
    matrix_ids = load_coupled_mapping(bank)

    zones = list(scenario.zone_numbers)

    inputs = load_mode_choice_inputs(zones)

    active = inputs["active"]
    total = inputs["total"]
    occupancy = inputs["occupancy"]


    def read_matrix(key):
        return bank.matrix(matrix_ids[key]).get_numpy_data(
            scenario_id=COUPLED_ID
        ).astype(float)


    def write_matrix(key, values):
        bank.matrix(matrix_ids[key]).set_numpy_data(
            values,
            scenario_id=COUPLED_ID
        )

        assert np.allclose(read_matrix(key), values)


    history = []
    converged = False

    for iteration in range(MAX_UPDATES + 1):

        print(f"Iteration {iteration}")

        # 1. Read current demand
        current_auto = read_matrix("auto_demand")
        current_transit = read_matrix("transit_demand")

        # Check demand conservation
        current_persons = (
            current_auto * occupancy
            + current_transit
        )

        assert np.allclose(
            current_persons[active],
            total[active],
            rtol=1e-6,
            atol=1e-4
        )

        # 2. Auto assignment
        auto_report = run_auto_assignment(
            modeller, scenario, matrix_ids
        )

        last = auto_report["iterations"][-1]
        auto_gap = last["gaps"]["relative"]

        assert scenario.has_traffic_results

        if (
            auto_report["stopping_criterion"] != "RELATIVE_GAP"
            or not np.isfinite(auto_gap)
            or auto_gap > MAX_AUTO_GAP
        ):
            raise RuntimeError("Unacceptable auto assignment gap.")

        # 3. Transit assignment
        transit_report = run_transit_assignment(
            modeller, scenario, matrix_ids
        )

        summary = transit_report["summary"]

        assert scenario.has_transit_results
        assert summary["not_assigned_demand"] == 0
        assert summary["aux_transit_only_demand"] == 0

        # 4. Read updated skims
        auto_time = read_matrix("auto_time")
        transit_impedance = read_matrix("transit_impedance")

        # 5. Predict target demand
        _, target_transit = predict_mode_choice(
            auto_time,
            transit_impedance,
            inputs
        )

        # 6. Calculate convergence residual
        residual = (
            np.abs(target_transit - current_transit)[active].sum()
            / total[active].sum()
        )

        print("Auto vehicles:", current_auto.sum())
        print("Transit trips:", current_transit.sum())
        print("Target transit trips:", target_transit.sum())
        print("Auto gap:", auto_gap)
        print("Residual (%):", 100 * residual)

        # 7. Record iteration results
        history.append({
            "iteration": iteration,
            "auto_vehicles": current_auto.sum(),
            "transit_trips": current_transit.sum(),
            "target_transit_trips": target_transit.sum(),
            "transit_share_pct":
                100 * current_transit[active].sum()
                / total[active].sum(),
            "residual_pct": 100 * residual,
            "auto_gap": auto_gap,
            "auto_iterations": last["number"],
            "VHT": last["total_vehicle_hours_travelled"],
            "VKT": last["total_vehicle_distance_travelled"],
            "transit_impedance": summary["mean_impedance"],
            "total_boardings": summary["total_boardings"]
        })

        pd.DataFrame(history).to_csv(
            history_file,
            index=False
        )

        # 8. Check convergence before updating demand
        if residual <= TOLERANCE:
            converged = True
            print("\nCOUPLED MODEL CONVERGED")
            break

        if iteration == MAX_UPDATES:
            break

        # 9. Update demand with optional damping
        updated_transit = inputs["observed_transit"].copy()
        updated_auto = inputs["observed_auto"].copy()

        updated_transit[active] = (
            (1 - DAMPING) * current_transit[active]
            + DAMPING * target_transit[active]
        )

        updated_auto[active] = (
            (total[active] - updated_transit[active])
            / occupancy[active]
        )

        write_matrix("auto_demand", updated_auto)
        write_matrix("transit_demand", updated_transit)

    if not converged:
        raise RuntimeError("The mode-choice and assignment loop did not converge.")
    export_scenario(modeller, bank, COUPLED_ID, matrix_ids, COUPLED_DETAIL)


if __name__ == "__main__":
    main()
