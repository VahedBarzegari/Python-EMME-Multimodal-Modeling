"""Compare five independent frequency trials with a matched no-policy control."""

import json

import numpy as np
import pandas as pd

from assignment_tools import load_specification, run_transit_assignment
from emme_project import (
    CANDIDATE_FILE,
    COUPLED_ID,
    POLICY_ID,
    TARGET_DIR,
    connect_to_emme,
    headways,
    load_coupled_mapping,
    matrix_values,
)
from export_scenario_results import export_scenario
from mode_choice import load_mode_choice_inputs, predict_mode_choice

OUT = TARGET_DIR / "Experiments"

INNER_GAP = 1e-5
MAX_FINAL_GAP = 1.5e-5
OUTER_TOL = 2e-6  # fraction = 0.0002 percent
MAX_INNER_ITER = 1500
MAX_UPDATES = 30
DAMPING = 1.0
PERIOD_HOURS = 1.0
FREQ_INCREASE = 0.20
NAMES = {"auto_demand": "p8aud", "transit_demand": "p8trd",
         "auto_time": "p8atim", "transit_impedance": "p8trim"}
OBJECTIVES = {
    "ridership": "additional_transit_trips",
    "auto_reduction": "reduced_auto_vehicle_trips",
    "auto_vht": "auto_vht_savings",
    "transit_impedance": "fixed_transit_impedance_savings_mean_equiv_min",
    "ridership_efficiency": "new_transit_trips_per_extra_bus_km",
    "time_efficiency": "transit_passenger_hours_saved_per_extra_bus_km",
}


def save_json(path, data):
    path.write_text(json.dumps(data, indent=4), encoding="utf-8")


def snapshot(bank, mapping, sid):
    return {key: matrix_values(bank, sid, mid) for key, mid in mapping.items()}


def write(bank, mapping, key, array):
    mid = mapping[key]
    bank.matrix(mid).set_numpy_data(array, scenario_id=POLICY_ID)
    assert np.allclose(matrix_values(bank, POLICY_ID, mid), array, rtol=1e-6, atol=1e-6)


def reset(bank, scenario, mapping, arrays, original_headways, route_id, line_ids):
    assert scenario.number == POLICY_ID
    for key, array in arrays.items():
        write(bank, mapping, key, array)
        assert np.array_equal(matrix_values(bank, POLICY_ID, mapping[key]), array)
    selected = set(line_ids)
    network = scenario.get_network()
    lines = list(network.transit_lines())
    assert {line.id.strip() for line in lines} == set(original_headways)
    expected = {}
    for line in lines:
        line_id = line.id.strip()
        old = original_headways[line_id]
        expected[line_id] = round(old / (1 + FREQ_INCREASE), 2) if line_id in selected else old
        line.headway = expected[line_id]
    scenario.title = f"Frequency Policy Route {route_id}" if route_id else "Frequency Policy Control"
    scenario.publish_network(network)
    scenario.has_traffic_results = False
    scenario.has_transit_results = False
    actual = headways(scenario)
    assert set(actual) == set(expected)
    for lid in actual:
        assert np.isclose(actual[lid], expected[lid], rtol=0, atol=1e-5)
    return actual


def solve(modeller, bank, scenario, mapping, inputs, out):
    assert scenario.number == POLICY_ID
    active, total, occupancy = (inputs[k] for k in ("active", "total", "occupancy"))
    denominator = total[active].sum()
    tool = modeller.tool("inro.emme.traffic_assignment.sola_traffic_assignment")
    spec = load_specification("sola")
    spec["classes"][0]["demand"] = mapping["auto_demand"]
    spec["classes"][0]["results"]["od_travel_times"]["shortest_paths"] = mapping["auto_time"]
    spec["stopping_criteria"].update(max_iterations=MAX_INNER_ITER,
        relative_gap=INNER_GAP, best_relative_gap=0.001, normalized_gap=0.0001)
    # Retain scheduled buses as background traffic in the control and policy runs.
    history = []
    for iteration in range(MAX_UPDATES + 1):
        a = snapshot(bank, mapping, POLICY_ID)
        auto, transit = a["auto_demand"], a["transit_demand"]
        assert np.isfinite(auto).all() and np.isfinite(transit).all()
        assert (auto >= 0).all() and (transit >= 0).all()
        assert np.allclose((auto * occupancy + transit)[active], total[active], rtol=1e-6, atol=1e-4)
        assert np.allclose(auto[~active], inputs["observed_auto"][~active])
        assert np.allclose(transit[~active], inputs["observed_transit"][~active])
        auto_report = tool(spec, scenario=scenario)
        last = auto_report["iterations"][-1]
        gap = last["gaps"]["relative"]
        if (not scenario.has_traffic_results or not np.isfinite(gap)
                or gap < 0 or gap > MAX_FINAL_GAP
                or auto_report["stopping_criterion"] != "RELATIVE_GAP"):
            save_json(out / "inner_failure.json", {"iteration": iteration,
                "criterion": str(auto_report["stopping_criterion"]), "gap": float(gap)})
            raise RuntimeError(f"Unacceptable SOLA result: {auto_report['stopping_criterion']}, gap {gap}")
        summary = run_transit_assignment(modeller, scenario, mapping)["summary"]
        assert scenario.has_transit_results
        assert summary["not_assigned_demand"] == 0 and summary["aux_transit_only_demand"] == 0
        new = snapshot(bank, mapping, POLICY_ID)
        _, target = predict_mode_choice(new["auto_time"], new["transit_impedance"], inputs)
        residual = np.abs(target - transit)[active].sum() / denominator
        assert np.isfinite(residual)
        history.append({"iteration": iteration, "auto_vehicles": float(auto.sum()),
            "transit_trips": float(transit.sum()), "target_transit_trips": float(target.sum()),
            "transit_share_pct": float(100 * transit[active].sum() / denominator),
            "residual_pct": float(100 * residual), "auto_gap": float(gap),
            "auto_iterations": int(last["number"]), "VHT": float(last["total_vehicle_hours_travelled"]),
            "VKT": float(last["total_vehicle_distance_travelled"]),
            "transit_impedance": float(summary["mean_impedance"]),
            "total_boardings": float(summary["total_boardings"])})
        pd.DataFrame(history).to_csv(out / "convergence_history.csv", index=False)
        print(f"Iteration {iteration}: transit {transit.sum():.6f} | residual {100*residual:.8f}% | SOLA {gap:.8f}", flush=True)
        if residual <= OUTER_TOL:
            return history[-1]
        if iteration == MAX_UPDATES:
            raise RuntimeError("Outer tolerance not achieved; no equilibrium ranking.")
        updated_t = inputs["observed_transit"].copy()
        updated_a = inputs["observed_auto"].copy()
        updated_t[active] = (1-DAMPING)*transit[active] + DAMPING*target[active]
        updated_a[active] = (total[active] - updated_t[active]) / occupancy[active]
        write(bank, mapping, "auto_demand", updated_a)
        write(bank, mapping, "transit_demand", updated_t)
    raise RuntimeError("Unexpected loop exit")


def trial(modeller, bank, scenario, mapping, start, original_headways, inputs,
          route_id=None, line_ids=()):
    label = f"Route_{route_id}" if route_id else "Control"
    out = OUT / label
    out.mkdir(exist_ok=False)
    status = {"scenario": POLICY_ID, "route_id": route_id, "converged": False, "export_complete": False}
    save_json(out / "run_status.json", status)
    try:
        print(f"\n===== {label} =====", flush=True)
        actual = reset(bank, scenario, mapping, start, original_headways, route_id, line_ids)
        pd.DataFrame([{"line_id": lid, "base_headway": old, "new_headway": actual[lid]}
                      for lid, old in original_headways.items()]).to_csv(out / "headways.csv", index=False)
        last = solve(modeller, bank, scenario, mapping, inputs, out)
        status.update(converged=True, final_residual_pct=last["residual_pct"], final_auto_gap=last["auto_gap"])
        save_json(out / "run_status.json", status)
        detail = out / "Detailed"
        summary = export_scenario(modeller, bank, POLICY_ID, mapping, detail)
        status["export_complete"] = True
        save_json(out / "run_status.json", status)
        return summary, last, detail, actual
    except Exception as exc:
        status["error"] = repr(exc)
        save_json(out / "run_status.json", status)
        raise


def ranks(frame):
    result = frame[["route_id"]].copy()
    for name, col in OBJECTIVES.items():
        result[name] = frame[col].rank(method="min", ascending=False).astype(int)
    values = frame[list(OBJECTIVES.values())].to_numpy(float)
    assert np.isfinite(values).all()
    result["pareto_nondominated"] = [not np.any(np.all(values >= r, axis=1) & np.any(values > r, axis=1)) for r in values]
    return result


def read_od(path, zones):
    frame = pd.read_csv(path, index_col=0)
    frame.index = frame.index.astype(int)
    frame.columns = frame.columns.astype(int)
    assert frame.index.is_unique and frame.columns.is_unique
    assert set(frame.index) == set(zones) == set(frame.columns)
    return frame.loc[zones, zones].to_numpy(dtype=float)


def route_lengths(network, line_ids):
    lengths = {}
    for lid in line_ids:
        line = network.transit_line(lid)
        assert line is not None
        length = 0.0
        for segment in line.segments(include_hidden=True):
            if segment.j_node is not None:
                link = network.link(segment.i_node.number, segment.j_node.number)
                assert link is not None
                length += link.length
        assert length > 0
        lengths[lid] = length
    return lengths


def calculate_metrics(route_id, line_ids, detail, summary, last, base_summary, base_last,
                      base_arrays, base_actual, zones, extra_bus_km):
    # Existing transit passengers' OD weights stay fixed to isolate skim changes.
    base_q = base_arrays["transit_demand"]
    mask = (~np.eye(len(zones), dtype=bool)) & (base_q > 0)
    q = base_q[mask]
    new_g = read_od(detail / "transit_impedance.csv", zones)
    new_actual = sum(read_od(detail / f"{key}.csv", zones)
                     for key in ("ivt", "wait", "walk"))
    assert np.isfinite(new_g[mask]).all() and np.isfinite(new_actual[mask]).all()
    g_saving = float(np.sum(q * (base_arrays["transit_impedance"][mask] - new_g[mask])))
    time_saving_hours = float(np.sum(q * (base_actual[mask] - new_actual[mask])) / 60)
    ridership_gain = float(summary["transit_trips"] - base_summary["transit_trips"])
    auto_reduction = float(base_summary["auto_vehicles"] - summary["auto_vehicles"])
    vht_saving = float(base_last["VHT"] - last["VHT"])
    assert extra_bus_km > 0
    return {
        "route_id": route_id,
        "line_ids": ", ".join(line_ids),
        "scenario": POLICY_ID,
        "frequency_increase_pct": 100 * FREQ_INCREASE,
        "assumed_period_hours": PERIOD_HOURS,
        "additional_bus_vkt": extra_bus_km,
        "transit_trips": float(summary["transit_trips"]),
        "auto_vehicles": float(summary["auto_vehicles"]),
        "transit_share_pct": float(summary["transit_share_pct"]),
        "transit_share_change_pp": float(summary["transit_share_pct"] - base_summary["transit_share_pct"]),
        "additional_transit_trips": ridership_gain,
        "reduced_auto_vehicle_trips": auto_reduction,
        "auto_vht_savings": vht_saving,
        "auto_link_vht_savings": float(base_summary["link_VHT"] - summary["link_VHT"]),
        "auto_vkt_savings": float(base_summary["VKT"] - summary["VKT"]),
        "fixed_transit_impedance_savings_passenger_equiv_min": g_saving,
        "fixed_transit_impedance_savings_mean_equiv_min": g_saving / float(q.sum()),
        "fixed_transit_actual_time_savings_passenger_hours": time_saving_hours,
        "new_transit_trips_per_extra_bus_km": ridership_gain / extra_bus_km,
        "transit_passenger_hours_saved_per_extra_bus_km": time_saving_hours / extra_bus_km,
        "mean_transit_wait": float(summary["mean_transit_wait"]),
        "mean_transit_impedance": float(summary["mean_transit_impedance"]),
        "mean_auto_time": float(summary["mean_auto_time"]),
        "final_residual_pct": float(last["residual_pct"]),
        "final_auto_gap": float(last["auto_gap"]),
        "demand_updates": int(last["iteration"]),
    }


def read_candidates():
    shortlist = pd.read_csv(CANDIDATE_FILE, dtype={"route_id": str, "line_ids": str})
    if len(shortlist) != 5 or not shortlist["route_id"].is_unique:
        raise ValueError("The shortlist must contain five distinct route groups.")
    candidates = {}
    used_lines = set()
    for route_id, ids in shortlist[["route_id", "line_ids"]].itertuples(index=False, name=None):
        if not isinstance(route_id, str) or not route_id.isdecimal() or not isinstance(ids, str):
            raise ValueError("Each route needs a numeric identifier and a list of line IDs.")
        line_ids = tuple(line.strip() for line in ids.split(","))
        if len(line_ids) != 2 or len(set(line_ids)) != 2 or "" in line_ids:
            raise ValueError(f"Route {route_id} must have two distinct directional lines.")
        if used_lines.intersection(line_ids):
            raise ValueError("A directional line appears in more than one route group.")
        used_lines.update(line_ids)
        candidates[route_id] = line_ids
    return candidates


def verify_base(bank, base, mapping, arrays, original_headways):
    assert headways(base) == original_headways
    assert base.has_traffic_results and base.has_transit_results
    for key, matrix_id in mapping.items():
        assert np.array_equal(matrix_values(bank, COUPLED_ID, matrix_id), arrays[key])


def main():
    candidates = read_candidates()
    modeller, bank = connect_to_emme()
    base = bank.scenario(COUPLED_ID)
    if base is None or not (base.has_traffic_results and base.has_transit_results):
        raise RuntimeError("The coupled baseline must be assigned before the experiments.")
    base_mapping = load_coupled_mapping(bank)
    if bank.scenario(POLICY_ID) is not None or OUT.exists():
        raise RuntimeError("The policy scenario or the experiment output already exists.")
    occupied = {matrix.name.strip() for matrix in bank.matrices()}
    prefix = f"s{POLICY_ID // 1000}"
    component_names = {prefix + suffix for suffix in ("ivt", "wat", "wlk", "brd", "tim", "fwt")}
    if occupied & (set(NAMES.values()) | component_names):
        raise RuntimeError("The bank already contains policy working matrix names.")

    zones = list(base.zone_numbers)
    inputs = load_mode_choice_inputs(zones)
    original = snapshot(bank, base_mapping, COUPLED_ID)
    original_h = headways(base)
    if any(not np.isfinite(value) or value <= 0 for value in original_h.values()):
        raise ValueError("Transit lines must have finite, positive baseline headways.")
    lengths = route_lengths(base.get_network(), [lid for group in candidates.values() for lid in group])

    OUT.mkdir(parents=True, exist_ok=False)
    scenario = bank.copy_scenario(COUPLED_ID, POLICY_ID)
    assert list(scenario.zone_numbers) == zones
    existing_ids = {matrix.id for matrix in bank.matrices()}
    mapping = {}
    for key, name in NAMES.items():
        matrix_id = bank.available_matrix_identifier("FULL")
        assert matrix_id not in existing_ids
        matrix = bank.create_matrix(matrix_id)
        matrix.name = name
        matrix.description = "Frequency policy " + key.replace("_", " ")
        mapping[key] = matrix_id
    assert len(set(mapping.values())) == len(mapping)
    save_json(OUT / "matrix_ids.json", mapping)

    # Each intervention starts from the matched no-policy control.
    control, control_last, control_detail, _ = trial(
        modeller, bank, scenario, mapping, original, original_h, inputs,
    )
    control_arrays = snapshot(bank, mapping, POLICY_ID)
    control_elapsed = sum(read_od(control_detail / f"{key}.csv", zones)
                          for key in ("ivt", "wait", "walk"))
    verify_base(bank, base, base_mapping, original, original_h)

    rows = []
    for route_id, line_ids in candidates.items():
        summary, last, detail, actual = trial(
            modeller, bank, scenario, mapping, control_arrays, original_h, inputs,
            route_id, line_ids,
        )
        extra = sum((60 / actual[lid] - 60 / original_h[lid]) * lengths[lid] * PERIOD_HOURS
                    for lid in line_ids)
        metrics = calculate_metrics(
            route_id, line_ids, detail, summary, last, control, control_last,
            control_arrays, control_elapsed, zones, extra,
        )
        control_frequency = sum(60 / original_h[lid] for lid in line_ids)
        trial_frequency = sum(60 / actual[lid] for lid in line_ids)
        metrics["actual_frequency_increase_pct"] = 100 * (trial_frequency / control_frequency - 1)
        pd.DataFrame([metrics]).to_csv(detail.parent / "metrics.csv", index=False)
        rows.append(metrics)
        verify_base(bank, base, base_mapping, original, original_h)

    comparison = pd.DataFrame(rows)
    comparison.to_csv(OUT / "targeted_policy_comparison.csv", index=False)
    rankings = ranks(comparison)
    rankings.to_csv(OUT / "objective_rankings.csv", index=False)
    print(rankings.to_string(index=False))


if __name__ == "__main__":
    main()
