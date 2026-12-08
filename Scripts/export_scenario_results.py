"""Extract assignment matrices, network flows, and performance indicators."""

import numpy as np
import pandas as pd

from assignment_tools import load_specification
from emme_project import REFERENCE_MATRICES, load_coupled_mapping
from mode_choice import load_mode_choice_inputs


def export_scenario(modeller, bank, scenario_id, matrix_ids, output_dir):

    scenario = bank.scenario(scenario_id)

    assert scenario is not None
    assert scenario.has_traffic_results
    assert scenario.has_transit_results

    zones = list(scenario.zone_numbers)
    inputs = load_mode_choice_inputs(zones)

    output_dir.mkdir(parents=True, exist_ok=False)

    print(f"\nExporting scenario {scenario_id}")


    # 1. CREATE COMPONENT SKIM MATRICES

    components = {
        "ivt": "ivt",
        "wait": "wat",
        "walk": "wlk",
        "boardings": "brd",
        "total_time": "tim",
        "first_wait": "fwt"
    }

    existing = {
        matrix.name.strip(): matrix
        for matrix in bank.matrices()
    }

    skim_ids = {}

    for key, suffix in components.items():

        name = f"s{scenario_id // 1000}{suffix}"
        description = f"Scenario {scenario_id} {key}"

        if name in existing:

            matrix = existing[name]

            assert matrix.description.strip() == description
            assert matrix.type == "FULL"

        else:

            matrix = bank.create_matrix(
                bank.available_matrix_identifier("FULL")
            )

            matrix.name = name
            matrix.description = description

        skim_ids[key] = matrix.id

        print(key, matrix.id, matrix.name)

    protected_ids = (
        set(REFERENCE_MATRICES.values())
        | set(load_coupled_mapping(bank).values())
        | set(matrix_ids.values())
    )

    assert not (
        set(skim_ids.values()) & protected_ids
    )

    assert len(set(skim_ids.values())) == 6


    # 2. EXTRACT TRANSIT SKIM COMPONENTS

    spec = load_specification(
        "transit_matrix_results"
    )

    spec["total_travel_time"] = (
        skim_ids["total_time"]
    )

    spec["actual_first_waiting_times"] = (
        skim_ids["first_wait"]
    )

    spec["actual_total_waiting_times"] = (
        skim_ids["wait"]
    )

    spec["by_mode_subset"]["actual_in_vehicle_times"] = (
        skim_ids["ivt"]
    )

    spec["by_mode_subset"]["actual_aux_transit_times"] = (
        skim_ids["walk"]
    )

    spec["by_mode_subset"]["avg_boardings"] = (
        skim_ids["boardings"]
    )

    tool = modeller.tool(
        "inro.emme.transit_assignment.extended.matrix_results"
    )

    tool(
        spec,
        scenario=scenario,
        class_name="coupled_transit",
        num_processors=8
    )


    # 3. READ AND EXPORT ALL MATRICES

    arrays = {}

    all_matrix_ids = {
        **matrix_ids,
        **skim_ids
    }

    for key, matrix_id in all_matrix_ids.items():

        values = bank.matrix(matrix_id).get_numpy_data(
            scenario_id=scenario_id
        ).astype(float)

        assert values.shape == (len(zones), len(zones))

        arrays[key] = values

        df = pd.DataFrame(
            values,
            index=zones,
            columns=zones
        )

        df.index.name = "origin"

        df.to_csv(output_dir / f"{key}.csv")


    # 4. VALIDATE TRANSIT IMPEDANCE

    interzonal = ~np.eye(len(zones), dtype=bool)

    calculated_impedance = (
        arrays["ivt"]
        + 2 * arrays["wait"]
        + 2 * arrays["walk"]
        + 5 * arrays["boardings"]
    )

    error = np.abs(
        calculated_impedance
        - arrays["transit_impedance"]
    )

    max_error = error[interzonal].max()

    print("Maximum impedance error:", max_error)

    assert max_error < 0.0002


    # 5. EXTRACT NETWORK RESULTS

    network = scenario.get_network()

    link_rows = []
    line_rows = []
    segment_rows = []

    for link in network.links():

        if not any(
            mode.id == "c" for mode in link.modes
        ):
            continue

        capacity = (
            link.num_lanes * link["@lacap"]
        )

        vc = np.nan

        if (
            link.volume_delay_func
            in [1,2,3,4,5,6,7,8,9,10,14,15,16,17,18]
            and capacity > 0
        ):
            vc = (
                link.auto_volume
                + link.additional_volume
            ) / capacity

        link_rows.append({
            "i": link.i_node.number,
            "j": link.j_node.number,
            "length": link.length,
            "lanes": link.num_lanes,
            "vdf": link.volume_delay_func,
            "auto_volume": link.auto_volume,
            "background_volume": link.additional_volume,
            "auto_time": link.auto_time,
            "capacity": capacity,
            "vc_ratio": vc
        })

    for line in network.transit_lines():

        line_rows.append({
            "line_id": line.id.strip(),
            "description": line.description,
            "headway": line.headway,
            "frequency": 60 / line.headway,
            "vehicle_id": line.vehicle.id
        })

        for segment in line.segments(include_hidden=True):

            segment_rows.append({
                "line_id": line.id.strip(),
                "segment_number": segment.number,
                "i": segment.i_node.number,
                "j": (
                    segment.j_node.number
                    if segment.j_node else 0
                ),
                "passenger_volume": segment.transit_volume,
                "boardings": segment.transit_boardings,
                "transit_time": segment.transit_time
            })

    links = pd.DataFrame(link_rows)
    lines = pd.DataFrame(line_rows)
    segments = pd.DataFrame(segment_rows)

    links.to_csv(
        output_dir / "auto_links.csv", index=False
    )

    lines.to_csv(
        output_dir / "transit_lines.csv", index=False
    )

    segments.to_csv(
        output_dir / "transit_segments.csv", index=False
    )


    # 6. CALCULATE PERFORMANCE INDICATORS

    auto = arrays["auto_demand"]
    transit = arrays["transit_demand"]

    auto_mask = interzonal & (auto > 0)
    transit_mask = interzonal & (transit > 0)

    def weighted_mean(values, weights, mask):

        return np.average(
            values[mask],
            weights=weights[mask]
        )

    actual_transit_time = (
        arrays["ivt"]
        + arrays["wait"]
        + arrays["walk"]
    )

    expected_transfers = (
        arrays["boardings"] - 1
    )

    summary = {
        "scenario": scenario_id,

        "auto_vehicles": auto.sum(),

        "transit_trips": transit.sum(),

        "transit_share_pct":
            100 * transit[interzonal].sum()
            / inputs["total"][interzonal].sum(),

        "mean_auto_time":
            weighted_mean(
                arrays["auto_time"], auto, auto_mask
            ),

        "mean_transit_ivt":
            weighted_mean(
                arrays["ivt"], transit, transit_mask
            ),

        "mean_transit_wait":
            weighted_mean(
                arrays["wait"], transit, transit_mask
            ),

        "mean_first_wait":
            weighted_mean(
                arrays["first_wait"],
                transit, transit_mask
            ),

        "mean_transit_walk":
            weighted_mean(
                arrays["walk"], transit, transit_mask
            ),

        "mean_transit_actual_time":
            weighted_mean(
                actual_transit_time,
                transit, transit_mask
            ),

        "mean_transit_impedance":
            weighted_mean(
                arrays["transit_impedance"],
                transit, transit_mask
            ),

        "mean_transfers":
            weighted_mean(
                expected_transfers,
                transit, transit_mask
            ),

        "total_boardings":
            segments["boardings"].sum(),

        "total_frequency":
            lines["frequency"].sum(),

        "link_VHT":
            (
                links["auto_volume"]
                * links["auto_time"] / 60
            ).sum(),

        "VKT":
            (
                links["auto_volume"]
                * links["length"]
            ).sum()
    }

    summary_df = pd.DataFrame([summary])

    summary_df.to_csv(
        output_dir / "summary.csv",
        index=False
    )

    print("\nSaved to:", output_dir)

    return summary
