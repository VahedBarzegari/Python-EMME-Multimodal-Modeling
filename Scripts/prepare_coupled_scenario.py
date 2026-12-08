"""Copy a reference scenario and allocate independent coupled-model matrices."""

import json

import numpy as np

from emme_project import (
    COUPLED_ID,
    COUPLED_MAPPING,
    COUPLED_MATRIX_NAMES,
    REFERENCE_ID,
    REFERENCE_MATRICES,
    connect_to_emme,
)


def main():
    _, bank = connect_to_emme()
    reference = bank.scenario(REFERENCE_ID)
    if reference is None:
        raise RuntimeError("The reference scenario must exist in the active bank.")
    if bank.scenario(COUPLED_ID) is not None or COUPLED_MAPPING.exists():
        raise RuntimeError("The coupled scenario or its matrix mapping already exists.")
    existing_names = {matrix.name.strip() for matrix in bank.matrices()}
    if existing_names & set(COUPLED_MATRIX_NAMES.values()):
        raise RuntimeError("The bank already contains coupled-model matrix names.")

    initial = {}
    for key, matrix_id in REFERENCE_MATRICES.items():
        matrix = bank.matrix(matrix_id)
        if matrix is None or matrix.type != "FULL":
            raise ValueError(f"Reference {key} must be a full OD matrix.")
        initial[key] = matrix.get_numpy_data(scenario_id=REFERENCE_ID)

    scenario = bank.copy_scenario(REFERENCE_ID, COUPLED_ID)
    assert list(reference.zone_numbers) == list(scenario.zone_numbers)
    scenario.title = "Coupled Model"
    scenario.has_traffic_results = False
    scenario.has_transit_results = False

    mapping = {}
    for key, name in COUPLED_MATRIX_NAMES.items():
        matrix = bank.create_matrix(bank.available_matrix_identifier("FULL"))
        matrix.name = name
        matrix.description = "Coupled " + key.replace("_", " ")
        matrix.set_numpy_data(initial[key], scenario_id=COUPLED_ID)
        assert np.allclose(matrix.get_numpy_data(scenario_id=COUPLED_ID), initial[key])
        mapping[key] = matrix.id

    COUPLED_MAPPING.parent.mkdir(parents=True, exist_ok=True)
    with COUPLED_MAPPING.open("x", encoding="utf-8") as stream:
        json.dump(mapping, stream, indent=2)
    print("Working matrices:", mapping)


if __name__ == "__main__":
    main()
