"""Local project paths and EMME bank bindings for the Winnipeg workflow."""

import json
from os import environ
from pathlib import Path

PROJECT_DIR = Path(
    environ.get("PYTHON_EMME_PROJECT_DIR", Path(__file__).resolve().parents[1])
).expanduser().resolve()

RESULTS_DIR = PROJECT_DIR / "Results"
COUPLED_DIR = RESULTS_DIR / "Coupled_Model"
COUPLED_DETAIL = COUPLED_DIR / "Detailed"
COUPLED_MAPPING = COUPLED_DIR / "matrix_ids.json"
TARGET_DIR = RESULTS_DIR / "Targeted_Frequency_Policy"
CANDIDATE_FILE = TARGET_DIR / "candidate_routes.csv"

REFERENCE_ID = 1000
COUPLED_ID = 3000
POLICY_ID = 8000

REFERENCE_MATRICES = {
    "auto_demand": "mf1",
    "transit_demand": "mf2",
    "auto_time": "mf21",
    "transit_impedance": "mf22",
}
COUPLED_MATRIX_NAMES = {
    "auto_demand": "cpaud",
    "transit_demand": "cptrd",
    "auto_time": "cpatim",
    "transit_impedance": "cptrim",
}


def connect_to_emme():
    """Connect to a running local Desktop through its compatible Python API."""
    import inro.emme.desktop.app as app
    import inro.modeller as modeller_api

    port = int(environ.get("EMME_DESKTOP_PORT", "4242"))
    modeller = modeller_api.Modeller(app.connect(host="127.0.0.1", port=port))
    return modeller, modeller.emmebank


def matrix_values(bank, scenario_id, matrix_id):
    return bank.matrix(matrix_id).get_numpy_data(scenario_id=scenario_id).astype(float)


def headways(scenario):
    return {
        line.id.strip(): line.headway
        for line in scenario.get_network().transit_lines()
    }


def load_coupled_mapping(bank):
    with COUPLED_MAPPING.open(encoding="utf-8") as stream:
        mapping = json.load(stream)
    if (mapping.keys() != COUPLED_MATRIX_NAMES.keys()
            or len(set(mapping.values())) != len(mapping)
            or set(mapping.values()) & set(REFERENCE_MATRICES.values())):
        raise ValueError("Invalid working matrix mapping.")
    for key, matrix_id in mapping.items():
        matrix = bank.matrix(matrix_id)
        if (matrix is None or matrix.type != "FULL"
                or matrix.name.strip() != COUPLED_MATRIX_NAMES[key]):
            raise ValueError(f"Working matrix {key} does not match the active bank.")
    return mapping
