"""Screen Winnipeg route groups by baseline boardings."""

import pandas as pd

from emme_project import CANDIDATE_FILE, COUPLED_DETAIL


def main():
    lines = pd.read_csv(
        COUPLED_DETAIL / "transit_lines.csv",
        dtype={"line_id": str}
    )

    segments = pd.read_csv(
        COUPLED_DETAIL / "transit_segments.csv",
        dtype={"line_id": str}
    )

    lines["line_id"] = lines["line_id"].str.strip()
    segments["line_id"] = segments["line_id"].str.strip()

    assert lines["line_id"].is_unique

    assert segments["line_id"].isin(
        lines["line_id"]
    ).all()


    # 2. Calculate performance of each directional line

    line_performance = (
        segments.groupby("line_id")
        .agg(
            total_boardings=("boardings", "sum"),
            max_passenger_load=("passenger_volume", "max")
        )
        .reset_index()
    )

    lines = lines.merge(
        line_performance,
        on="line_id",
        how="left",
        validate="one_to_one"
    )


    # 3. Identify candidate route groups
    # Numeric prefix is a provisional route identifier

    lines["route_id"] = (
        lines["line_id"].str.extract(r"^(\d+)")[0]
    )

    unmatched = lines[lines["route_id"].isna()]

    if not unmatched.empty:

        raise RuntimeError("Route grouping requires review.")


    # 4. Aggregate directional lines into route groups

    route_rows = []

    for route_id, group in lines.groupby("route_id"):

        route_rows.append({
            "route_id": route_id,
            "number_of_lines": len(group),
            "line_ids": ", ".join(group["line_id"]),
            "descriptions": " | ".join(
                group["description"].astype(str)
            ),
            "total_boardings":
                group["total_boardings"].sum(),
            "max_passenger_load":
                group["max_passenger_load"].max(),
            "total_frequency":
                group["frequency"].sum()
        })

    routes = pd.DataFrame(route_rows)

    routes = routes.sort_values(
        "total_boardings",
        ascending=False
    ).reset_index(drop=True)

    routes["rank"] = routes.index + 1

    routes["boarding_share_pct"] = (
        100 * routes["total_boardings"]
        / routes["total_boardings"].sum()
    )

    CANDIDATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    candidates = routes.head(5)
    candidates.to_csv(CANDIDATE_FILE, index=False, mode="x")
    print(candidates[["rank", "route_id", "line_ids", "total_boardings"]].to_string(index=False))


if __name__ == "__main__":
    main()
