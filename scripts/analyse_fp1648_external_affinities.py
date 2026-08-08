#!/usr/bin/env python3
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

RESULT_DIR = (
    ROOT
    / "outputs"
    / "cross_author_stylometry"
    / "normalised_exact_500"
    / "mfw_100"
    / "culling_50_0"
)

UNIT_GROUP_PATH = (
    RESULT_DIR
    / "unit_to_group_delta.csv"
)

MANIFEST_PATH = (
    ROOT
    / "outputs"
    / "cross_author_stylometry"
    / "normalised_exact_500"
    / "cross_author_exact_500_manifest.csv"
)

OUTPUT_DIR = (
    ROOT
    / "outputs"
    / "main_analysis"
    / "04_cross_author"
)

UNIT_NEAREST_OUTPUT = (
    OUTPUT_DIR
    / "fp1648_external_nearest_groups_unit_level.csv"
)

SOURCE_NEAREST_OUTPUT = (
    OUTPUT_DIR
    / "fp1648_external_nearest_groups_source_balanced.csv"
)

DISTANCE_SUMMARY_OUTPUT = (
    OUTPUT_DIR
    / "fp1648_external_group_distance_summary.csv"
)

FAMILY_COMPARISON_OUTPUT = (
    OUTPUT_DIR
    / "fp1648_crashaw_vs_comparison_family_distances.csv"
)

FAMILY_SUMMARY_OUTPUT = (
    OUTPUT_DIR
    / "fp1648_external_family_summary.csv"
)

FP_GROUP = "CRA_FP1648_EXACT500"


def canonical_source(value: object) -> str:
    text = "" if pd.isna(value) else str(value)

    parts = [
        part.strip()
        for part in re.split(
            r"\s*[|;,]\s*",
            text,
        )
        if part.strip()
    ]

    return " | ".join(
        sorted(set(parts))
    )


def target_family(group: str) -> str:
    group = str(group).strip()

    if group.startswith("COMP_"):
        return "Comparison Author"

    if group.startswith("CRA_"):
        return "Crashaw"

    return "Other"


def main() -> None:
    for path in [
        UNIT_GROUP_PATH,
        MANIFEST_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    distances = pd.read_csv(
        UNIT_GROUP_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    manifest = pd.read_csv(
        MANIFEST_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    required_distance_columns = {
        "Unit_ID",
        "Source_Group",
        "Target_Group",
        "Mean_Delta_To_Group",
        "Median_Delta_To_Group",
    }

    missing_distance_columns = (
        required_distance_columns
        - set(distances.columns)
    )

    if missing_distance_columns:
        raise ValueError(
            "Distance table missing columns: "
            + ", ".join(
                sorted(
                    missing_distance_columns
                )
            )
        )

    required_manifest_columns = {
        "Unit_ID",
        "Detailed_Group",
        "Analytical_Role",
        "Author_ID",
        "Author_Name",
        "Source_Poem_IDs",
    }

    missing_manifest_columns = (
        required_manifest_columns
        - set(manifest.columns)
    )

    if missing_manifest_columns:
        raise ValueError(
            "Manifest missing columns: "
            + ", ".join(
                sorted(
                    missing_manifest_columns
                )
            )
        )

    fp = manifest[
        manifest["Analytical_Role"]
        .eq("1648 First Publication")
    ].copy()

    if len(fp) != 17:
        raise ValueError(
            f"Expected 17 FP1648 units, "
            f"found {len(fp)}."
        )

    fp_metadata_columns = [
        "Unit_ID",
        "Source_Poem_IDs",
    ]

    for optional in [
        "Source_Titles",
        "Parent_Unit_ID",
        "Parent_Token_Count",
        "Exact500_Status",
        "Truncation_Applied",
    ]:
        if optional in fp.columns:
            fp_metadata_columns.append(
                optional
            )

    fp_metadata = fp[
        fp_metadata_columns
    ].copy()

    fp_metadata[
        "Source_Cluster_ID"
    ] = (
        fp_metadata[
            "Source_Poem_IDs"
        ]
        .apply(canonical_source)
    )

    source_cluster_count = (
        fp_metadata[
            "Source_Cluster_ID"
        ]
        .nunique()
    )

    if source_cluster_count != 10:
        raise ValueError(
            f"Expected 10 FP1648 source clusters, "
            f"found {source_cluster_count}."
        )

    target_metadata = (
        manifest.groupby(
            "Detailed_Group",
            as_index=False,
        )
        .agg(
            Target_Author_ID=(
                "Author_ID",
                "first",
            ),
            Target_Author_Name=(
                "Author_Name",
                "first",
            ),
            Target_Analytical_Role=(
                "Analytical_Role",
                "first",
            ),
        )
        .rename(
            columns={
                "Detailed_Group":
                    "Target_Group",
            }
        )
    )

    work = distances[
        distances["Source_Group"]
        .eq(FP_GROUP)
    ].copy()

    if len(work) != 17 * 13:
        raise ValueError(
            "Expected 221 FP1648 unit-to-group rows, "
            f"found {len(work)}."
        )

    # Remove the FP1648 group's distance to itself.
    work = work[
        ~work["Target_Group"]
        .eq(FP_GROUP)
    ].copy()

    if len(work) != 17 * 12:
        raise ValueError(
            "Expected 204 external unit-to-group rows, "
            f"found {len(work)}."
        )

    work = work.merge(
        fp_metadata,
        on="Unit_ID",
        how="left",
        validate="many_to_one",
    )

    work = work.merge(
        target_metadata,
        on="Target_Group",
        how="left",
        validate="many_to_one",
    )

    work["Target_Family"] = (
        work["Target_Group"]
        .apply(target_family)
    )

    invalid_families = work[
        ~work["Target_Family"]
        .isin(
            [
                "Crashaw",
                "Comparison Author",
            ]
        )
    ]

    if not invalid_families.empty:
        raise ValueError(
            "Unexpected target groups:\n"
            + invalid_families[
                [
                    "Target_Group",
                    "Target_Family",
                ]
            ]
            .drop_duplicates()
            .to_string(index=False)
        )

    # -------------------------------------------------
    # Unit-level nearest external group
    # -------------------------------------------------
    unit_nearest = (
        work.sort_values(
            [
                "Unit_ID",
                "Mean_Delta_To_Group",
                "Target_Group",
            ],
            kind="stable",
        )
        .groupby(
            "Unit_ID",
            as_index=False,
        )
        .first()
    )

    unit_nearest = unit_nearest.rename(
        columns={
            "Target_Group":
                "Nearest_External_Group",
            "Target_Family":
                "Nearest_External_Family",
            "Target_Author_ID":
                "Nearest_External_Author_ID",
            "Target_Author_Name":
                "Nearest_External_Author_Name",
            "Target_Analytical_Role":
                "Nearest_External_Analytical_Role",
            "Mean_Delta_To_Group":
                "Nearest_External_Mean_Delta",
            "Median_Delta_To_Group":
                "Nearest_External_Median_Delta",
        }
    )

    if len(unit_nearest) != 17:
        raise ValueError(
            f"Expected 17 unit-level nearest rows, "
            f"found {len(unit_nearest)}."
        )

    # -------------------------------------------------
    # Source-balanced nearest external group
    # -------------------------------------------------
    source_distances = (
        work.groupby(
            [
                "Source_Cluster_ID",
                "Target_Group",
                "Target_Family",
                "Target_Author_ID",
                "Target_Author_Name",
                "Target_Analytical_Role",
            ],
            as_index=False,
        )
        .agg(
            Source_Mean_Delta=(
                "Mean_Delta_To_Group",
                "mean",
            ),
            Source_Median_Delta=(
                "Mean_Delta_To_Group",
                "median",
            ),
            FP_Unit_Count=(
                "Unit_ID",
                "nunique",
            ),
        )
    )

    if len(source_distances) != 10 * 12:
        raise ValueError(
            "Expected 120 source-balanced "
            f"source-to-group rows, found "
            f"{len(source_distances)}."
        )

    source_nearest = (
        source_distances.sort_values(
            [
                "Source_Cluster_ID",
                "Source_Mean_Delta",
                "Target_Group",
            ],
            kind="stable",
        )
        .groupby(
            "Source_Cluster_ID",
            as_index=False,
        )
        .first()
    )

    source_nearest = source_nearest.rename(
        columns={
            "Target_Group":
                "Nearest_External_Group",
            "Target_Family":
                "Nearest_External_Family",
            "Target_Author_ID":
                "Nearest_External_Author_ID",
            "Target_Author_Name":
                "Nearest_External_Author_Name",
            "Target_Analytical_Role":
                "Nearest_External_Analytical_Role",
            "Source_Mean_Delta":
                "Nearest_External_Mean_Delta",
            "Source_Median_Delta":
                "Nearest_External_Median_Delta",
        }
    )

    if len(source_nearest) != 10:
        raise ValueError(
            f"Expected 10 source-level nearest rows, "
            f"found {len(source_nearest)}."
        )

    # -------------------------------------------------
    # Distance summary for every external group
    # -------------------------------------------------
    unit_distance_summary = (
        work.groupby(
            [
                "Target_Group",
                "Target_Family",
                "Target_Author_ID",
                "Target_Author_Name",
                "Target_Analytical_Role",
            ],
            as_index=False,
        )
        .agg(
            Unit_Level_Mean_Delta=(
                "Mean_Delta_To_Group",
                "mean",
            ),
            Unit_Level_Median_Delta=(
                "Mean_Delta_To_Group",
                "median",
            ),
            FP_Unit_Count=(
                "Unit_ID",
                "nunique",
            ),
        )
    )

    source_distance_summary = (
        source_distances.groupby(
            [
                "Target_Group",
                "Target_Family",
                "Target_Author_ID",
                "Target_Author_Name",
                "Target_Analytical_Role",
            ],
            as_index=False,
        )
        .agg(
            Source_Balanced_Mean_Delta=(
                "Source_Mean_Delta",
                "mean",
            ),
            Source_Balanced_Median_Delta=(
                "Source_Mean_Delta",
                "median",
            ),
            Source_Cluster_Count=(
                "Source_Cluster_ID",
                "nunique",
            ),
        )
    )

    distance_summary = (
        unit_distance_summary.merge(
            source_distance_summary,
            on=[
                "Target_Group",
                "Target_Family",
                "Target_Author_ID",
                "Target_Author_Name",
                "Target_Analytical_Role",
            ],
            how="outer",
            validate="one_to_one",
        )
        .sort_values(
            [
                "Source_Balanced_Mean_Delta",
                "Unit_Level_Mean_Delta",
            ]
        )
    )

    # -------------------------------------------------
    # Best Crashaw group versus best comparison group
    # for each FP1648 unit
    # -------------------------------------------------
    family_minimums = (
        work.groupby(
            [
                "Unit_ID",
                "Source_Cluster_ID",
                "Target_Family",
            ],
            as_index=False,
        )
        .agg(
            Minimum_Family_Group_Delta=(
                "Mean_Delta_To_Group",
                "min",
            )
        )
    )

    family_wide = (
        family_minimums.pivot(
            index=[
                "Unit_ID",
                "Source_Cluster_ID",
            ],
            columns="Target_Family",
            values="Minimum_Family_Group_Delta",
        )
        .reset_index()
    )

    family_wide.columns.name = None

    required_family_columns = {
        "Crashaw",
        "Comparison Author",
    }

    missing_family_columns = (
        required_family_columns
        - set(family_wide.columns)
    )

    if missing_family_columns:
        raise ValueError(
            "Missing family-distance columns: "
            + ", ".join(
                sorted(
                    missing_family_columns
                )
            )
        )

    family_wide[
        "Comparison_Minus_Crashaw_Distance"
    ] = (
        family_wide[
            "Comparison Author"
        ]
        - family_wide["Crashaw"]
    )

    family_wide[
        "Closer_External_Family"
    ] = family_wide.apply(
        lambda row:
            (
                "Crashaw"
                if row[
                    "Comparison_Minus_Crashaw_Distance"
                ] > 0
                else (
                    "Comparison Author"
                    if row[
                        "Comparison_Minus_Crashaw_Distance"
                    ] < 0
                    else "Tie"
                )
            ),
        axis=1,
    )

    family_summary_records = []

    for level, frame, family_column in [
        (
            "Unit level",
            unit_nearest,
            "Nearest_External_Family",
        ),
        (
            "Source balanced",
            source_nearest,
            "Nearest_External_Family",
        ),
    ]:
        counts = (
            frame[family_column]
            .value_counts()
        )

        total = len(frame)

        for family in [
            "Crashaw",
            "Comparison Author",
        ]:
            count = int(
                counts.get(
                    family,
                    0,
                )
            )

            family_summary_records.append(
                {
                    "Analysis_Level": level,
                    "Nearest_External_Family":
                        family,
                    "Count": count,
                    "Total": total,
                    "Rate": (
                        count / total
                        if total
                        else float("nan")
                    ),
                }
            )

    family_summary = pd.DataFrame(
        family_summary_records
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    unit_nearest.to_csv(
        UNIT_NEAREST_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    source_nearest.to_csv(
        SOURCE_NEAREST_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    distance_summary.to_csv(
        DISTANCE_SUMMARY_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    family_wide.to_csv(
        FAMILY_COMPARISON_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    family_summary.to_csv(
        FAMILY_SUMMARY_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        "\nFP1648 UNIT-LEVEL "
        "EXTERNAL NEAREST GROUPS"
    )
    print("=" * 160)

    print(
        unit_nearest[
            [
                "Unit_ID",
                "Source_Cluster_ID",
                "Nearest_External_Group",
                "Nearest_External_Family",
                "Nearest_External_Author_ID",
                "Nearest_External_Mean_Delta",
            ]
        ].to_string(index=False)
    )

    print(
        "\nUNIT-LEVEL NEAREST "
        "FAMILY COUNTS"
    )
    print("=" * 160)

    print(
        unit_nearest[
            "Nearest_External_Family"
        ]
        .value_counts()
        .to_string()
    )

    print(
        "\nSOURCE-BALANCED EXTERNAL "
        "NEAREST GROUPS"
    )
    print("=" * 160)

    print(
        source_nearest[
            [
                "Source_Cluster_ID",
                "FP_Unit_Count",
                "Nearest_External_Group",
                "Nearest_External_Family",
                "Nearest_External_Author_ID",
                "Nearest_External_Mean_Delta",
            ]
        ].to_string(index=False)
    )

    print(
        "\nSOURCE-BALANCED NEAREST "
        "FAMILY COUNTS"
    )
    print("=" * 160)

    print(
        source_nearest[
            "Nearest_External_Family"
        ]
        .value_counts()
        .to_string()
    )

    print(
        "\nEXTERNAL GROUP "
        "DISTANCE SUMMARY"
    )
    print("=" * 160)

    print(
        distance_summary.to_string(
            index=False
        )
    )

    print(
        "\nBEST CRASHAW VERSUS BEST "
        "COMPARISON-AUTHOR GROUP"
    )
    print("=" * 160)

    print(
        family_wide.to_string(
            index=False
        )
    )

    print("\nFAMILY SUMMARY")
    print("=" * 160)

    print(
        family_summary.to_string(
            index=False
        )
    )

    print("\nOutputs:")
    print(UNIT_NEAREST_OUTPUT)
    print(SOURCE_NEAREST_OUTPUT)
    print(DISTANCE_SUMMARY_OUTPUT)
    print(FAMILY_COMPARISON_OUTPUT)
    print(FAMILY_SUMMARY_OUTPUT)


if __name__ == "__main__":
    main()
