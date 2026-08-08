#!/usr/bin/env python3
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DELTA_PATH = (
    ROOT
    / "outputs"
    / "main_analysis"
    / "02_stylometry"
    / "delta_500_primary_pair_distances.csv"
)

UNIT_MANIFEST_PATH = (
    ROOT
    / "outputs"
    / "internal_stylometry_fp1648"
    / "normalised_500"
    / "combined_unit_manifest.csv"
)

OUTPUT_DIR = (
    ROOT
    / "outputs"
    / "main_analysis"
    / "00_qa"
)

AUDIT_PATH = (
    OUTPUT_DIR
    / "delta_500_unit_composition_audit.csv"
)

OVERLAP_PATH = (
    OUTPUT_DIR
    / "delta_500_source_poem_overlap.csv"
)


def clean(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def is_yes(value: Any) -> bool:
    return clean(value).casefold() in {
        "yes",
        "y",
        "true",
        "1",
    }


def split_poem_ids(value: Any) -> list[str]:
    return [
        item.strip()
        for item in re.split(
            r"\s*[|;,]\s*",
            clean(value),
        )
        if item.strip()
    ]


def join_unique(values: pd.Series) -> str:
    unique = []

    for value in values:
        text = clean(value)

        if text and text not in unique:
            unique.append(text)

    return " | ".join(unique)


def main() -> None:
    for path in [
        DELTA_PATH,
        UNIT_MANIFEST_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file missing: {path}"
            )

    delta = pd.read_csv(
        DELTA_PATH,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
    )

    units = pd.read_csv(
        UNIT_MANIFEST_PATH,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
    )

    required_unit_columns = {
        "Unit_Pair_ID",
        "Unit_ID",
        "Analytical_Role",
        "Version",
        "Unit_Type",
        "Source_Poem_IDs",
        "Source_Titles",
        "Token_Count",
        "Include_Delta",
        "Output_File",
    }

    missing = (
        required_unit_columns
        - set(units.columns)
    )

    if missing:
        raise ValueError(
            "Combined unit manifest is missing columns: "
            + ", ".join(sorted(missing))
        )

    selected_ids = set(
        delta["Unit_Pair_ID"]
        .astype(str)
        .str.strip()
    )

    selected = units[
        units["Unit_Pair_ID"].isin(
            selected_ids
        )
        & units["Include_Delta"].apply(
            is_yes
        )
    ].copy()

    selected["Token_Count"] = pd.to_numeric(
        selected["Token_Count"],
        errors="coerce",
    )

    if selected["Token_Count"].isna().any():
        raise ValueError(
            "Selected unit manifest contains "
            "non-numeric token counts."
        )

    row_counts = (
        selected.groupby("Unit_Pair_ID")
        .size()
    )

    invalid_counts = row_counts[
        row_counts != 2
    ]

    if not invalid_counts.empty:
        raise ValueError(
            "Each pair should contain two versions:\n"
            + invalid_counts.to_string()
        )

    if not (
        selected["Token_Count"] == 500
    ).all():
        problems = selected[
            selected["Token_Count"] != 500
        ]

        raise ValueError(
            "Some primary units do not contain "
            "exactly 500 tokens:\n"
            + problems[
                [
                    "Unit_Pair_ID",
                    "Unit_ID",
                    "Token_Count",
                ]
            ].to_string(index=False)
        )

    version_counts = (
        selected.groupby("Unit_Pair_ID")
        ["Version"]
        .nunique()
    )

    invalid_versions = version_counts[
        version_counts != 2
    ]

    if not invalid_versions.empty:
        raise ValueError(
            "Some pairs do not contain two "
            "distinct version labels:\n"
            + invalid_versions.to_string()
        )

    aggregated = (
        selected.groupby(
            "Unit_Pair_ID",
            as_index=False,
        )
        .agg(
            Version_Count=(
                "Version",
                "nunique",
            ),
            Versions=(
                "Version",
                join_unique,
            ),
            Unit_Type=(
                "Unit_Type",
                join_unique,
            ),
            Source_Poem_IDs=(
                "Source_Poem_IDs",
                join_unique,
            ),
            Source_Titles=(
                "Source_Titles",
                join_unique,
            ),
            Source_ID_Patterns=(
                "Source_Poem_IDs",
                "nunique",
            ),
            Minimum_Tokens=(
                "Token_Count",
                "min",
            ),
            Maximum_Tokens=(
                "Token_Count",
                "max",
            ),
            Unit_Files=(
                "Output_File",
                join_unique,
            ),
        )
    )

    aggregated[
        "Source_IDs_Consistent_Across_Versions"
    ] = (
        aggregated["Source_ID_Patterns"]
        == 1
    )

    aggregated = aggregated.merge(
        delta[
            [
                "Unit_Pair_ID",
                "Analysis_Group",
                "Analytical_Role",
                "Matched_Pair_Delta",
            ]
        ],
        on="Unit_Pair_ID",
        how="left",
        validate="one_to_one",
    )

    overlap_records = []
    poem_to_pairs: dict[str, set[str]] = {}

    for _, row in aggregated.iterrows():
        pair_id = clean(
            row["Unit_Pair_ID"]
        )

        for poem_id in split_poem_ids(
            row["Source_Poem_IDs"]
        ):
            poem_to_pairs.setdefault(
                poem_id,
                set(),
            ).add(pair_id)

    for poem_id, pair_ids in sorted(
        poem_to_pairs.items()
    ):
        overlap_records.append(
            {
                "Source_Poem_ID": poem_id,
                "Unit_Pair_Count":
                    len(pair_ids),
                "Unit_Pair_IDs":
                    " | ".join(
                        sorted(pair_ids)
                    ),
                "Appears_In_Multiple_Pairs":
                    len(pair_ids) > 1,
            }
        )

    overlap = pd.DataFrame(
        overlap_records
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    aggregated.to_csv(
        AUDIT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    overlap.to_csv(
        OVERLAP_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n500-TOKEN UNIT COMPOSITION")
    print("=" * 120)

    print(
        aggregated[
            [
                "Unit_Pair_ID",
                "Analysis_Group",
                "Unit_Type",
                "Source_Poem_IDs",
                "Version_Count",
                "Minimum_Tokens",
                "Maximum_Tokens",
                "Matched_Pair_Delta",
                "Source_IDs_Consistent_Across_Versions",
            ]
        ].to_string(index=False)
    )

    print("\nUNIT TYPE COUNTS")
    print("=" * 120)
    print(
        aggregated["Unit_Type"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nSOURCE-POEM OVERLAP")
    print("=" * 120)

    duplicated = overlap[
        overlap[
            "Appears_In_Multiple_Pairs"
        ]
    ]

    if duplicated.empty:
        print(
            "No source poem appears in multiple "
            "paired analysis units."
        )
    else:
        print(
            duplicated.to_string(index=False)
        )

    print(f"\nAudit:\n{AUDIT_PATH}")
    print(f"\nOverlap:\n{OVERLAP_PATH}")
    print("\nDELTA UNIT COMPOSITION AUDIT COMPLETE")


if __name__ == "__main__":
    main()
