#!/usr/bin/env python3
from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

CASE_MANIFEST = (
    ROOT
    / "outputs"
    / "main_analysis"
    / "05_close_reading"
    / "close_reading_case_manifest.csv"
)

PRIMARY_MANIFEST = (
    ROOT
    / "outputs"
    / "main_analysis"
    / "05_close_reading"
    / "close_reading_primary_cases.csv"
)

PAIR_SHIFTS = (
    ROOT
    / "outputs"
    / "main_analysis"
    / "04_cross_author"
    / "cross_author_pair_global_shifts.csv"
)

EXACT_MANIFEST = (
    ROOT
    / "outputs"
    / "internal_stylometry_fp1648"
    / "normalised_exact_500"
    / "combined_unit_manifest.csv"
)


CASE_SETTINGS = {
    "CORE_P002": {
        "Selection_Order": 1,
        "Priority": "Primary",
        "Case_Type": "Revised Pair",
        "Case_Label":
            "Strongest corrected revised convergence",
    },
    "CORE_P007": {
        "Selection_Order": 2,
        "Priority": "Primary",
        "Case_Type": "Revised Pair",
        "Case_Label":
            "Most consistent revised convergence",
    },
    "CORE_P001": {
        "Selection_Order": 3,
        "Priority": "Primary",
        "Case_Type": "Revised Pair",
        "Case_Label":
            "Revised counterexample",
    },
    "CORE_P005": {
        "Selection_Order": 4,
        "Priority": "Primary",
        "Case_Type": "Revised Pair",
        "Case_Label":
            "Paratext-sensitive corrected divergence",
    },
    "CORE_P006": {
        "Selection_Order": 5,
        "Priority": "Primary",
        "Case_Type": "Revised Pair",
        "Case_Label":
            "Delta-invisible revision",
    },
    "CTRL_P003": {
        "Selection_Order": 6,
        "Priority": "Primary",
        "Case_Type": "Control Pair",
        "Case_Label":
            "Fixed-window alignment limitation",
    },
    "GUT020": {
        "Selection_Order": 7,
        "Priority": "Primary",
        "Case_Type": "FP1648 Source",
        "Case_Label":
            "Comparison-author affinity FP1648 case",
    },
    "GUT002": {
        "Selection_Order": 8,
        "Priority": "Primary",
        "Case_Type": "FP1648 Source",
        "Case_Label":
            "Stable Crashaw-affinity FP1648 case",
    },
    "GUT016 | GUT019": {
        "Selection_Order": 9,
        "Priority": "Secondary",
        "Case_Type": "FP1648 Source",
        "Case_Label":
            "Stable comparison-family, unstable-author case",
    },
    "CTRL_P002": {
        "Selection_Order": 10,
        "Priority": "Secondary",
        "Case_Type": "Control Pair",
        "Case_Label":
            "Control movement closer",
    },
    "GUT004": {
        "Selection_Order": 11,
        "Priority": "Secondary",
        "Case_Type": "FP1648 Source",
        "Case_Label":
            "Mostly stable Crashaw affinity",
    },
    "GUT010": {
        "Selection_Order": 12,
        "Priority": "Secondary",
        "Case_Type": "FP1648 Source",
        "Case_Label":
            "Parameter-sensitive FP1648 case",
    },
}


def first_nonempty(
    frame: pd.DataFrame,
    column: str,
) -> object:
    if column not in frame.columns:
        return pd.NA

    values = (
        frame[column]
        .dropna()
        .astype(str)
        .str.strip()
    )

    values = values[
        ~values.isin([
            "",
            "nan",
            "<NA>",
        ])
    ]

    if values.empty:
        return pd.NA

    return values.iloc[0]


def pair_metadata(
    exact: pd.DataFrame,
    case_id: str,
) -> tuple[object, object]:
    rows = exact[
        exact["Unit_Pair_ID"]
        .astype(str)
        .eq(case_id)
    ].copy()

    if rows.empty:
        raise ValueError(
            f"No Exact-500 metadata found "
            f"for {case_id}."
        )

    return (
        first_nonempty(
            rows,
            "Source_Poem_IDs",
        ),
        first_nonempty(
            rows,
            "Source_Titles",
        ),
    )


def pair_shift_values(
    shifts: pd.DataFrame,
    case_id: str,
) -> tuple[float, int]:
    rows = shifts[
        shifts["Unit_Pair_ID"]
        .astype(str)
        .eq(case_id)
    ]

    if len(rows) != 1:
        raise ValueError(
            f"Expected one shift row for "
            f"{case_id}; found {len(rows)}."
        )

    row = rows.iloc[0]

    return (
        float(
            row[
                "Mean_Closeness_Advantage"
            ]
        ),
        int(
            row[
                "Authors_Moved_Closer"
            ]
        ),
    )


def main() -> None:
    for path in [
        CASE_MANIFEST,
        PAIR_SHIFTS,
        EXACT_MANIFEST,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    manifest = pd.read_csv(
        CASE_MANIFEST,
        encoding="utf-8-sig",
        low_memory=False,
    )

    shifts = pd.read_csv(
        PAIR_SHIFTS,
        encoding="utf-8-sig",
        low_memory=False,
    )

    exact = pd.read_csv(
        EXACT_MANIFEST,
        encoding="utf-8-sig",
        low_memory=False,
    )

    required_columns = {
        "Selection_Order",
        "Priority",
        "Case_Type",
        "Case_ID",
        "Case_Label",
        "Source_Poem_IDs",
        "Source_Titles",
        "Mean_Closeness_Advantage",
        "Authors_Moved_Closer",
    }

    missing = sorted(
        required_columns
        - set(manifest.columns)
    )

    if missing:
        raise ValueError(
            "Case manifest missing columns: "
            + ", ".join(missing)
        )

    # Add CORE_P007 using CORE_P002 as a
    # structurally compatible revised-pair template.
    if not (
        manifest["Case_ID"]
        .astype(str)
        .eq("CORE_P007")
        .any()
    ):
        template_rows = manifest[
            manifest["Case_ID"]
            .astype(str)
            .eq("CORE_P002")
        ]

        if len(template_rows) != 1:
            raise ValueError(
                "CORE_P002 template row is "
                "missing or duplicated."
            )

        new_row = (
            template_rows.iloc[0]
            .copy()
        )

        # Replace path-like or identifier-like
        # CORE_P002 strings where present.
        for column in manifest.columns:
            value = new_row[column]

            if isinstance(value, str):
                new_row[column] = (
                    value.replace(
                        "CORE_P002",
                        "CORE_P007",
                    )
                )

        new_row["Case_ID"] = "CORE_P007"

        manifest = pd.concat(
            [
                manifest,
                pd.DataFrame([new_row]),
            ],
            ignore_index=True,
        )

    # Keep exactly the cases in the corrected
    # analytical plan.
    manifest = manifest[
        manifest["Case_ID"]
        .astype(str)
        .isin(CASE_SETTINGS)
    ].copy()

    found = set(
        manifest["Case_ID"]
        .astype(str)
    )

    missing_cases = sorted(
        set(CASE_SETTINGS)
        - found
    )

    if missing_cases:
        raise ValueError(
            "Corrected cases missing: "
            + ", ".join(missing_cases)
        )

    if manifest["Case_ID"].duplicated().any():
        duplicates = (
            manifest.loc[
                manifest[
                    "Case_ID"
                ].duplicated(
                    keep=False
                ),
                "Case_ID",
            ]
            .astype(str)
            .tolist()
        )

        raise ValueError(
            "Duplicate cases: "
            + ", ".join(duplicates)
        )

    pair_cases = {
        "CORE_P002",
        "CORE_P007",
        "CORE_P001",
        "CORE_P005",
        "CORE_P006",
        "CTRL_P003",
        "CTRL_P002",
    }

    for index, row in manifest.iterrows():
        case_id = str(
            row["Case_ID"]
        )

        settings = (
            CASE_SETTINGS[case_id]
        )

        for column, value in (
            settings.items()
        ):
            manifest.at[
                index,
                column,
            ] = value

        if case_id in pair_cases:
            (
                source_ids,
                source_titles,
            ) = pair_metadata(
                exact,
                case_id,
            )

            (
                mean_advantage,
                authors_closer,
            ) = pair_shift_values(
                shifts,
                case_id,
            )

            manifest.at[
                index,
                "Source_Poem_IDs",
            ] = source_ids

            manifest.at[
                index,
                "Source_Titles",
            ] = source_titles

            manifest.at[
                index,
                "Mean_Closeness_Advantage",
            ] = mean_advantage

            manifest.at[
                index,
                "Authors_Moved_Closer",
            ] = authors_closer

            for column in [
                "Crashaw_Nearest_Count",
                "Comparison_Author_Nearest_Count",
                "Modal_Nearest_Family",
                "Modal_Nearest_Group",
            ]:
                if column in manifest.columns:
                    manifest.at[
                        index,
                        column,
                    ] = pd.NA

    manifest["Selection_Order"] = (
        pd.to_numeric(
            manifest[
                "Selection_Order"
            ],
            errors="raise",
        )
        .astype(int)
    )

    manifest = (
        manifest
        .sort_values(
            "Selection_Order"
        )
        .reset_index(drop=True)
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    backup = (
        CASE_MANIFEST.parent
        / (
            CASE_MANIFEST.stem
            + "_before_corrected_selection_"
            + timestamp
            + CASE_MANIFEST.suffix
        )
    )

    shutil.copy2(
        CASE_MANIFEST,
        backup,
    )

    if PRIMARY_MANIFEST.exists():
        primary_backup = (
            PRIMARY_MANIFEST.parent
            / (
                PRIMARY_MANIFEST.stem
                + "_before_corrected_selection_"
                + timestamp
                + PRIMARY_MANIFEST.suffix
            )
        )

        shutil.copy2(
            PRIMARY_MANIFEST,
            primary_backup,
        )

    manifest.to_csv(
        CASE_MANIFEST,
        index=False,
        encoding="utf-8-sig",
    )

    primary = manifest[
        manifest["Priority"]
        .astype(str)
        .eq("Primary")
    ].copy()

    primary.to_csv(
        PRIMARY_MANIFEST,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        "Corrected case manifest:"
    )

    print(
        manifest.to_string(
            index=False
        )
    )

    print(
        "\nCases:",
        len(manifest),
    )

    print(
        "Primary:",
        len(primary),
    )

    print(
        "Secondary:",
        int(
            manifest["Priority"]
            .astype(str)
            .eq("Secondary")
            .sum()
        ),
    )

    print("\nOutput:")
    print(CASE_MANIFEST)
    print(PRIMARY_MANIFEST)
    print("\nBackup:")
    print(backup)


if __name__ == "__main__":
    main()
