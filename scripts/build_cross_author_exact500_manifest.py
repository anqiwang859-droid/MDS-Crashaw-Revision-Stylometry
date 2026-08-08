#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "scripts"),
)

from run_internal_stylometry import read_tokens


PAIRED_MANIFEST = (
    ROOT
    / "outputs"
    / "internal_stylometry_fp1648"
    / "normalised_exact_500"
    / "combined_unit_manifest.csv"
)

FP1648_MANIFEST = (
    ROOT
    / "outputs"
    / "internal_stylometry_fp1648"
    / "normalised_exact_500"
    / "fp1648_exact_500_manifest.csv"
)

COMPARISON_MANIFEST = (
    ROOT
    / "outputs"
    / "comparison_author_processing"
    / "comparison_author_500_manifest_8authors.csv"
)

OUTPUT_MANIFEST = (
    ROOT
    / "outputs"
    / "cross_author_stylometry"
    / "normalised_exact_500"
    / "cross_author_exact_500_manifest.csv"
)

SUMMARY_OUTPUT = (
    ROOT
    / "outputs"
    / "cross_author_stylometry"
    / "normalised_exact_500"
    / "cross_author_exact_500_manifest_summary.csv"
)


STANDARD_COLUMNS = [
    "Unit_Pair_ID",
    "Unit_ID",
    "Analytical_Role",
    "Version",
    "Author_ID",
    "Author_Name",
    "Work_ID",
    "Detailed_Group",
    "Token_Count",
    "Target_Tokens",
    "Output_File",
    "Is_Paired",
    "Include_PCA",
    "Include_Delta",
    "Notes",
]


def resolve_path(value: object) -> Path:
    path = Path(str(value).strip()).expanduser()

    if not path.is_absolute():
        path = ROOT / path

    return path.resolve()


def load(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        low_memory=False,
    )


def append_note(
    original: object,
    addition: str,
) -> str:
    original_text = str(original).strip()

    if not original_text or original_text == "nan":
        return addition

    return f"{original_text} {addition}"


def ensure_columns(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    frame = frame.copy()

    for column in STANDARD_COLUMNS:
        if column not in frame.columns:
            frame[column] = ""

    return frame


def prepare_paired(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    frame = ensure_columns(frame)

    frame = frame[
        frame["Analytical_Role"]
        .isin(
            [
                "Core Revised Pair",
                "Unchanged Control",
            ]
        )
    ].copy()

    frame["Author_ID"] = "CRA"
    frame["Author_Name"] = "Richard Crashaw"
    frame["Work_ID"] = "CRA_INTERNAL_EXACT500"
    frame["Is_Paired"] = "Yes"
    frame["Include_PCA"] = "Yes"
    frame["Include_Delta"] = "Yes"

    def detailed_group(row: pd.Series) -> str:
        role = str(
            row["Analytical_Role"]
        ).strip()

        version = str(
            row["Version"]
        ).strip()

        if role == "Core Revised Pair":
            prefix = "CRA_CORE_REVISED"
        else:
            prefix = "CRA_UNCHANGED_CONTROL"

        return f"{prefix}_{version.upper()}"

    frame["Detailed_Group"] = frame.apply(
        detailed_group,
        axis=1,
    )

    frame["Notes"] = frame["Notes"].apply(
        lambda value:
            append_note(
                value,
                (
                    "Exact 500-token paired Crashaw "
                    "unit included in the final "
                    "cross-author analysis."
                ),
            )
    )

    return frame


def prepare_fp1648(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    frame = ensure_columns(frame)

    frame["Analytical_Role"] = (
        "1648 First Publication"
    )

    frame["Version"] = "FP1648"
    frame["Author_ID"] = "CRA"
    frame["Author_Name"] = "Richard Crashaw"
    frame["Work_ID"] = "CRA_FP1648_EXACT500"
    frame["Detailed_Group"] = (
        "CRA_FP1648_EXACT500"
    )
    frame["Is_Paired"] = "No"
    frame["Include_PCA"] = "Yes"
    frame["Include_Delta"] = "Yes"

    frame["Notes"] = frame["Notes"].apply(
        lambda value:
            append_note(
                value,
                (
                    "FP1648 supplementary unit "
                    "included in the final exact-500 "
                    "cross-author common space."
                ),
            )
    )

    return frame


def prepare_comparison(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    frame = ensure_columns(frame)

    frame["Analytical_Role"] = (
        "Comparison Author"
    )

    frame["Is_Paired"] = "No"
    frame["Include_PCA"] = "Yes"
    frame["Include_Delta"] = "Yes"

    return frame


def main() -> None:
    paired = prepare_paired(
        load(PAIRED_MANIFEST)
    )

    fp1648 = prepare_fp1648(
        load(FP1648_MANIFEST)
    )

    comparison = prepare_comparison(
        load(COMPARISON_MANIFEST)
    )

    combined = pd.concat(
        [
            paired,
            fp1648,
            comparison,
        ],
        ignore_index=True,
        sort=False,
    )

    combined["Token_Count"] = pd.to_numeric(
        combined["Token_Count"],
        errors="raise",
    ).astype(int)

    combined["Target_Tokens"] = pd.to_numeric(
        combined["Target_Tokens"],
        errors="raise",
    ).astype(int)

    if len(paired) != 22:
        raise ValueError(
            f"Expected 22 paired Crashaw rows, "
            f"found {len(paired)}."
        )

    if len(fp1648) != 17:
        raise ValueError(
            f"Expected 17 FP1648 rows, "
            f"found {len(fp1648)}."
        )

    if len(comparison) != 64:
        raise ValueError(
            f"Expected 64 comparison rows, "
            f"found {len(comparison)}."
        )

    if len(combined) != 103:
        raise ValueError(
            f"Expected 103 total rows, "
            f"found {len(combined)}."
        )

    if combined["Unit_ID"].duplicated().any():
        duplicates = combined.loc[
            combined["Unit_ID"]
            .duplicated(keep=False),
            [
                "Unit_ID",
                "Author_ID",
                "Analytical_Role",
            ],
        ]

        raise ValueError(
            "Duplicate Unit_ID values:\n"
            + duplicates.to_string(index=False)
        )

    if not combined[
        "Token_Count"
    ].eq(500).all():
        problems = combined.loc[
            ~combined["Token_Count"].eq(500),
            [
                "Unit_ID",
                "Token_Count",
                "Output_File",
            ],
        ]

        raise ValueError(
            "Non-500 Token_Count rows:\n"
            + problems.to_string(index=False)
        )

    actual_counts = []
    missing_files = []

    for output_file in combined[
        "Output_File"
    ]:
        path = resolve_path(
            output_file
        )

        if not path.exists():
            missing_files.append(
                str(path)
            )
            actual_counts.append(
                None
            )
        else:
            actual_counts.append(
                len(read_tokens(path))
            )

    if missing_files:
        raise FileNotFoundError(
            "Missing unit files:\n"
            + "\n".join(missing_files)
        )

    combined[
        "Actual_File_Tokens"
    ] = actual_counts

    if not combined[
        "Actual_File_Tokens"
    ].eq(500).all():
        problems = combined.loc[
            ~combined[
                "Actual_File_Tokens"
            ].eq(500),
            [
                "Unit_ID",
                "Token_Count",
                "Actual_File_Tokens",
                "Output_File",
            ],
        ]

        raise ValueError(
            "Actual file-token QA failed:\n"
            + problems.to_string(index=False)
        )

    comparison_counts = (
        comparison["Author_ID"]
        .value_counts()
    )

    expected_authors = {
        "ACW",
        "EWA",
        "JBE",
        "JDE",
        "JEV",
        "RLO",
        "TST",
        "WDV",
    }

    if set(
        comparison_counts.index
    ) != expected_authors:
        raise ValueError(
            "Comparison-author coverage mismatch."
        )

    if not comparison_counts.eq(8).all():
        raise ValueError(
            "Every comparison author must "
            "have exactly eight units:\n"
            + comparison_counts.to_string()
        )

    role_counts = (
        combined["Analytical_Role"]
        .value_counts()
    )

    expected_roles = {
        "Comparison Author": 64,
        "1648 First Publication": 17,
        "Core Revised Pair": 12,
        "Unchanged Control": 10,
    }

    if role_counts.to_dict() != expected_roles:
        raise ValueError(
            "Role counts differ from expected:\n"
            + role_counts.to_string()
        )

    preferred_columns = (
        STANDARD_COLUMNS
        + ["Actual_File_Tokens"]
    )

    remaining_columns = [
        column
        for column in combined.columns
        if column not in preferred_columns
    ]

    combined = combined[
        preferred_columns
        + remaining_columns
    ]

    OUTPUT_MANIFEST.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    combined.to_csv(
        OUTPUT_MANIFEST,
        index=False,
        encoding="utf-8-sig",
    )

    summary_records = []

    for (
        author_id,
        role,
        version,
    ), group in combined.groupby(
        [
            "Author_ID",
            "Analytical_Role",
            "Version",
        ],
        dropna=False,
    ):
        summary_records.append(
            {
                "Author_ID": author_id,
                "Analytical_Role": role,
                "Version": version,
                "Units": len(group),
                "Unique_Pairs":
                    group[
                        "Unit_Pair_ID"
                    ].nunique(),
                "Token_Total":
                    group[
                        "Token_Count"
                    ].sum(),
                "Token_Min":
                    group[
                        "Token_Count"
                    ].min(),
                "Token_Max":
                    group[
                        "Token_Count"
                    ].max(),
            }
        )

    summary = pd.DataFrame(
        summary_records
    )

    summary.to_csv(
        SUMMARY_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nFINAL CROSS-AUTHOR EXACT-500 MANIFEST")
    print("=" * 120)
    print("Rows:", len(combined))

    print("\nRoles:")
    print(role_counts.to_string())

    print("\nAuthors:")
    print(
        combined["Author_ID"]
        .value_counts()
        .to_string()
    )

    print("\nCrashaw versions:")
    print(
        combined.loc[
            combined["Author_ID"].eq("CRA"),
            "Version",
        ]
        .value_counts()
        .to_string()
    )

    print("\nComparison-author balance:")
    print(
        comparison_counts
        .sort_index()
        .to_string()
    )

    print("\nToken counts:")
    print(
        combined["Token_Count"]
        .value_counts()
        .to_string()
    )

    print("\nOutputs:")
    print(OUTPUT_MANIFEST)
    print(SUMMARY_OUTPUT)

    print(
        "\nCROSS-AUTHOR EXACT-500 "
        "MANIFEST QA PASSED"
    )


if __name__ == "__main__":
    main()
