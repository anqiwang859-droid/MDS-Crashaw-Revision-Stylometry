#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

V4_PATH = (
    ROOT
    / "metadata"
    / "Crashaw_Corpus_Master_Index_v4_1646_TCP_audited.xlsx"
)

NORMALISED_MANIFEST_PATH = (
    ROOT
    / "outputs"
    / "manifests"
    / "Pair_Manifest_light_normalised_v1.csv"
)

NORMALISED_COMPARISON_PATH = (
    ROOT
    / "outputs"
    / "version_comparisons_normalised"
    / "pair_comparison_summary.csv"
)

CLEAN_COMPARISON_PATH = (
    ROOT
    / "outputs"
    / "version_comparisons"
    / "pair_comparison_summary.csv"
)

OUTPUT_PATH = (
    ROOT
    / "data"
    / "06_analysis_ready"
    / "manifests"
    / "crashaw_final_pair_manifest.csv"
)

SUMMARY_PATH = (
    ROOT
    / "outputs"
    / "main_analysis"
    / "00_qa"
    / "crashaw_final_pair_manifest_summary.csv"
)


YES_VALUES = {
    "yes",
    "y",
    "true",
    "1",
    "include",
    "included",
}


def clean_value(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def is_yes(value: Any) -> bool:
    return clean_value(value).casefold() in YES_VALUES


def yes_no(value: bool) -> str:
    return "Yes" if value else "No"


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
    )


def clean_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()

    frame.columns = [
        clean_value(column)
        for column in frame.columns
    ]

    for column in frame.columns:
        if frame[column].dtype == object:
            frame[column] = frame[column].map(clean_value)

    return frame


def require_columns(
    frame: pd.DataFrame,
    columns: set[str],
    source_name: str,
) -> None:
    missing = columns - set(frame.columns)

    if missing:
        raise ValueError(
            f"{source_name} is missing columns: "
            + ", ".join(sorted(missing))
        )


def require_unique_ids(
    frame: pd.DataFrame,
    source_name: str,
) -> None:
    duplicate_mask = frame["Poem_ID"].duplicated(
        keep=False
    )

    if duplicate_mask.any():
        duplicates = (
            frame.loc[duplicate_mask, "Poem_ID"]
            .tolist()
        )

        raise ValueError(
            f"{source_name} contains duplicate Poem_ID "
            f"values: {duplicates}"
        )


def derive_analysis_group(role: Any) -> str:
    text = clean_value(role).casefold()

    if "core revised" in text:
        return "Revised"

    if "unchanged control" in text:
        return "Control"

    if "composite" in text:
        return "Composite"

    raise ValueError(
        f"Unrecognised Analytical_Role: {role!r}"
    )


def resolve_path(value: Any) -> Path:
    path = Path(clean_value(value)).expanduser()

    if not path.is_absolute():
        path = ROOT / path

    return path


def validate_paths(frame: pd.DataFrame) -> None:
    path_columns = [
        "Original_Clean_File",
        "Later_Clean_File",
        "Original_Normalised_File",
        "Later_Normalised_File",
    ]

    missing_records: list[str] = []

    for _, row in frame.iterrows():
        poem_id = row["Poem_ID"]

        for column in path_columns:
            path = resolve_path(row[column])

            if not path.exists():
                missing_records.append(
                    f"{poem_id} | {column} | {path}"
                )

    if missing_records:
        raise FileNotFoundError(
            "Final manifest contains missing text files:\n"
            + "\n".join(missing_records)
        )


def numeric_column(
    frame: pd.DataFrame,
    column: str,
    allow_missing: bool = False,
) -> pd.Series:
    values = pd.to_numeric(
        frame[column],
        errors="coerce",
    )

    if not allow_missing and values.isna().any():
        problem_ids = frame.loc[
            values.isna(),
            "Poem_ID",
        ].tolist()

        raise ValueError(
            f"{column} contains missing or non-numeric "
            f"values for: {problem_ids}"
        )

    return values


def main() -> None:
    required_files = [
        V4_PATH,
        NORMALISED_MANIFEST_PATH,
        NORMALISED_COMPARISON_PATH,
        CLEAN_COMPARISON_PATH,
    ]

    missing_files = [
        str(path)
        for path in required_files
        if not path.exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Required source files are missing:\n"
            + "\n".join(missing_files)
        )

    v4 = clean_frame(
        pd.read_excel(
            V4_PATH,
            sheet_name="Pair_Manifest",
            dtype=str,
            keep_default_na=False,
        )
    )

    normalised_manifest = clean_frame(
        read_csv(NORMALISED_MANIFEST_PATH)
    )

    normalised_comparison = clean_frame(
        read_csv(NORMALISED_COMPARISON_PATH)
    )

    clean_comparison = clean_frame(
        read_csv(CLEAN_COMPARISON_PATH)
    )

    require_columns(
        v4,
        {
            "Include",
            "Poem_ID",
            "Standard_Title",
            "Analytical_Role",
            "Original_Label",
            "Later_Label",
            "Original_Clean_File",
            "Later_Clean_File",
            "Revision_Status",
            "Use_In_Main_1648_Analysis",
            "Notes",
        },
        "V4 Pair_Manifest",
    )

    require_columns(
        normalised_manifest,
        {
            "Poem_ID",
            "Original_Clean_File",
            "Later_Clean_File",
            "Normalisation_Version",
        },
        "Normalised manifest",
    )

    comparison_required = {
        "Poem_ID",
        "Original_Word_Count",
        "Later_Word_Count",
        "Word_Count_Change",
        "Word_Count_Change_Percent",
        "Line_Count_Change",
        "Stanza_Count_Change",
        "Token_Similarity_Lowercase",
        "Lexical_Type_Jaccard",
        "Comparison_Status",
        "Notes",
    }

    require_columns(
        normalised_comparison,
        comparison_required,
        "Normalised comparison",
    )

    require_columns(
        clean_comparison,
        {
            "Poem_ID",
            "Token_Similarity_Lowercase",
            "Lexical_Type_Jaccard",
        },
        "Clean comparison",
    )

    for name, frame in {
        "V4 Pair_Manifest": v4,
        "Normalised manifest": normalised_manifest,
        "Normalised comparison": normalised_comparison,
        "Clean comparison": clean_comparison,
    }.items():
        require_unique_ids(frame, name)

    included_v4 = v4[
        v4["Include"].apply(is_yes)
    ].copy()

    v4_selected = included_v4[
        [
            "Poem_ID",
            "Standard_Title",
            "Analytical_Role",
            "Original_Label",
            "Later_Label",
            "Original_Clean_File",
            "Later_Clean_File",
            "Revision_Status",
            "Use_In_Main_1648_Analysis",
            "Notes",
        ]
    ].rename(
        columns={
            "Notes": "V4_Notes",
        }
    )

    normalised_selected = normalised_manifest[
        [
            "Poem_ID",
            "Original_Clean_File",
            "Later_Clean_File",
            "Normalisation_Version",
        ]
    ].rename(
        columns={
            "Original_Clean_File":
                "Original_Normalised_File",
            "Later_Clean_File":
                "Later_Normalised_File",
        }
    )

    normalised_comparison_selected = (
        normalised_comparison[
            [
                "Poem_ID",
                "Original_Word_Count",
                "Later_Word_Count",
                "Word_Count_Change",
                "Word_Count_Change_Percent",
                "Line_Count_Change",
                "Stanza_Count_Change",
                "Token_Similarity_Lowercase",
                "Lexical_Type_Jaccard",
                "Comparison_Status",
                "Notes",
            ]
        ].rename(
            columns={
                "Original_Word_Count":
                    "Original_Normalised_Tokens",
                "Later_Word_Count":
                    "Later_Normalised_Tokens",
                "Token_Similarity_Lowercase":
                    "Normalised_Similarity",
                "Lexical_Type_Jaccard":
                    "Normalised_Jaccard",
                "Notes":
                    "Normalised_Comparison_Notes",
            }
        )
    )

    clean_comparison_selected = clean_comparison[
        [
            "Poem_ID",
            "Token_Similarity_Lowercase",
            "Lexical_Type_Jaccard",
        ]
    ].rename(
        columns={
            "Token_Similarity_Lowercase":
                "Original_Spelling_Similarity",
            "Lexical_Type_Jaccard":
                "Original_Spelling_Jaccard",
        }
    )

    final = v4_selected.merge(
        normalised_selected,
        on="Poem_ID",
        how="left",
        validate="one_to_one",
    )

    final = final.merge(
        normalised_comparison_selected,
        on="Poem_ID",
        how="left",
        validate="one_to_one",
    )

    final = final.merge(
        clean_comparison_selected,
        on="Poem_ID",
        how="left",
        validate="one_to_one",
    )

    final["Pair_ID"] = final["Poem_ID"]

    final["Analysis_Group"] = (
        final["Analytical_Role"]
        .apply(derive_analysis_group)
    )

    final["Include_Full_Text_Analysis"] = (
        final.apply(
            lambda row: yes_no(
                row["Analysis_Group"]
                in {"Revised", "Control"}
                and is_yes(
                    row["Use_In_Main_1648_Analysis"]
                )
            ),
            axis=1,
        )
    )

    final["Composite_Case_Study"] = (
        final["Analysis_Group"]
        .eq("Composite")
        .map(yes_no)
    )

    final["Original_Normalised_Tokens"] = (
        numeric_column(
            final,
            "Original_Normalised_Tokens",
        ).astype(int)
    )

    final["Later_Normalised_Tokens"] = (
        numeric_column(
            final,
            "Later_Normalised_Tokens",
        ).astype(int)
    )

    final["Shorter_Version_Tokens"] = final[
        [
            "Original_Normalised_Tokens",
            "Later_Normalised_Tokens",
        ]
    ].min(axis=1)

    full_text_mask = (
        final["Include_Full_Text_Analysis"]
        == "Yes"
    )

    final[
        "Eligible_500_As_Individual_Pair"
    ] = (
        full_text_mask
        & (
            final["Shorter_Version_Tokens"]
            >= 500
        )
    ).map(yes_no)

    final[
        "Eligible_1000_As_Individual_Pair"
    ] = (
        full_text_mask
        & (
            final["Shorter_Version_Tokens"]
            >= 1000
        )
    ).map(yes_no)

    for column in [
        "Original_Spelling_Similarity",
        "Normalised_Similarity",
        "Original_Spelling_Jaccard",
        "Normalised_Jaccard",
    ]:
        final[column] = numeric_column(
            final,
            column,
            allow_missing=True,
        )

    final["Similarity_Gain"] = (
        final["Normalised_Similarity"]
        - final["Original_Spelling_Similarity"]
    )

    final["Jaccard_Gain"] = (
        final["Normalised_Jaccard"]
        - final["Original_Spelling_Jaccard"]
    )

    validate_paths(final)

    expected_counts = {
        "Revised": 17,
        "Control": 11,
        "Composite": 1,
    }

    actual_counts = (
        final["Analysis_Group"]
        .value_counts()
        .to_dict()
    )

    if actual_counts != expected_counts:
        raise ValueError(
            "Unexpected Analysis_Group counts. "
            f"Expected {expected_counts}, "
            f"found {actual_counts}."
        )

    if final["Poem_ID"].duplicated().any():
        raise ValueError(
            "Final manifest contains duplicate Poem_ID values."
        )

    output_columns = [
        "Pair_ID",
        "Poem_ID",
        "Standard_Title",
        "Analysis_Group",
        "Analytical_Role",
        "Revision_Status",
        "Original_Label",
        "Later_Label",
        "Use_In_Main_1648_Analysis",
        "Include_Full_Text_Analysis",
        "Composite_Case_Study",
        "Original_Clean_File",
        "Later_Clean_File",
        "Original_Normalised_File",
        "Later_Normalised_File",
        "Original_Normalised_Tokens",
        "Later_Normalised_Tokens",
        "Shorter_Version_Tokens",
        "Eligible_500_As_Individual_Pair",
        "Eligible_1000_As_Individual_Pair",
        "Original_Spelling_Similarity",
        "Normalised_Similarity",
        "Similarity_Gain",
        "Original_Spelling_Jaccard",
        "Normalised_Jaccard",
        "Jaccard_Gain",
        "Word_Count_Change",
        "Word_Count_Change_Percent",
        "Line_Count_Change",
        "Stanza_Count_Change",
        "Comparison_Status",
        "Normalisation_Version",
        "V4_Notes",
        "Normalised_Comparison_Notes",
    ]

    final = final[
        output_columns
    ].sort_values(
        by=["Analysis_Group", "Poem_ID"],
        kind="stable",
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    final.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    summary = (
        final.groupby(
            "Analysis_Group",
            as_index=False,
        )
        .agg(
            Pair_Count=("Poem_ID", "count"),
            Full_Text_Count=(
                "Include_Full_Text_Analysis",
                lambda values: (
                    values == "Yes"
                ).sum(),
            ),
            Individual_500_Eligible=(
                "Eligible_500_As_Individual_Pair",
                lambda values: (
                    values == "Yes"
                ).sum(),
            ),
            Individual_1000_Eligible=(
                "Eligible_1000_As_Individual_Pair",
                lambda values: (
                    values == "Yes"
                ).sum(),
            ),
            Minimum_Shorter_Version_Tokens=(
                "Shorter_Version_Tokens",
                "min",
            ),
            Maximum_Shorter_Version_Tokens=(
                "Shorter_Version_Tokens",
                "max",
            ),
        )
    )

    SUMMARY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary.to_csv(
        SUMMARY_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nFINAL MANIFEST CREATED")
    print("=" * 80)
    print(f"Rows: {len(final)}")
    print(f"Duplicate Poem IDs: {final['Poem_ID'].duplicated().sum()}")
    print("\nAnalysis groups:")
    print(
        final["Analysis_Group"]
        .value_counts()
        .to_string()
    )

    print("\nSummary:")
    print(summary.to_string(index=False))

    print(f"\nManifest:\n{OUTPUT_PATH}")
    print(f"\nSummary:\n{SUMMARY_PATH}")
    print("\nFINAL MANIFEST QC PASSED")


if __name__ == "__main__":
    main()
