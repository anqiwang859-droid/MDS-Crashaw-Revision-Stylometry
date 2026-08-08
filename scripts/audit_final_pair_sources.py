from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

V4_INDEX = (
    ROOT
    / "metadata"
    / "Crashaw_Corpus_Master_Index_v4_1646_TCP_audited.xlsx"
)

NORMALISED_MANIFEST = (
    ROOT
    / "outputs"
    / "manifests"
    / "Pair_Manifest_light_normalised_v1.csv"
)

NORMALISED_COMPARISON = (
    ROOT
    / "outputs"
    / "version_comparisons_normalised"
    / "pair_comparison_summary.csv"
)

CLEAN_COMPARISON = (
    ROOT
    / "outputs"
    / "version_comparisons"
    / "pair_comparison_summary.csv"
)

OUTPUT_DIR = (
    ROOT
    / "outputs"
    / "main_analysis"
    / "00_qa"
)


def clean_string(value: Any) -> str:
    """Convert a table value to a trimmed string."""
    if pd.isna(value):
        return ""
    return str(value).strip()


def normalise_flag(value: Any) -> str:
    """Normalise common Yes/No style flags."""
    text = clean_string(value).lower()

    yes_values = {
        "yes",
        "y",
        "true",
        "1",
        "include",
        "included",
    }

    no_values = {
        "no",
        "n",
        "false",
        "0",
        "exclude",
        "excluded",
    }

    if text in yes_values:
        return "Yes"

    if text in no_values:
        return "No"

    return clean_string(value)


def resolve_project_path(value: Any) -> tuple[str, bool]:
    """
    Resolve a path stored in a manifest.

    Returns:
        resolved path as text;
        whether the file exists.
    """
    text = clean_string(value)

    if not text:
        return "", False

    path = Path(text).expanduser()

    if not path.is_absolute():
        path = ROOT / path

    return str(path), path.exists()


def load_sources() -> dict[str, pd.DataFrame]:
    """Load the four source tables."""
    required = [
        V4_INDEX,
        NORMALISED_MANIFEST,
        NORMALISED_COMPARISON,
        CLEAN_COMPARISON,
    ]

    missing = [str(path) for path in required if not path.exists()]

    if missing:
        raise FileNotFoundError(
            "Required source files are missing:\n"
            + "\n".join(missing)
        )

    sources = {
        "v4_pair_manifest": pd.read_excel(
            V4_INDEX,
            sheet_name="Pair_Manifest",
        ),
        "normalised_manifest": pd.read_csv(
            NORMALISED_MANIFEST,
            encoding="utf-8-sig",
            low_memory=False,
        ),
        "normalised_comparison": pd.read_csv(
            NORMALISED_COMPARISON,
            encoding="utf-8-sig",
            low_memory=False,
        ),
        "clean_comparison": pd.read_csv(
            CLEAN_COMPARISON,
            encoding="utf-8-sig",
            low_memory=False,
        ),
    }

    for frame in sources.values():
        frame.columns = [
            clean_string(column)
            for column in frame.columns
        ]

        if "Poem_ID" in frame.columns:
            frame["Poem_ID"] = (
                frame["Poem_ID"]
                .map(clean_string)
            )

    return sources


def print_source_summary(
    sources: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Print and return a compact source summary."""
    records = []

    for name, frame in sources.items():
        duplicate_count = 0

        if "Poem_ID" in frame.columns:
            duplicate_count = int(
                frame["Poem_ID"]
                .duplicated(keep=False)
                .sum()
            )

        records.append(
            {
                "Source": name,
                "Rows": len(frame),
                "Columns": len(frame.columns),
                "Duplicate_Poem_ID_Rows": duplicate_count,
            }
        )

    summary = pd.DataFrame(records)

    print("\nSOURCE SUMMARY")
    print("=" * 80)
    print(summary.to_string(index=False))

    return summary


def print_v4_counts(v4: pd.DataFrame) -> None:
    """Display the authoritative v4 classifications."""
    print("\nV4 PAIR MANIFEST COUNTS")
    print("=" * 80)

    for column in [
        "Include",
        "Analytical_Role",
        "Revision_Status",
        "Use_In_Main_1648_Analysis",
    ]:
        if column in v4.columns:
            print(f"\n{column}:")
            print(
                v4[column]
                .map(clean_string)
                .replace("", "[blank]")
                .value_counts(dropna=False)
                .to_string()
            )

    if {
        "Analytical_Role",
        "Revision_Status",
    }.issubset(v4.columns):
        print("\nAnalytical_Role × Revision_Status:")
        print(
            pd.crosstab(
                v4["Analytical_Role"].map(clean_string),
                v4["Revision_Status"].map(clean_string),
                dropna=False,
            ).to_string()
        )


def compare_id_sets(
    sources: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Compare Poem_ID coverage across all sources."""
    source_names = list(sources)

    id_sets = {
        name: set(
            frame["Poem_ID"]
            .map(clean_string)
            .loc[lambda series: series != ""]
        )
        for name, frame in sources.items()
        if "Poem_ID" in frame.columns
    }

    all_ids: set[str] = set()

    for values in id_sets.values():
        all_ids |= values

    rows = []

    for poem_id in sorted(all_ids):
        row = {"Poem_ID": poem_id}

        for source_name in source_names:
            row[f"In_{source_name}"] = (
                poem_id in id_sets.get(source_name, set())
            )

        rows.append(row)

    result = pd.DataFrame(rows)

    print("\nPOEM ID COVERAGE")
    print("=" * 80)

    for name, values in id_sets.items():
        print(f"{name}: {len(values)} unique Poem_ID values")

    if not result.empty:
        missing_pattern = result[
            [
                column
                for column in result.columns
                if column.startswith("In_")
            ]
        ].all(axis=1)

        incomplete = result.loc[~missing_pattern]

        print(
            f"Poem IDs not present in every source: "
            f"{len(incomplete)}"
        )

        if not incomplete.empty:
            print(incomplete.to_string(index=False))

    return result


def compare_manifest_fields(
    v4: pd.DataFrame,
    normalised: pd.DataFrame,
) -> pd.DataFrame:
    """Compare classifications shared by both manifests."""
    fields = [
        "Standard_Title",
        "Analytical_Role",
        "Revision_Status",
        "Include",
        "Use_In_Main_1648_Analysis",
    ]

    shared_fields = [
        field
        for field in fields
        if field in v4.columns
        and field in normalised.columns
    ]

    left = v4[
        ["Poem_ID"] + shared_fields
    ].copy()

    right = normalised[
        ["Poem_ID"] + shared_fields
    ].copy()

    merged = left.merge(
        right,
        on="Poem_ID",
        how="outer",
        suffixes=("_v4", "_normalised"),
        indicator=True,
    )

    mismatch_records = []

    for _, row in merged.iterrows():
        poem_id = clean_string(row.get("Poem_ID"))

        if row["_merge"] != "both":
            mismatch_records.append(
                {
                    "Poem_ID": poem_id,
                    "Field": "Poem_ID coverage",
                    "V4_Value": row["_merge"],
                    "Normalised_Value": row["_merge"],
                    "Mismatch_Type": row["_merge"],
                }
            )
            continue

        for field in shared_fields:
            left_value = clean_string(
                row.get(f"{field}_v4")
            )
            right_value = clean_string(
                row.get(f"{field}_normalised")
            )

            if field in {
                "Include",
                "Use_In_Main_1648_Analysis",
            }:
                left_value = normalise_flag(left_value)
                right_value = normalise_flag(right_value)

            if left_value != right_value:
                mismatch_records.append(
                    {
                        "Poem_ID": poem_id,
                        "Field": field,
                        "V4_Value": left_value,
                        "Normalised_Value": right_value,
                        "Mismatch_Type": "Field mismatch",
                    }
                )

        result = pd.DataFrame(
            mismatch_records,
            columns=[
                "Poem_ID",
                "Field",
                "V4_Value",
                "Normalised_Value",
                "Mismatch_Type",
            ],
        )
        

    print("\nV4 VS NORMALISED MANIFEST MISMATCHES")
    print("=" * 80)
    print(f"Mismatch rows: {len(result)}")

    if not result.empty:
        print(result.to_string(index=False))

    return result


def audit_paths(
    normalised: pd.DataFrame,
) -> pd.DataFrame:
    """Check original and later file paths in the final manifest."""
    required_columns = [
        "Poem_ID",
        "Standard_Title",
        "Original_Clean_File",
        "Later_Clean_File",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in normalised.columns
    ]

    if missing_columns:
        raise ValueError(
            "Normalised manifest lacks columns: "
            + ", ".join(missing_columns)
        )

    records = []

    for _, row in normalised.iterrows():
        original_resolved, original_exists = resolve_project_path(
            row["Original_Clean_File"]
        )

        later_resolved, later_exists = resolve_project_path(
            row["Later_Clean_File"]
        )

        records.append(
            {
                "Poem_ID": clean_string(row["Poem_ID"]),
                "Standard_Title": clean_string(
                    row["Standard_Title"]
                ),
                "Original_Stored_Path": clean_string(
                    row["Original_Clean_File"]
                ),
                "Original_Resolved_Path": original_resolved,
                "Original_File_Exists": original_exists,
                "Later_Stored_Path": clean_string(
                    row["Later_Clean_File"]
                ),
                "Later_Resolved_Path": later_resolved,
                "Later_File_Exists": later_exists,
                "Same_Stored_Path": (
                    clean_string(row["Original_Clean_File"])
                    == clean_string(row["Later_Clean_File"])
                ),
                "Normalisation_Version": clean_string(
                    row.get("Normalisation_Version", "")
                ),
            }
        )

    result = pd.DataFrame(records)

    print("\nNORMALISED FILE PATH CHECK")
    print("=" * 80)
    print(
        "Original files missing:",
        int((~result["Original_File_Exists"]).sum()),
    )
    print(
        "Later files missing:",
        int((~result["Later_File_Exists"]).sum()),
    )
    print(
        "Rows with same original/later path:",
        int(result["Same_Stored_Path"].sum()),
    )

    problem_rows = result[
        (~result["Original_File_Exists"])
        | (~result["Later_File_Exists"])
        | result["Same_Stored_Path"]
    ]

    if not problem_rows.empty:
        print("\nProblem path rows:")
        print(
            problem_rows[
                [
                    "Poem_ID",
                    "Standard_Title",
                    "Original_File_Exists",
                    "Later_File_Exists",
                    "Same_Stored_Path",
                    "Original_Stored_Path",
                    "Later_Stored_Path",
                ]
            ].to_string(index=False)
        )

    print("\nNormalisation versions:")
    print(
        result["Normalisation_Version"]
        .replace("", "[blank]")
        .value_counts(dropna=False)
        .to_string()
    )

    return result


def compare_comparison_tables(
    clean: pd.DataFrame,
    normalised: pd.DataFrame,
) -> pd.DataFrame:
    """Check that clean and normalised comparison tables cover the same pairs."""
    clean_ids = set(
        clean["Poem_ID"]
        .map(clean_string)
        .loc[lambda series: series != ""]
    )

    normalised_ids = set(
        normalised["Poem_ID"]
        .map(clean_string)
        .loc[lambda series: series != ""]
    )

    rows = []

    for poem_id in sorted(clean_ids | normalised_ids):
        rows.append(
            {
                "Poem_ID": poem_id,
                "In_Clean_Comparison": poem_id in clean_ids,
                "In_Normalised_Comparison": poem_id in normalised_ids,
            }
        )

    result = pd.DataFrame(rows)

    print("\nCLEAN VS NORMALISED COMPARISON COVERAGE")
    print("=" * 80)
    print(f"Clean comparison IDs: {len(clean_ids)}")
    print(f"Normalised comparison IDs: {len(normalised_ids)}")

    differences = result[
        result["In_Clean_Comparison"]
        != result["In_Normalised_Comparison"]
    ]

    print(f"Coverage differences: {len(differences)}")

    if not differences.empty:
        print(differences.to_string(index=False))

    return result


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sources = load_sources()

    summary = print_source_summary(sources)

    v4 = sources["v4_pair_manifest"]
    normalised_manifest = sources["normalised_manifest"]

    print_v4_counts(v4)

    id_coverage = compare_id_sets(sources)

    mismatches = compare_manifest_fields(
        v4,
        normalised_manifest,
    )

    path_check = audit_paths(normalised_manifest)

    comparison_coverage = compare_comparison_tables(
        sources["clean_comparison"],
        sources["normalised_comparison"],
    )

    summary.to_csv(
        OUTPUT_DIR / "final_pair_source_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    id_coverage.to_csv(
        OUTPUT_DIR / "final_pair_id_coverage.csv",
        index=False,
        encoding="utf-8-sig",
    )

    mismatches.to_csv(
        OUTPUT_DIR / "final_pair_manifest_mismatches.csv",
        index=False,
        encoding="utf-8-sig",
    )

    path_check.to_csv(
        OUTPUT_DIR / "final_pair_path_check.csv",
        index=False,
        encoding="utf-8-sig",
    )

    comparison_coverage.to_csv(
        OUTPUT_DIR / "clean_vs_normalised_coverage.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nOUTPUT FILES")
    print("=" * 80)
    for filename in [
        "final_pair_source_summary.csv",
        "final_pair_id_coverage.csv",
        "final_pair_manifest_mismatches.csv",
        "final_pair_path_check.csv",
        "clean_vs_normalised_coverage.csv",
    ]:
        print(OUTPUT_DIR / filename)


if __name__ == "__main__":
    main()
