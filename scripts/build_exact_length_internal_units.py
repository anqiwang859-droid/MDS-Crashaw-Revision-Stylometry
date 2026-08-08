#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

# Import the exact tokenizer used by the stylometry pipeline.
from run_internal_stylometry import read_tokens


ROOT = Path(__file__).resolve().parents[1]

SOURCE_MANIFEST = (
    ROOT
    / "outputs"
    / "internal_stylometry_fp1648"
    / "normalised_500"
    / "combined_unit_manifest.csv"
)

PRIMARY_DELTA = (
    ROOT
    / "outputs"
    / "main_analysis"
    / "02_stylometry"
    / "delta_500_primary_pair_distances.csv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create exact-length paired Crashaw units "
            "from the existing 500-target units."
        )
    )

    parser.add_argument(
        "--target",
        type=int,
        required=True,
        help="Exact number of tokens per output unit.",
    )

    return parser.parse_args()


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


def resolve_path(value: Any) -> Path:
    path = Path(clean(value)).expanduser()

    if not path.is_absolute():
        path = ROOT / path

    return path.resolve()


def relative_path(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT))


def role_slug(role: str) -> str:
    text = role.casefold()

    if "core revised" in text:
        return "core"

    if "unchanged control" in text:
        return "control"

    raise ValueError(
        f"Unexpected Analytical_Role: {role}"
    )


def main() -> None:
    args = parse_args()
    target = args.target

    if target <= 0:
        raise ValueError(
            "--target must be greater than zero."
        )

    for path in [
        SOURCE_MANIFEST,
        PRIMARY_DELTA,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    source = pd.read_csv(
        SOURCE_MANIFEST,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
    )

    primary = pd.read_csv(
        PRIMARY_DELTA,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
    )

    required = {
        "Unit_Pair_ID",
        "Unit_ID",
        "Version",
        "Analytical_Role",
        "Unit_Type",
        "Source_Poem_IDs",
        "Source_Titles",
        "Token_Count",
        "Output_File",
        "Include_Delta",
    }

    missing = required - set(source.columns)

    if missing:
        raise ValueError(
            "Source manifest missing columns: "
            + ", ".join(sorted(missing))
        )

    selected_pair_ids = set(
        primary["Unit_Pair_ID"]
        .astype(str)
        .str.strip()
    )

    selected = source[
        source["Unit_Pair_ID"].isin(
            selected_pair_ids
        )
        & source["Include_Delta"].apply(
            is_yes
        )
    ].copy()

    selected["Token_Count"] = pd.to_numeric(
        selected["Token_Count"],
        errors="coerce",
    )

    if selected["Token_Count"].isna().any():
        raise ValueError(
            "Token_Count contains non-numeric values."
        )

    pair_row_counts = (
        selected.groupby("Unit_Pair_ID")
        .size()
    )

    invalid_pairs = pair_row_counts[
        pair_row_counts != 2
    ]

    if not invalid_pairs.empty:
        raise ValueError(
            "Each pair must have two versions:\n"
            + invalid_pairs.to_string()
        )

    minimum_lengths = (
        selected.groupby("Unit_Pair_ID")
        ["Token_Count"]
        .min()
    )

    eligible_pair_ids = set(
        minimum_lengths[
            minimum_lengths >= target
        ].index
    )

    excluded_pair_ids = sorted(
        selected_pair_ids
        - eligible_pair_ids
    )

    eligible = selected[
        selected["Unit_Pair_ID"].isin(
            eligible_pair_ids
        )
    ].copy()

    output_unit_root = (
        ROOT
        / "data"
        / "04_stylometry_units"
        / "crashaw_internal"
        / f"normalised_exact_{target}"
        / "paired"
    )

    output_manifest_dir = (
        ROOT
        / "outputs"
        / "internal_stylometry_fp1648"
        / f"normalised_exact_{target}"
    )

    output_manifest = (
        output_manifest_dir
        / "combined_unit_manifest.csv"
    )

    records = []

    for _, row in eligible.iterrows():
        source_path = resolve_path(
            row["Output_File"]
        )

        source_tokens = read_tokens(
            source_path
        )

        manifest_count = int(
            row["Token_Count"]
        )

        if len(source_tokens) != manifest_count:
            raise ValueError(
                f"{row['Unit_ID']} token mismatch: "
                f"manifest={manifest_count}, "
                f"read_tokens={len(source_tokens)}"
            )

        if len(source_tokens) < target:
            raise ValueError(
                f"{row['Unit_ID']} has fewer than "
                f"{target} tokens."
            )

        exact_tokens = source_tokens[:target]

        role_directory = role_slug(
            clean(row["Analytical_Role"])
        )

        version_directory = (
            clean(row["Version"])
            .casefold()
            .replace(" ", "_")
        )

        output_path = (
            output_unit_root
            / role_directory
            / version_directory
            / f"{clean(row['Unit_ID'])}.txt"
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path.write_text(
            " ".join(exact_tokens) + "\n",
            encoding="utf-8",
        )

        verified_tokens = read_tokens(
            output_path
        )

        if len(verified_tokens) != target:
            raise ValueError(
                f"Written file does not contain "
                f"exactly {target} tokens: "
                f"{output_path}"
            )

        record = row.to_dict()

        record["Parent_Output_File"] = clean(
            row["Output_File"]
        )

        record["Parent_Token_Count"] = (
            manifest_count
        )

        record["Parent_Unit_Type"] = clean(
            row["Unit_Type"]
        )

        record["Token_Count"] = target
        record["Target_Tokens"] = target

        record["Length_Control"] = (
            f"Exact first {target} tokens"
        )

        record["Truncation_Applied"] = (
            "Yes"
            if manifest_count > target
            else "No"
        )

        record["Output_File"] = relative_path(
            output_path
        )

        if "Include_PCA" in record:
            record["Include_PCA"] = "Yes"

        record["Include_Delta"] = "Yes"

        records.append(record)

    result = pd.DataFrame(records)

    result = result.sort_values(
        [
            "Analytical_Role",
            "Unit_Pair_ID",
            "Version",
        ],
        kind="stable",
    )

    if not (
        pd.to_numeric(
            result["Token_Count"]
        ) == target
    ).all():
        raise ValueError(
            "Not every output unit has the exact target."
        )

    pair_table = (
        result[
            [
                "Unit_Pair_ID",
                "Analytical_Role",
            ]
        ]
        .drop_duplicates()
    )

    role_map = {
        "Core Revised Pair": "Revised",
        "Unchanged Control": "Control",
    }

    pair_table["Analysis_Group"] = (
        pair_table["Analytical_Role"]
        .map(role_map)
    )

    group_counts = (
        pair_table["Analysis_Group"]
        .value_counts()
        .to_dict()
    )

    expected_counts = {
        250: {
            "Revised": 7,
            "Control": 6,
        },
        500: {
            "Revised": 6,
            "Control": 5,
        },
    }

    if target in expected_counts:
        expected = expected_counts[target]

        if group_counts != expected:
            raise ValueError(
                f"Expected {expected} for exact-{target}, "
                f"found {group_counts}."
            )

    output_manifest_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        output_manifest,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nEXACT-LENGTH UNITS CREATED")
    print("=" * 100)
    print(f"Target tokens: {target}")
    print(f"Output rows: {len(result)}")
    print(f"Output pairs: {result['Unit_Pair_ID'].nunique()}")

    print("\nGroup counts:")
    print(
        pair_table["Analysis_Group"]
        .value_counts()
        .to_string()
    )

    print("\nExcluded pair IDs:")
    if excluded_pair_ids:
        print("\n".join(excluded_pair_ids))
    else:
        print("None")

    print("\nToken counts:")
    print(
        pd.to_numeric(
            result["Token_Count"]
        )
        .value_counts()
        .to_string()
    )

    print(f"\nManifest:\n{output_manifest}")
    print(f"\nUnit root:\n{output_unit_root}")
    print("\nEXACT-LENGTH UNIT QA PASSED")


if __name__ == "__main__":
    main()
