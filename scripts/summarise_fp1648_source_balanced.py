#!/usr/bin/env python3
"""
Create a source-balanced robustness summary for the FP1648 analysis.

Why this is needed
------------------
The existing FP1648 distance summaries weight every stylometric unit equally.
Long source poems can therefore contribute several chunks, while short poems
may appear only once in a pooled unit. This script first averages distances
within each source poem, then gives each source poem equal weight.

Expected directories
--------------------
Results:
outputs/internal_stylometry_fp1648/<experiment>/
    all_crashaw_groups/mfw_*/culling_*/fp1648_distance_by_unit.csv

Unit manifests:
outputs/stylometry_units/crashaw_internal/<experiment>/
    fp1648_units_manifest.csv

Experiments:
- normalised_250
- normalised_500
- clean_unnormalised_250
- clean_unnormalised_500
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


EXPERIMENTS = [
    "normalised_250",
    "normalised_500",
    "clean_unnormalised_250",
    "clean_unnormalised_500",
]

TARGET_GROUPS = [
    "CORE_1646",
    "CORE_LATER",
    "CONTROL_1646",
    "CONTROL_LATER",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Summarise FP1648 Delta distances with equal weighting "
            "for each source poem."
        )
    )
    parser.add_argument(
        "--results-root",
        required=True,
        type=Path,
        help="Root containing the four internal stylometry experiments.",
    )
    parser.add_argument(
        "--unit-manifest-root",
        required=True,
        type=Path,
        help=(
            "Root containing the four experiment-specific "
            "fp1648_units_manifest.csv files."
        ),
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory for source-balanced outputs.",
    )
    return parser.parse_args()


def parse_experiment(name: str) -> tuple[str, int]:
    match = re.fullmatch(
        r"(normalised|clean_unnormalised)_(250|500)",
        name,
    )
    if not match:
        raise ValueError(f"Unexpected experiment name: {name}")

    representation = (
        "Normalised"
        if match.group(1) == "normalised"
        else "Cleaned_Unnormalised"
    )
    return representation, int(match.group(2))


def parse_mfw(name: str) -> int:
    match = re.fullmatch(r"mfw_(\d+)", name)
    if not match:
        raise ValueError(f"Could not parse MFW from: {name}")
    return int(match.group(1))


def parse_culling(name: str) -> float:
    match = re.fullmatch(r"culling_(.+)", name)
    if not match:
        raise ValueError(f"Could not parse culling from: {name}")
    return float(match.group(1).replace("_", "."))


def source_column(frame: pd.DataFrame) -> str:
    for column in (
        "Source_Poem_IDs",
        "Source_Text_IDs",
        "Source_Text_ID",
    ):
        if column in frame.columns:
            return column
    raise ValueError(
        "The FP1648 unit manifest has no recognised source-ID column."
    )


def expand_sources(frame: pd.DataFrame) -> pd.DataFrame:
    column = source_column(frame)

    expanded = frame.copy()
    expanded["Source_Text_ID"] = (
        expanded[column]
        .fillna("")
        .astype(str)
        .str.split(r"\s*\|\s*", regex=True)
    )
    expanded = expanded.explode("Source_Text_ID")
    expanded["Source_Text_ID"] = (
        expanded["Source_Text_ID"]
        .fillna("")
        .astype(str)
        .str.strip()
    )
    expanded = expanded[
        expanded["Source_Text_ID"] != ""
    ].copy()

    if expanded.empty:
        raise ValueError("No source poem IDs could be expanded.")

    return expanded


def main() -> int:
    args = parse_args()

    results_root = args.results_root.resolve()
    unit_root = args.unit_manifest_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    source_distance_rows: list[pd.DataFrame] = []
    qc_rows: list[dict[str, object]] = []
    warnings: list[str] = []

    for experiment in EXPERIMENTS:
        representation, target_tokens = parse_experiment(
            experiment
        )

        manifest_path = (
            unit_root
            / experiment
            / "fp1648_units_manifest.csv"
        )

        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Unit manifest not found: {manifest_path}"
            )

        unit_manifest = pd.read_csv(
            manifest_path,
            encoding="utf-8-sig",
        )

        required_unit_columns = {
            "Unit_ID",
            "Analysis_Group",
        }
        missing = required_unit_columns - set(
            unit_manifest.columns
        )
        if missing:
            raise ValueError(
                f"{manifest_path} is missing: "
                + ", ".join(sorted(missing))
            )

        expanded_units = expand_sources(unit_manifest)

        represented_sources = sorted(
            expanded_units["Source_Text_ID"].unique()
        )

        qc_rows.append(
            {
                "Experiment": experiment,
                "Representation": representation,
                "Target_Tokens": target_tokens,
                "FP_Unit_Count": unit_manifest[
                    "Unit_ID"
                ].nunique(),
                "Source_Text_Count": len(
                    represented_sources
                ),
                "Source_Text_IDs": " | ".join(
                    represented_sources
                ),
            }
        )

        if len(represented_sources) != 17:
            warnings.append(
                f"{experiment}: expected 17 represented source "
                f"texts, found {len(represented_sources)}."
            )

        analysis_root = (
            results_root
            / experiment
            / "all_crashaw_groups"
        )

        paths = sorted(
            analysis_root.glob(
                "mfw_*/culling_*/"
                "fp1648_distance_by_unit.csv"
            )
        )

        if len(paths) != 6:
            warnings.append(
                f"{experiment}: expected 6 all-Crashaw "
                f"distance-by-unit files, found {len(paths)}."
            )

        for path in paths:
            mfw = parse_mfw(path.parent.parent.name)
            culling = parse_culling(path.parent.name)

            distances = pd.read_csv(
                path,
                encoding="utf-8-sig",
            )

            required_distance_columns = {
                "FP_Unit_ID",
                "FP_Analysis_Group",
                "Target_Group",
                "Mean_Delta_To_Group",
            }
            missing = required_distance_columns - set(
                distances.columns
            )
            if missing:
                raise ValueError(
                    f"{path} is missing: "
                    + ", ".join(sorted(missing))
                )

            selected = distances[
                distances["Target_Group"].isin(
                    TARGET_GROUPS
                )
            ].copy()

            merged = selected.merge(
                expanded_units[
                    [
                        "Unit_ID",
                        "Source_Text_ID",
                        "Analysis_Group",
                    ]
                ],
                left_on="FP_Unit_ID",
                right_on="Unit_ID",
                how="left",
                validate="many_to_many",
            )

            missing_source = merged[
                "Source_Text_ID"
            ].isna().sum()

            if missing_source:
                raise ValueError(
                    f"{path}: {missing_source} rows could not "
                    "be linked to a source poem."
                )

            # First average all units belonging to the same source
            # poem. Each source poem then contributes one value to
            # the group-level mean.
            source_level = (
                merged.groupby(
                    [
                        "Source_Text_ID",
                        "FP_Analysis_Group",
                        "Target_Group",
                    ],
                    as_index=False,
                )
                .agg(
                    Source_Mean_Delta=(
                        "Mean_Delta_To_Group",
                        "mean",
                    ),
                    Contributing_Unit_Count=(
                        "FP_Unit_ID",
                        "nunique",
                    ),
                )
            )

            source_level.insert(
                0,
                "Experiment",
                experiment,
            )
            source_level.insert(
                1,
                "Representation",
                representation,
            )
            source_level.insert(
                2,
                "Target_Tokens",
                target_tokens,
            )
            source_level.insert(3, "MFW", mfw)
            source_level.insert(4, "Culling", culling)

            source_distance_rows.append(source_level)

    if not source_distance_rows:
        raise ValueError(
            "No source-level distance rows were created."
        )

    source_distances = pd.concat(
        source_distance_rows,
        ignore_index=True,
    )

    keys = [
        "Experiment",
        "Representation",
        "Target_Tokens",
        "MFW",
        "Culling",
        "FP_Analysis_Group",
        "Target_Group",
    ]

    weighted_summary = (
        source_distances.groupby(
            keys,
            as_index=False,
        )
        .agg(
            Source_Text_Count=(
                "Source_Text_ID",
                "nunique",
            ),
            Source_Weighted_Mean_Delta=(
                "Source_Mean_Delta",
                "mean",
            ),
            Source_Weighted_Median_Delta=(
                "Source_Mean_Delta",
                "median",
            ),
            Minimum_Source_Mean_Delta=(
                "Source_Mean_Delta",
                "min",
            ),
            Maximum_Source_Mean_Delta=(
                "Source_Mean_Delta",
                "max",
            ),
        )
    )

    pivot_keys = [
        "Experiment",
        "Representation",
        "Target_Tokens",
        "MFW",
        "Culling",
        "FP_Analysis_Group",
    ]

    direction = (
        weighted_summary.pivot_table(
            index=pivot_keys,
            columns="Target_Group",
            values="Source_Weighted_Mean_Delta",
            aggfunc="mean",
        )
        .reset_index()
    )
    direction.columns.name = None

    for target in TARGET_GROUPS:
        if target not in direction.columns:
            direction[target] = np.nan

    direction["Core_Later_Minus_1646"] = (
        direction["CORE_LATER"]
        - direction["CORE_1646"]
    )
    direction["Control_Later_Minus_1646"] = (
        direction["CONTROL_LATER"]
        - direction["CONTROL_1646"]
    )

    direction["Core_Direction"] = np.select(
        [
            direction["Core_Later_Minus_1646"] > 0,
            direction["Core_Later_Minus_1646"] < 0,
        ],
        [
            "Closer_to_CORE_1646",
            "Closer_to_CORE_LATER",
        ],
        default="Tie_or_Missing",
    )

    direction["Control_Direction"] = np.select(
        [
            direction[
                "Control_Later_Minus_1646"
            ] > 0,
            direction[
                "Control_Later_Minus_1646"
            ] < 0,
        ],
        [
            "Closer_to_CONTROL_1646",
            "Closer_to_CONTROL_LATER",
        ],
        default="Tie_or_Missing",
    )

    summary_rows: list[dict[str, object]] = []

    for fp_group, group in direction.groupby(
        "FP_Analysis_Group"
    ):
        valid_core = group[
            group["Core_Direction"] != "Tie_or_Missing"
        ]
        valid_control = group[
            group["Control_Direction"] != "Tie_or_Missing"
        ]

        summary_rows.append(
            {
                "FP_Analysis_Group": fp_group,
                "Configuration_Count": len(group),
                "Core_Closer_1646_Count": int(
                    (
                        group["Core_Direction"]
                        == "Closer_to_CORE_1646"
                    ).sum()
                ),
                "Core_Closer_Later_Count": int(
                    (
                        group["Core_Direction"]
                        == "Closer_to_CORE_LATER"
                    ).sum()
                ),
                "Core_Closer_Later_Proportion": (
                    (
                        group["Core_Direction"]
                        == "Closer_to_CORE_LATER"
                    ).sum()
                    / len(valid_core)
                    if len(valid_core)
                    else np.nan
                ),
                "Median_Core_Later_Minus_1646": (
                    group[
                        "Core_Later_Minus_1646"
                    ].median()
                ),
                "Control_Closer_1646_Count": int(
                    (
                        group["Control_Direction"]
                        == "Closer_to_CONTROL_1646"
                    ).sum()
                ),
                "Control_Closer_Later_Count": int(
                    (
                        group["Control_Direction"]
                        == "Closer_to_CONTROL_LATER"
                    ).sum()
                ),
                "Control_Closer_Later_Proportion": (
                    (
                        group["Control_Direction"]
                        == "Closer_to_CONTROL_LATER"
                    ).sum()
                    / len(valid_control)
                    if len(valid_control)
                    else np.nan
                ),
                "Median_Control_Later_Minus_1646": (
                    group[
                        "Control_Later_Minus_1646"
                    ].median()
                ),
            }
        )

    direction_summary = pd.DataFrame(summary_rows)
    qc = pd.DataFrame(qc_rows)

    source_distances.to_csv(
        output_dir
        / "fp1648_source_level_distances.csv",
        index=False,
        encoding="utf-8-sig",
    )
    weighted_summary.to_csv(
        output_dir
        / "fp1648_source_weighted_distance_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    direction.to_csv(
        output_dir
        / "fp1648_source_weighted_direction_by_configuration.csv",
        index=False,
        encoding="utf-8-sig",
    )
    direction_summary.to_csv(
        output_dir
        / "fp1648_source_weighted_direction_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    qc.to_csv(
        output_dir
        / "fp1648_source_weighted_qc.csv",
        index=False,
        encoding="utf-8-sig",
    )

    distinct_configurations = (
        direction[
            [
                "Experiment",
                "MFW",
                "Culling",
            ]
        ]
        .drop_duplicates()
        .shape[0]
    )

    lines = [
        "FP1648 source-balanced robustness summary",
        "=" * 60,
        (
            "Distinct all-Crashaw configurations: "
            f"{distinct_configurations}"
        ),
        "",
        (
            "Each source poem is weighted equally after "
            "averaging across its contributing units."
        ),
        (
            "For pooled units, the pooled-unit distance is "
            "associated with each contributing source poem; "
            "this does not create independent observations."
        ),
        "",
    ]

    for _, row in direction_summary.iterrows():
        lines.extend(
            [
                f"FP group: {row['FP_Analysis_Group']}",
                (
                    "Core closer to later: "
                    f"{int(row['Core_Closer_Later_Count'])}/"
                    f"{int(row['Configuration_Count'])} "
                    f"({row['Core_Closer_Later_Proportion']:.1%})"
                ),
                (
                    "Median core Later-minus-1646 margin: "
                    f"{row['Median_Core_Later_Minus_1646']:.6f}"
                ),
                (
                    "Control closer to later: "
                    f"{int(row['Control_Closer_Later_Count'])}/"
                    f"{int(row['Configuration_Count'])} "
                    f"({row['Control_Closer_Later_Proportion']:.1%})"
                ),
                (
                    "Median control Later-minus-1646 margin: "
                    f"{row['Median_Control_Later_Minus_1646']:.6f}"
                ),
                "",
            ]
        )

    lines.append("QC warnings")
    lines.append("-" * 60)

    if warnings:
        lines.extend(f"- {warning}" for warning in warnings)
    else:
        lines.append("- None")

    if distinct_configurations == 24 and not warnings:
        lines.extend(
            [
                "",
                "SOURCE-BALANCED ROBUSTNESS QC PASSED",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "SOURCE-BALANCED ROBUSTNESS COMPLETED "
                "WITH WARNINGS",
            ]
        )

    summary_path = (
        output_dir
        / "fp1648_source_weighted_summary.txt"
    )
    summary_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\n".join(lines))
    print("")
    print(f"Outputs: {output_dir}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        ValueError,
        FileNotFoundError,
        OSError,
        pd.errors.ParserError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
