#!/usr/bin/env python3
"""
Summarise FP1648 robustness across four internal stylometry experiments:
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

EXPECTED_EXPERIMENTS = {
    "normalised_250",
    "normalised_500",
    "clean_unnormalised_250",
    "clean_unnormalised_500",
}

CRASHAW_TARGETS = [
    "CORE_1646",
    "CORE_LATER",
    "CONTROL_1646",
    "CONTROL_LATER",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Summarise FP1648 robustness across representation, "
            "unit size, MFW, and culling settings."
        )
    )
    parser.add_argument("--results-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def parse_experiment(name: str) -> tuple[str, int]:
    match = re.fullmatch(
        r"(normalised|clean_unnormalised)_(250|500)", name
    )
    if not match:
        raise ValueError(f"Unexpected experiment directory: {name}")
    representation = (
        "Normalised"
        if match.group(1) == "normalised"
        else "Cleaned_Unnormalised"
    )
    return representation, int(match.group(2))


def parse_mfw(name: str) -> int:
    match = re.fullmatch(r"mfw_(\d+)", name)
    if not match:
        raise ValueError(f"Could not parse MFW directory: {name}")
    return int(match.group(1))


def parse_culling(name: str) -> float:
    match = re.fullmatch(r"culling_(.+)", name)
    if not match:
        raise ValueError(f"Could not parse culling directory: {name}")
    return float(match.group(1).replace("_", "."))


def first_existing_column(frame: pd.DataFrame, candidates: list[str]) -> str:
    for column in candidates:
        if column in frame.columns:
            return column
    raise ValueError(
        "None of the required columns was found: " + ", ".join(candidates)
    )


def normalise_fp_group(value: object) -> str:
    text = "" if pd.isna(value) else str(value).strip()
    return text or "FP1648_ALL"


def load_distance_rows(results_root: Path) -> tuple[pd.DataFrame, list[str]]:
    rows: list[dict[str, object]] = []
    errors: list[str] = []

    experiment_dirs = [
        path
        for path in results_root.iterdir()
        if path.is_dir() and path.name in EXPECTED_EXPERIMENTS
    ]
    found_names = {path.name for path in experiment_dirs}
    missing_experiments = sorted(EXPECTED_EXPERIMENTS - found_names)
    if missing_experiments:
        errors.append(
            "Missing experiment directories: " + ", ".join(missing_experiments)
        )

    for experiment_dir in sorted(experiment_dirs):
        representation, target_tokens = parse_experiment(experiment_dir.name)
        analysis_root = experiment_dir / "all_crashaw_groups"
        if not analysis_root.exists():
            errors.append(f"Missing all_crashaw_groups: {analysis_root}")
            continue

        for path in sorted(
            analysis_root.glob(
                "mfw_*/culling_*/fp1648_distance_summary.csv"
            )
        ):
            try:
                mfw = parse_mfw(path.parent.parent.name)
                culling = parse_culling(path.parent.name)
                df = pd.read_csv(path, encoding="utf-8-sig")

                fp_group_col = first_existing_column(
                    df,
                    ["FP_Analysis_Group", "Analysis_Group", "FP_Group"],
                )
                target_col = first_existing_column(
                    df,
                    ["Target_Group", "Comparison_Group", "Detailed_Group"],
                )
                distance_col = first_existing_column(
                    df,
                    ["Mean_Of_Mean_Delta", "Mean_Delta", "Average_Delta"],
                )

                for _, row in df.iterrows():
                    rows.append(
                        {
                            "Experiment": experiment_dir.name,
                            "Representation": representation,
                            "Target_Tokens": target_tokens,
                            "MFW": mfw,
                            "Culling": culling,
                            "FP_Analysis_Group": normalise_fp_group(
                                row[fp_group_col]
                            ),
                            "Target_Group": str(row[target_col]).strip(),
                            "Mean_Delta": float(row[distance_col]),
                            "Source_File": str(path),
                        }
                    )
            except Exception as exc:
                errors.append(f"{path}: {exc}")

    distance = pd.DataFrame(rows)
    if distance.empty:
        raise ValueError(
            "No fp1648_distance_summary.csv data could be loaded."
        )
    return distance, errors


def build_nearest_targets(
    distance: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    subset = distance[distance["Target_Group"].isin(CRASHAW_TARGETS)].copy()
    if subset.empty:
        raise ValueError(
            "No CORE/CONTROL target groups were found in distance summaries."
        )

    keys = [
        "Experiment",
        "Representation",
        "Target_Tokens",
        "MFW",
        "Culling",
        "FP_Analysis_Group",
    ]

    nearest = (
        subset.sort_values(keys + ["Mean_Delta", "Target_Group"])
        .groupby(keys, as_index=False)
        .first()
        .rename(
            columns={
                "Target_Group": "Nearest_Target_Group",
                "Mean_Delta": "Nearest_Mean_Delta",
            }
        )
    )

    counts = (
        nearest.groupby(
            ["FP_Analysis_Group", "Nearest_Target_Group"],
            as_index=False,
        )
        .agg(Configuration_Count=("Experiment", "size"))
    )
    totals = counts.groupby("FP_Analysis_Group")[
        "Configuration_Count"
    ].transform("sum")
    counts["Configuration_Proportion"] = (
        counts["Configuration_Count"] / totals
    )
    return nearest, counts


def build_direction_tables(
    distance: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = [
        "Experiment",
        "Representation",
        "Target_Tokens",
        "MFW",
        "Culling",
        "FP_Analysis_Group",
    ]
    subset = distance[distance["Target_Group"].isin(CRASHAW_TARGETS)].copy()
    wide = (
        subset.pivot_table(
            index=keys,
            columns="Target_Group",
            values="Mean_Delta",
            aggfunc="mean",
        )
        .reset_index()
    )
    wide.columns.name = None
    for column in CRASHAW_TARGETS:
        if column not in wide.columns:
            wide[column] = np.nan

    # Positive means the 1646 group is closer.
    wide["Core_Later_Minus_1646"] = (
        wide["CORE_LATER"] - wide["CORE_1646"]
    )
    wide["Control_Later_Minus_1646"] = (
        wide["CONTROL_LATER"] - wide["CONTROL_1646"]
    )
    wide["Core_Direction"] = np.select(
        [
            wide["Core_Later_Minus_1646"] > 0,
            wide["Core_Later_Minus_1646"] < 0,
        ],
        ["Closer_to_CORE_1646", "Closer_to_CORE_LATER"],
        default="Tie_or_Missing",
    )
    wide["Control_Direction"] = np.select(
        [
            wide["Control_Later_Minus_1646"] > 0,
            wide["Control_Later_Minus_1646"] < 0,
        ],
        ["Closer_to_CONTROL_1646", "Closer_to_CONTROL_LATER"],
        default="Tie_or_Missing",
    )

    summary_rows: list[dict[str, object]] = []
    for fp_group, group in wide.groupby("FP_Analysis_Group"):
        valid_core = group[group["Core_Direction"] != "Tie_or_Missing"]
        valid_control = group[
            group["Control_Direction"] != "Tie_or_Missing"
        ]
        summary_rows.append(
            {
                "FP_Analysis_Group": fp_group,
                "Configuration_Count": len(group),
                "Core_Closer_1646_Count": int(
                    (group["Core_Direction"] == "Closer_to_CORE_1646").sum()
                ),
                "Core_Closer_Later_Count": int(
                    (group["Core_Direction"] == "Closer_to_CORE_LATER").sum()
                ),
                "Core_Closer_1646_Proportion": (
                    (
                        group["Core_Direction"] == "Closer_to_CORE_1646"
                    ).sum()
                    / len(valid_core)
                    if len(valid_core)
                    else np.nan
                ),
                "Median_Core_Later_Minus_1646": group[
                    "Core_Later_Minus_1646"
                ].median(),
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
                "Control_Closer_1646_Proportion": (
                    (
                        group["Control_Direction"]
                        == "Closer_to_CONTROL_1646"
                    ).sum()
                    / len(valid_control)
                    if len(valid_control)
                    else np.nan
                ),
                "Median_Control_Later_Minus_1646": group[
                    "Control_Later_Minus_1646"
                ].median(),
            }
        )
    return wide, pd.DataFrame(summary_rows)


def load_nearest_neighbour_rows(
    results_root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    proportion_rows: list[dict[str, object]] = []
    errors: list[str] = []

    for experiment_name in sorted(EXPECTED_EXPERIMENTS):
        experiment_dir = results_root / experiment_name
        if not experiment_dir.exists():
            continue
        representation, target_tokens = parse_experiment(experiment_name)
        analysis_root = experiment_dir / "all_crashaw_groups"

        for path in sorted(
            analysis_root.glob(
                "mfw_*/culling_*/delta_nearest_neighbours.csv"
            )
        ):
            try:
                mfw = parse_mfw(path.parent.parent.name)
                culling = parse_culling(path.parent.name)
                df = pd.read_csv(path, encoding="utf-8-sig")
                nearest_group_col = first_existing_column(
                    df,
                    [
                        "Nearest_Detailed_Group",
                        "Nearest_Analysis_Group",
                        "Nearest_Group",
                    ],
                )

                if "Analytical_Role" in df.columns:
                    fp = df[
                        df["Analytical_Role"]
                        .fillna("")
                        .astype(str)
                        .str.strip()
                        .eq("1648 First Publication")
                    ].copy()
                elif "Detailed_Group" in df.columns:
                    fp = df[
                        df["Detailed_Group"]
                        .fillna("")
                        .astype(str)
                        .str.startswith("FP1648")
                    ].copy()
                else:
                    raise ValueError("Could not identify FP1648 rows.")

                if fp.empty:
                    raise ValueError(
                        "No FP1648 nearest-neighbour rows found."
                    )

                counts = (
                    fp[nearest_group_col]
                    .fillna("")
                    .astype(str)
                    .str.strip()
                    .value_counts()
                )
                total = int(counts.sum())
                for nearest_group, count in counts.items():
                    proportion_rows.append(
                        {
                            "Experiment": experiment_name,
                            "Representation": representation,
                            "Target_Tokens": target_tokens,
                            "MFW": mfw,
                            "Culling": culling,
                            "Nearest_Detailed_Group": nearest_group,
                            "Nearest_Count": int(count),
                            "FP_Unit_Count": total,
                            "Nearest_Proportion": (
                                count / total if total else np.nan
                            ),
                            "Source_File": str(path),
                        }
                    )
            except Exception as exc:
                errors.append(f"{path}: {exc}")

    proportions = pd.DataFrame(proportion_rows)
    if proportions.empty:
        return proportions, pd.DataFrame(), errors

    summary = (
        proportions.groupby("Nearest_Detailed_Group", as_index=False)
        .agg(
            Configurations_Present=("Experiment", "size"),
            Mean_Nearest_Proportion=("Nearest_Proportion", "mean"),
            Median_Nearest_Proportion=("Nearest_Proportion", "median"),
            Maximum_Nearest_Proportion=("Nearest_Proportion", "max"),
        )
        .sort_values("Mean_Nearest_Proportion", ascending=False)
    )
    return proportions, summary, errors


def load_configuration_qc(
    results_root: Path,
) -> tuple[pd.DataFrame, list[str]]:
    frames: list[pd.DataFrame] = []
    errors: list[str] = []

    for experiment_name in sorted(EXPECTED_EXPERIMENTS):
        path = (
            results_root
            / experiment_name
            / "stylometry_configuration_summary.csv"
        )
        if not path.exists():
            errors.append(f"Missing configuration summary: {path}")
            continue
        try:
            df = pd.read_csv(path, encoding="utf-8-sig")
            representation, target_tokens = parse_experiment(experiment_name)
            df.insert(0, "Experiment", experiment_name)
            df.insert(1, "Representation", representation)
            df.insert(2, "Target_Tokens", target_tokens)
            if "Status" not in df.columns:
                df["Status"] = "Completed"
            else:
                df["Status"] = (
                    df["Status"].fillna("Completed").replace("", "Completed")
                )
            frames.append(df)
        except Exception as exc:
            errors.append(f"{path}: {exc}")

    if not frames:
        return pd.DataFrame(), errors
    return pd.concat(frames, ignore_index=True, sort=False), errors


def main_configuration_table(distance: pd.DataFrame) -> pd.DataFrame:
    return (
        distance[
            (distance["MFW"] == 100)
            & (distance["Culling"] == 50)
            & distance["Target_Group"].isin(CRASHAW_TARGETS)
        ]
        .sort_values(
            [
                "FP_Analysis_Group",
                "Target_Tokens",
                "Representation",
                "Mean_Delta",
            ]
        )
        .copy()
    )


def fmt_proportion(value: object) -> str:
    if pd.isna(value):
        return "NA"
    return f"{float(value):.1%}"


def main() -> int:
    args = parse_args()
    results_root = args.results_root.resolve()
    output_dir = args.output_dir.resolve()
    if not results_root.exists():
        raise FileNotFoundError(f"Results root not found: {results_root}")
    output_dir.mkdir(parents=True, exist_ok=True)

    distance, distance_errors = load_distance_rows(results_root)
    nearest, nearest_counts = build_nearest_targets(distance)
    direction, direction_summary = build_direction_tables(distance)
    (
        neighbour_proportions,
        neighbour_summary,
        neighbour_errors,
    ) = load_nearest_neighbour_rows(results_root)
    configuration_qc, qc_errors = load_configuration_qc(results_root)
    main_config = main_configuration_table(distance)

    outputs = {
        "fp1648_distance_all_configurations.csv": distance,
        "fp1648_nearest_target_by_configuration.csv": nearest,
        "fp1648_nearest_target_counts.csv": nearest_counts,
        "fp1648_direction_by_configuration.csv": direction,
        "fp1648_direction_summary.csv": direction_summary,
        "fp1648_nearest_neighbour_proportions.csv": neighbour_proportions,
        "fp1648_nearest_neighbour_summary.csv": neighbour_summary,
        "stylometry_configuration_qc.csv": configuration_qc,
        "main_configuration_comparison.csv": main_config,
    }

    for filename, frame in outputs.items():
        frame.to_csv(
            output_dir / filename,
            index=False,
            encoding="utf-8-sig",
        )

    all_errors = distance_errors + neighbour_errors + qc_errors
    completed_configs = 0
    skipped_configs = 0
    if not configuration_qc.empty:
        completed_configs = int(
            (
                configuration_qc["Status"].astype(str).str.casefold()
                == "completed"
            ).sum()
        )
        skipped_configs = int(
            (
                configuration_qc["Status"].astype(str).str.casefold()
                == "skipped"
            ).sum()
        )

    summary_lines = [
        "FP1648 robustness summary",
        "=" * 60,
        f"Distance rows loaded: {len(distance)}",
        (
            "Experiments represented: "
            + ", ".join(sorted(distance["Experiment"].unique()))
        ),
        (
            "Distinct all-Crashaw configurations: "
            + str(
                distance[["Experiment", "MFW", "Culling"]]
                .drop_duplicates()
                .shape[0]
            )
        ),
        f"Configuration rows marked Completed: {completed_configs}",
        f"Configuration rows marked Skipped: {skipped_configs}",
        "",
        "Direction summary",
        "-" * 60,
        (
            "Positive Later-minus-1646 values mean that "
            "the corresponding 1646 group is closer."
        ),
    ]

    for _, row in direction_summary.iterrows():
        summary_lines.extend(
            [
                "",
                f"FP group: {row['FP_Analysis_Group']}",
                (
                    "Core: closer to 1646 in "
                    f"{int(row['Core_Closer_1646_Count'])}/"
                    f"{int(row['Configuration_Count'])} configurations "
                    f"({fmt_proportion(row['Core_Closer_1646_Proportion'])})"
                ),
                (
                    "Core median Later-minus-1646 margin: "
                    f"{row['Median_Core_Later_Minus_1646']:.6f}"
                ),
                (
                    "Control: closer to 1646 in "
                    f"{int(row['Control_Closer_1646_Count'])}/"
                    f"{int(row['Configuration_Count'])} configurations "
                    f"({fmt_proportion(row['Control_Closer_1646_Proportion'])})"
                ),
                (
                    "Control median Later-minus-1646 margin: "
                    f"{row['Median_Control_Later_Minus_1646']:.6f}"
                ),
            ]
        )

    summary_lines.extend(["", "Nearest target-group counts", "-" * 60])
    for fp_group, group in nearest_counts.groupby("FP_Analysis_Group"):
        summary_lines.append(f"FP group: {fp_group}")
        for _, row in group.sort_values(
            "Configuration_Count", ascending=False
        ).iterrows():
            summary_lines.append(
                "- "
                f"{row['Nearest_Target_Group']}: "
                f"{int(row['Configuration_Count'])} "
                f"({row['Configuration_Proportion']:.1%})"
            )

    summary_lines.extend(["", "QC warnings", "-" * 60])
    if all_errors:
        summary_lines.extend(f"- {error}" for error in all_errors)
    else:
        summary_lines.append("- None")

    expected_configurations = 24
    actual_configurations = (
        distance[["Experiment", "MFW", "Culling"]]
        .drop_duplicates()
        .shape[0]
    )
    if actual_configurations != expected_configurations:
        summary_lines.append(
            "- Expected 24 all-Crashaw configurations "
            f"but found {actual_configurations}."
        )
    if skipped_configs:
        summary_lines.append(
            f"- {skipped_configs} stylometry configurations were marked Skipped."
        )

    if not all_errors and actual_configurations == expected_configurations:
        summary_lines.extend(["", "ROBUSTNESS AGGREGATION QC PASSED"])
    else:
        summary_lines.extend(
            ["", "ROBUSTNESS AGGREGATION COMPLETED WITH WARNINGS"]
        )

    summary_path = output_dir / "fp1648_robustness_summary.txt"
    summary_path.write_text(
        "\n".join(summary_lines) + "\n", encoding="utf-8"
    )

    print("\n".join(summary_lines))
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
