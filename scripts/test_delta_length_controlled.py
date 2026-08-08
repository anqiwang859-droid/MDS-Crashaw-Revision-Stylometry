#!/usr/bin/env python3
from __future__ import annotations

import re
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

STYLOMETRY_OUTPUT_DIR = (
    ROOT
    / "outputs"
    / "main_analysis"
    / "02_stylometry"
)

STATISTICS_OUTPUT_DIR = (
    ROOT
    / "outputs"
    / "main_analysis"
    / "03_statistics"
)

DISTANCE_OUTPUT = (
    STYLOMETRY_OUTPUT_DIR
    / "delta_length_controlled_distances.csv"
)

TEST_OUTPUT = (
    STATISTICS_OUTPUT_DIR
    / "delta_length_controlled_tests.csv"
)

CLUSTER_OUTPUT = (
    STATISTICS_OUTPUT_DIR
    / "delta_source_cluster_summary.csv"
)

LOO_OUTPUT = (
    STATISTICS_OUTPUT_DIR
    / "delta_source_balanced_leave_one_out.csv"
)

LOO_SUMMARY_OUTPUT = (
    STATISTICS_OUTPUT_DIR
    / "delta_source_balanced_leave_one_out_summary.csv"
)


RANDOM_SEED = 42
BOOTSTRAP_ITERATIONS = 30_000


CONFIGURATIONS = [
    {
        "Analysis": "500-target",
        "Target_Tokens": 500,
        "Length_Control": (
            "Target; variable actual length"
        ),
        "Delta_Path": (
            STYLOMETRY_OUTPUT_DIR
            / "delta_500_target_pair_distances.csv"
        ),
        "Manifest_Path": (
            ROOT
            / "outputs"
            / "internal_stylometry_fp1648"
            / "normalised_500"
            / "combined_unit_manifest.csv"
        ),
    },
    {
        "Analysis": "Exact-250",
        "Target_Tokens": 250,
        "Length_Control": "Exact",
        "Delta_Path": (
            STYLOMETRY_OUTPUT_DIR
            / "delta_exact_250_pair_distances.csv"
        ),
        "Manifest_Path": (
            ROOT
            / "outputs"
            / "internal_stylometry_fp1648"
            / "normalised_exact_250"
            / "combined_unit_manifest.csv"
        ),
    },
    {
        "Analysis": "Exact-500",
        "Target_Tokens": 500,
        "Length_Control": "Exact",
        "Delta_Path": (
            STYLOMETRY_OUTPUT_DIR
            / "delta_exact_500_pair_distances.csv"
        ),
        "Manifest_Path": (
            ROOT
            / "outputs"
            / "internal_stylometry_fp1648"
            / "normalised_exact_500"
            / "combined_unit_manifest.csv"
        ),
    },
]


ROLE_MAP = {
    "Core Revised Pair": "Revised",
    "Unchanged Control": "Control",
}


def clean(value: Any) -> str:
    if pd.isna(value):
        return ""

    return str(value).strip()


def canonical_source_cluster(
    value: Any,
) -> str:
    """
    Standardise a source-poem ID list.

    CRA002 | CRA047 and CRA047; CRA002
    are treated as the same source cluster.
    """
    ids = [
        item.strip()
        for item in re.split(
            r"\s*[|;,]\s*",
            clean(value),
        )
        if item.strip()
    ]

    return " | ".join(
        sorted(set(ids))
    )


def cliffs_delta(
    revised: np.ndarray,
    control: np.ndarray,
) -> float:
    greater = 0
    lower = 0

    for value in revised:
        greater += int(
            np.sum(value > control)
        )

        lower += int(
            np.sum(value < control)
        )

    return (
        greater - lower
    ) / (
        len(revised) * len(control)
    )


def effect_magnitude(
    value: float,
) -> str:
    absolute = abs(value)

    if absolute < 0.147:
        return "Negligible"

    if absolute < 0.330:
        return "Small"

    if absolute < 0.474:
        return "Medium"

    return "Large"


def exact_permutation(
    revised: np.ndarray,
    control: np.ndarray,
) -> tuple[float, float, int]:
    """
    Enumerate every possible allocation of observations
    to groups of the observed sizes.
    """
    combined = np.concatenate(
        [revised, control]
    )

    revised_n = len(revised)
    total_n = len(combined)

    observed = (
        revised.mean()
        - control.mean()
    )

    all_indices = set(
        range(total_n)
    )

    two_sided_extreme = 0
    directional_extreme = 0
    permutation_count = 0

    for revised_indices in combinations(
        range(total_n),
        revised_n,
    ):
        revised_indices = list(
            revised_indices
        )

        revised_set = set(
            revised_indices
        )

        control_indices = list(
            all_indices - revised_set
        )

        difference = (
            combined[
                revised_indices
            ].mean()
            - combined[
                control_indices
            ].mean()
        )

        if (
            abs(difference)
            >= abs(observed) - 1e-15
        ):
            two_sided_extreme += 1

        if difference >= observed - 1e-15:
            directional_extreme += 1

        permutation_count += 1

    return (
        two_sided_extreme
        / permutation_count,
        directional_extreme
        / permutation_count,
        permutation_count,
    )


def bootstrap_mean_ci(
    revised: np.ndarray,
    control: np.ndarray,
    seed: int,
) -> tuple[float, float]:
    rng = np.random.default_rng(
        seed
    )

    differences = np.empty(
        BOOTSTRAP_ITERATIONS,
        dtype=float,
    )

    for index in range(
        BOOTSTRAP_ITERATIONS
    ):
        revised_sample = rng.choice(
            revised,
            size=len(revised),
            replace=True,
        )

        control_sample = rng.choice(
            control,
            size=len(control),
            replace=True,
        )

        differences[index] = (
            revised_sample.mean()
            - control_sample.mean()
        )

    lower, upper = np.percentile(
        differences,
        [2.5, 97.5],
    )

    return (
        float(lower),
        float(upper),
    )


def analyse_values(
    revised: np.ndarray,
    control: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    if len(revised) < 2:
        raise ValueError(
            "Revised group has fewer than two observations."
        )

    if len(control) < 2:
        raise ValueError(
            "Control group has fewer than two observations."
        )

    (
        two_sided_p,
        directional_p,
        permutation_count,
    ) = exact_permutation(
        revised,
        control,
    )

    ci_lower, ci_upper = (
        bootstrap_mean_ci(
            revised,
            control,
            seed,
        )
    )

    effect = cliffs_delta(
        revised,
        control,
    )

    mean_difference = (
        revised.mean()
        - control.mean()
    )

    return {
        "Revised_N":
            len(revised),
        "Control_N":
            len(control),
        "Revised_Mean":
            float(revised.mean()),
        "Control_Mean":
            float(control.mean()),
        "Mean_Difference":
            float(mean_difference),
        "Mean_Difference_CI95_Lower":
            ci_lower,
        "Mean_Difference_CI95_Upper":
            ci_upper,
        "Revised_Median":
            float(np.median(revised)),
        "Control_Median":
            float(np.median(control)),
        "Median_Difference":
            float(
                np.median(revised)
                - np.median(control)
            ),
        "Exact_Permutation_P_Two_Sided":
            two_sided_p,
        "Exact_Permutation_P_Revised_Greater":
            directional_p,
        "Exact_Permutation_Count":
            permutation_count,
        "Cliffs_Delta":
            effect,
        "Cliffs_Delta_Magnitude":
            effect_magnitude(effect),
        "Direction_Revised_Greater":
            mean_difference > 0,
    }


def load_pair_metadata(
    manifest_path: Path,
    selected_pair_ids: set[str],
) -> pd.DataFrame:
    manifest = pd.read_csv(
        manifest_path,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
    )

    required = {
        "Unit_Pair_ID",
        "Analytical_Role",
        "Source_Poem_IDs",
        "Source_Titles",
        "Unit_Type",
        "Token_Count",
    }

    missing = (
        required
        - set(manifest.columns)
    )

    if missing:
        raise ValueError(
            f"{manifest_path} is missing columns: "
            + ", ".join(sorted(missing))
        )

    for column in manifest.columns:
        manifest[column] = (
            manifest[column]
            .astype(str)
            .str.strip()
        )

    # The combined manifest may also contain
    # 1648-first-publication units. Only retain
    # pair IDs that occur in the current Delta file.
    manifest = manifest[
        manifest["Unit_Pair_ID"].isin(
            selected_pair_ids
        )
    ].copy()

    if manifest.empty:
        raise ValueError(
            "No manifest rows matched the "
            "current Delta pair IDs."
        )

    matched_pair_ids = set(
        manifest["Unit_Pair_ID"]
    )

    missing_pair_ids = sorted(
        selected_pair_ids
        - matched_pair_ids
    )

    if missing_pair_ids:
        raise ValueError(
            "Delta pair IDs missing from manifest: "
            + ", ".join(missing_pair_ids)
        )

    manifest["Token_Count"] = (
        pd.to_numeric(
            manifest["Token_Count"],
            errors="coerce",
        )
    )

    if manifest[
        "Token_Count"
    ].isna().any():
        raise ValueError(
            f"{manifest_path} contains "
            "non-numeric Token_Count values."
        )

    role_counts = (
        manifest.groupby(
            "Unit_Pair_ID"
        )["Analytical_Role"]
        .nunique()
    )

    inconsistent_roles = (
        role_counts[
            role_counts != 1
        ]
    )

    if not inconsistent_roles.empty:
        raise ValueError(
            "Inconsistent role labels:\n"
            + inconsistent_roles.to_string()
        )

    source_counts = (
        manifest.groupby(
            "Unit_Pair_ID"
        )["Source_Poem_IDs"]
        .apply(
            lambda values:
                len(
                    {
                        canonical_source_cluster(
                            value
                        )
                        for value in values
                    }
                )
        )
    )

    inconsistent_sources = (
        source_counts[
            source_counts != 1
        ]
    )

    if not inconsistent_sources.empty:
        raise ValueError(
            "Source IDs differ across versions:\n"
            + inconsistent_sources.to_string()
        )

    metadata = (
        manifest.groupby(
            "Unit_Pair_ID",
            as_index=False,
        )
        .agg(
            Analytical_Role=(
                "Analytical_Role",
                "first",
            ),
            Source_Poem_IDs=(
                "Source_Poem_IDs",
                "first",
            ),
            Source_Titles=(
                "Source_Titles",
                "first",
            ),
            Unit_Type=(
                "Unit_Type",
                lambda values:
                    " | ".join(
                        dict.fromkeys(values)
                    ),
            ),
            Minimum_Tokens=(
                "Token_Count",
                "min",
            ),
            Maximum_Tokens=(
                "Token_Count",
                "max",
            ),
        )
    )

    metadata[
        "Source_Cluster_ID"
    ] = metadata[
        "Source_Poem_IDs"
    ].apply(
        canonical_source_cluster
    )

    metadata[
        "Analysis_Group"
    ] = metadata[
        "Analytical_Role"
    ].map(
        ROLE_MAP
    )

    if metadata[
        "Analysis_Group"
    ].isna().any():
        problems = metadata.loc[
            metadata[
                "Analysis_Group"
            ].isna(),
            [
                "Unit_Pair_ID",
                "Analytical_Role",
            ],
        ]

        raise ValueError(
            "Unknown role labels:\n"
            + problems.to_string(
                index=False
            )
        )

    return metadata


def load_configuration(
    configuration: dict[str, Any],
) -> pd.DataFrame:
    delta_path = configuration[
        "Delta_Path"
    ]

    manifest_path = configuration[
        "Manifest_Path"
    ]

    for path in [
        delta_path,
        manifest_path,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file missing: {path}"
            )

    delta = pd.read_csv(
        delta_path,
        encoding="utf-8-sig",
    )

    required_delta = {
        "Unit_Pair_ID",
        "Matched_Pair_Delta",
    }

    missing_delta = (
        required_delta
        - set(delta.columns)
    )

    if missing_delta:
        raise ValueError(
            f"{delta_path} is missing columns: "
            + ", ".join(
                sorted(missing_delta)
            )
        )

    delta[
        "Unit_Pair_ID"
    ] = (
        delta[
            "Unit_Pair_ID"
        ]
        .astype(str)
        .str.strip()
    )

    delta[
        "Matched_Pair_Delta"
    ] = pd.to_numeric(
        delta[
            "Matched_Pair_Delta"
        ],
        errors="coerce",
    )

    if delta[
        "Matched_Pair_Delta"
    ].isna().any():
        raise ValueError(
            f"{delta_path} contains "
            "missing Delta values."
        )

    if delta[
        "Unit_Pair_ID"
    ].duplicated().any():
        raise ValueError(
            f"{delta_path} contains "
            "duplicate pair IDs."
        )

    metadata = load_pair_metadata(
        manifest_path,
        set(delta["Unit_Pair_ID"]),
    )

    columns_to_remove = [
        "Analytical_Role",
        "Analysis_Group",
        "Source_Poem_IDs",
        "Source_Titles",
        "Unit_Type",
        "Minimum_Tokens",
        "Maximum_Tokens",
        "Source_Cluster_ID",
    ]

    delta = delta.drop(
        columns=[
            column
            for column
            in columns_to_remove
            if column in delta.columns
        ]
    )

    result = delta.merge(
        metadata,
        on="Unit_Pair_ID",
        how="left",
        validate="one_to_one",
    )

    if result[
        "Analysis_Group"
    ].isna().any():
        missing_ids = result.loc[
            result[
                "Analysis_Group"
            ].isna(),
            "Unit_Pair_ID",
        ].tolist()

        raise ValueError(
            "No metadata found for pair IDs: "
            f"{missing_ids}"
        )

    # Standardised Delta files may already contain
    # these configuration columns. Remove them before
    # inserting the authoritative values for this run.
    configuration_columns = [
        "Analysis",
        "Target_Tokens",
        "Length_Control",
    ]

    result = result.drop(
        columns=[
            column
            for column in configuration_columns
            if column in result.columns
        ]
    )

    result.insert(
        0,
        "Analysis",
        configuration["Analysis"],
    )

    result.insert(
        1,
        "Target_Tokens",
        configuration[
            "Target_Tokens"
        ],
    )

    result.insert(
        2,
        "Length_Control",
        configuration[
            "Length_Control"
        ],
    )

    return result


def make_source_clusters(
    frame: pd.DataFrame,
    aggregation: str,
) -> pd.DataFrame:
    if aggregation not in {
        "mean",
        "median",
    }:
        raise ValueError(
            f"Unsupported aggregation: {aggregation}"
        )

    clusters = (
        frame.groupby(
            [
                "Analysis",
                "Target_Tokens",
                "Length_Control",
                "Analysis_Group",
                "Source_Cluster_ID",
            ],
            as_index=False,
        )
        .agg(
            Cluster_Delta=(
                "Matched_Pair_Delta",
                aggregation,
            ),
            Unit_Count=(
                "Unit_Pair_ID",
                "nunique",
            ),
            Unit_Pair_IDs=(
                "Unit_Pair_ID",
                lambda values:
                    " | ".join(
                        sorted(
                            set(values)
                        )
                    ),
            ),
        )
    )

    clusters[
        "Source_Aggregation"
    ] = aggregation.capitalize()

    return clusters


def main() -> None:
    distance_frames = []
    test_records = []
    cluster_frames = []
    loo_records = []

    for configuration_index, configuration in enumerate(
        CONFIGURATIONS
    ):
        frame = load_configuration(
            configuration
        )

        distance_frames.append(
            frame
        )

        revised = frame.loc[
            frame[
                "Analysis_Group"
            ].eq("Revised"),
            "Matched_Pair_Delta",
        ].to_numpy(dtype=float)

        control = frame.loc[
            frame[
                "Analysis_Group"
            ].eq("Control"),
            "Matched_Pair_Delta",
        ].to_numpy(dtype=float)

        unit_result = analyse_values(
            revised,
            control,
            RANDOM_SEED
            + configuration_index,
        )

        test_records.append(
            {
                "Analysis":
                    configuration["Analysis"],
                "Target_Tokens":
                    configuration[
                        "Target_Tokens"
                    ],
                "Length_Control":
                    configuration[
                        "Length_Control"
                    ],
                "Analysis_Level":
                    "Unit level",
                "Source_Aggregation":
                    "None",
                **unit_result,
            }
        )

        for aggregation_index, aggregation in enumerate(
            ["mean", "median"]
        ):
            clusters = make_source_clusters(
                frame,
                aggregation,
            )

            cluster_frames.append(
                clusters
            )

            revised_clusters = (
                clusters.loc[
                    clusters[
                        "Analysis_Group"
                    ].eq("Revised"),
                    "Cluster_Delta",
                ]
                .to_numpy(dtype=float)
            )

            control_clusters = (
                clusters.loc[
                    clusters[
                        "Analysis_Group"
                    ].eq("Control"),
                    "Cluster_Delta",
                ]
                .to_numpy(dtype=float)
            )

            source_result = analyse_values(
                revised_clusters,
                control_clusters,
                RANDOM_SEED
                + 100
                + configuration_index * 10
                + aggregation_index,
            )

            test_records.append(
                {
                    "Analysis":
                        configuration[
                            "Analysis"
                        ],
                    "Target_Tokens":
                        configuration[
                            "Target_Tokens"
                        ],
                    "Length_Control":
                        configuration[
                            "Length_Control"
                        ],
                    "Analysis_Level":
                        "Source balanced",
                    "Source_Aggregation":
                        aggregation.capitalize(),
                    **source_result,
                }
            )

            if aggregation != "mean":
                continue

            for omitted_index, omitted in (
                clusters.reset_index(
                    drop=True
                ).iterrows()
            ):
                omission_mask = (
                    clusters[
                        "Analysis_Group"
                    ].eq(
                        omitted[
                            "Analysis_Group"
                        ]
                    )
                    &
                    clusters[
                        "Source_Cluster_ID"
                    ].eq(
                        omitted[
                            "Source_Cluster_ID"
                        ]
                    )
                )

                subset = clusters[
                    ~omission_mask
                ].copy()

                revised_loo = (
                    subset.loc[
                        subset[
                            "Analysis_Group"
                        ].eq("Revised"),
                        "Cluster_Delta",
                    ]
                    .to_numpy(dtype=float)
                )

                control_loo = (
                    subset.loc[
                        subset[
                            "Analysis_Group"
                        ].eq("Control"),
                        "Cluster_Delta",
                    ]
                    .to_numpy(dtype=float)
                )

                loo_result = analyse_values(
                    revised_loo,
                    control_loo,
                    RANDOM_SEED
                    + 1000
                    + configuration_index * 100
                    + omitted_index,
                )

                loo_records.append(
                    {
                        "Analysis":
                            configuration[
                                "Analysis"
                            ],
                        "Omitted_Group":
                            omitted[
                                "Analysis_Group"
                            ],
                        "Omitted_Source_Cluster":
                            omitted[
                                "Source_Cluster_ID"
                            ],
                        "Omitted_Unit_Count":
                            omitted[
                                "Unit_Count"
                            ],
                        **loo_result,
                    }
                )

    distances = pd.concat(
        distance_frames,
        ignore_index=True,
    )

    tests = pd.DataFrame(
        test_records
    )

    clusters = pd.concat(
        cluster_frames,
        ignore_index=True,
    )

    loo = pd.DataFrame(
        loo_records
    )

    loo_summary = (
        loo.groupby(
            "Analysis",
            as_index=False,
        )
        .agg(
            LOO_Runs=(
                "Omitted_Source_Cluster",
                "count",
            ),
            Minimum_Mean_Difference=(
                "Mean_Difference",
                "min",
            ),
            Maximum_Mean_Difference=(
                "Mean_Difference",
                "max",
            ),
            All_Mean_Differences_Positive=(
                "Mean_Difference",
                lambda values:
                    bool(
                        (
                            values > 0
                        ).all()
                    ),
            ),
            Minimum_Cliffs_Delta=(
                "Cliffs_Delta",
                "min",
            ),
            Maximum_Cliffs_Delta=(
                "Cliffs_Delta",
                "max",
            ),
            Maximum_Exact_P=(
                "Exact_Permutation_P_Two_Sided",
                "max",
            ),
            Runs_With_P_Under_0_05=(
                "Exact_Permutation_P_Two_Sided",
                lambda values:
                    int(
                        (
                            values < 0.05
                        ).sum()
                    ),
            ),
        )
    )

    STYLOMETRY_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    STATISTICS_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    distances.to_csv(
        DISTANCE_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    tests.to_csv(
        TEST_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    clusters.to_csv(
        CLUSTER_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    loo.to_csv(
        LOO_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    loo_summary.to_csv(
        LOO_SUMMARY_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    display_columns = [
        "Analysis",
        "Length_Control",
        "Analysis_Level",
        "Source_Aggregation",
        "Revised_N",
        "Control_N",
        "Revised_Mean",
        "Control_Mean",
        "Mean_Difference",
        "Mean_Difference_CI95_Lower",
        "Mean_Difference_CI95_Upper",
        "Exact_Permutation_P_Two_Sided",
        "Exact_Permutation_P_Revised_Greater",
        "Cliffs_Delta",
        "Cliffs_Delta_Magnitude",
        "Direction_Revised_Greater",
    ]

    print("\nLENGTH-CONTROLLED DELTA TESTS")
    print("=" * 150)

    print(
        tests[
            display_columns
        ].to_string(index=False)
    )

    print("\nREPEATED SOURCE CLUSTERS")
    print("=" * 150)

    repeated = clusters[
        clusters["Unit_Count"] > 1
    ]

    if repeated.empty:
        print(
            "No source cluster appears in "
            "multiple paired units."
        )
    else:
        print(
            repeated[
                [
                    "Analysis",
                    "Source_Aggregation",
                    "Analysis_Group",
                    "Source_Cluster_ID",
                    "Cluster_Delta",
                    "Unit_Count",
                    "Unit_Pair_IDs",
                ]
            ].to_string(index=False)
        )

    print("\nSOURCE-BALANCED LOO SUMMARY")
    print("=" * 150)

    print(
        loo_summary.to_string(
            index=False
        )
    )

    print("\nOutputs:")
    print(DISTANCE_OUTPUT)
    print(TEST_OUTPUT)
    print(CLUSTER_OUTPUT)
    print(LOO_OUTPUT)
    print(LOO_SUMMARY_OUTPUT)


if __name__ == "__main__":
    main()
