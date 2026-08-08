#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

BASE_DIR = (
    ROOT
    / "outputs"
    / "main_analysis"
    / "05_close_reading"
)

INDEX_PATH = (
    BASE_DIR
    / "close_reading_evidence_index.csv"
)

CASE_MANIFEST_PATH = (
    BASE_DIR
    / "close_reading_case_manifest.csv"
)

ALIGNMENT_PATH = (
    BASE_DIR
    / "qa"
    / "pair_alignment_summary.csv"
)

MANIFEST_PATH = (
    ROOT
    / "outputs"
    / "cross_author_stylometry"
    / "normalised_exact_500"
    / "cross_author_exact_500_manifest.csv"
)

ZSCORE_PATH = (
    ROOT
    / "outputs"
    / "cross_author_stylometry"
    / "normalised_exact_500"
    / "mfw_100"
    / "culling_50_0"
    / "zscore_matrix.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "primary_summary"
)

OVERVIEW_OUTPUT = (
    OUTPUT_DIR
    / "primary_close_reading_quantitative_overview.csv"
)

PAIR_FEATURE_OUTPUT = (
    OUTPUT_DIR
    / "primary_pair_top_feature_contributions.csv"
)

PAIR_VOCAB_OUTPUT = (
    OUTPUT_DIR
    / "primary_pair_top_vocabulary_changes.csv"
)

PAIR_OPERATION_OUTPUT = (
    OUTPUT_DIR
    / "primary_pair_operation_summary.csv"
)

FP_ASSIGNMENT_OUTPUT = (
    OUTPUT_DIR
    / "primary_fp_feature_set_assignments.csv"
)

FP_FEATURE_OUTPUT = (
    OUTPUT_DIR
    / "primary_fp_group_preference_feature_contributions.csv"
)


METADATA_COLUMNS = {
    "Unit_ID",
    "Document_ID",
    "Text_ID",
    "ID",
    "Unit_Pair_ID",
    "Author_ID",
    "Author_Name",
    "Analytical_Role",
    "Version",
    "Detailed_Group",
    "Source_Group",
    "Source_Category",
    "Source_Category_Assignment",
    "Source_Poem_IDs",
    "Source_Titles",
    "Output_File",
    "Parent_Output_File",
    "Token_Count",
    "Actual_File_Tokens",
    "Work_ID",
    "Is_Paired",
    "Include_PCA",
    "Include_Delta",
}


def resolve_path(value: object) -> Path:
    path = Path(str(value))

    if not path.is_absolute():
        path = ROOT / path

    return path


def find_id_column(
    frame: pd.DataFrame,
) -> str:
    for column in [
        "Unit_ID",
        "Document_ID",
        "Text_ID",
        "ID",
    ]:
        if column in frame.columns:
            return column

    raise ValueError(
        "Could not identify ID column. "
        f"Columns: {frame.columns.tolist()}"
    )


def identify_features(
    frame: pd.DataFrame,
) -> list[str]:
    features = []

    for column in frame.columns:
        if column in METADATA_COLUMNS:
            continue

        if str(column).startswith(
            "Unnamed:"
        ):
            continue

        numeric = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

        if numeric.notna().all():
            features.append(
                str(column)
            )

    if len(features) != 73:
        raise ValueError(
            "Expected 73 primary features, "
            f"found {len(features)}."
        )

    return features


def target_family(group: object) -> str:
    text = str(group)

    if text.startswith("COMP_"):
        return "Comparison Author"

    if text.startswith("CRA_"):
        return "Crashaw"

    return "Other"


def pairwise_feature_distance(
    source: pd.DataFrame,
    target: pd.DataFrame,
    features: list[str],
) -> pd.Series:
    source_values = (
        source[features]
        .apply(
            pd.to_numeric,
            errors="raise",
        )
        .to_numpy(dtype=float)
    )

    target_values = (
        target[features]
        .apply(
            pd.to_numeric,
            errors="raise",
        )
        .to_numpy(dtype=float)
    )

    differences = np.abs(
        source_values[
            :,
            np.newaxis,
            :,
        ]
        - target_values[
            np.newaxis,
            :,
            :,
        ]
    )

    mean_by_feature = (
        differences.mean(
            axis=(0, 1)
        )
    )

    return pd.Series(
        mean_by_feature,
        index=features,
    )


def alignment_classification(
    row: pd.Series,
) -> str:
    case_id = str(
        row["Case_ID"]
    )

    equal_rate = float(
        row["Equal_Token_Rate"]
    )

    changed_features = int(
        row[
            "Changed_Primary_Features"
        ]
    )

    if case_id == "CTRL_P003":
        return (
            "Fixed-window alignment artifact risk"
        )

    if equal_rate >= 0.98:
        return "Near-identical control"

    if changed_features == 0:
        return (
            "Textual changes outside retained "
            "MFW feature space"
        )

    if equal_rate < 0.93:
        return "Substantial textual revision"

    return "Moderate textual variation"


def main() -> None:
    required = [
        INDEX_PATH,
        CASE_MANIFEST_PATH,
        ALIGNMENT_PATH,
        MANIFEST_PATH,
        ZSCORE_PATH,
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    index = pd.read_csv(
        INDEX_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    case_manifest = pd.read_csv(
        CASE_MANIFEST_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    quantitative_columns = [
        "Case_ID",
        "Mean_Closeness_Advantage",
        "Authors_Moved_Closer",
        "Authors_Total",
        "Shift_Direction",
        "Crashaw_Nearest_Count",
        "Comparison_Author_Nearest_Count",
        "Family_Stability_Rate",
        "Modal_Nearest_Family",
        "Modal_Nearest_Group",
    ]

    missing_quantitative_columns = (
        set(quantitative_columns)
        - set(case_manifest.columns)
    )

    if missing_quantitative_columns:
        raise ValueError(
            "Case manifest missing columns: "
            + ", ".join(
                sorted(
                    missing_quantitative_columns
                )
            )
        )

    duplicated_case_ids = (
        case_manifest["Case_ID"]
        .duplicated()
    )

    if duplicated_case_ids.any():
        raise ValueError(
            "Duplicate Case_ID values in case manifest: "
            + ", ".join(
                case_manifest.loc[
                    duplicated_case_ids,
                    "Case_ID",
                ]
                .astype(str)
                .tolist()
            )
        )

    index = index.merge(
        case_manifest[
            quantitative_columns
        ],
        on="Case_ID",
        how="left",
        validate="one_to_one",
    )

    pair_metric_missing = (
        index["Case_Type"]
        .isin(
            [
                "Revised Pair",
                "Control Pair",
            ]
        )
        & index[
            "Mean_Closeness_Advantage"
        ].isna()
    )

    if pair_metric_missing.any():
        raise ValueError(
            "Missing pair-level quantitative metrics for: "
            + ", ".join(
                index.loc[
                    pair_metric_missing,
                    "Case_ID",
                ]
                .astype(str)
                .tolist()
            )
        )

    primary = index[
        index["Priority"].eq("Primary")
    ].copy()

    expected_primary_manifest_path = (
        ROOT
        / "outputs"
        / "main_analysis"
        / "05_close_reading"
        / "close_reading_primary_cases.csv"
    )

    if not expected_primary_manifest_path.exists():
        raise FileNotFoundError(
            expected_primary_manifest_path
        )

    expected_primary_manifest = pd.read_csv(
        expected_primary_manifest_path,
        encoding="utf-8-sig",
        low_memory=False,
    )

    expected_primary_case_count = len(
        expected_primary_manifest
    )

    if len(primary) != expected_primary_case_count:
        raise ValueError(
            f"Expected {expected_primary_case_count} "
            f"primary cases, found {len(primary)}."
        )

    observed_primary_ids = set(
        primary["Case_ID"]
        .astype(str)
    )

    expected_primary_ids = set(
        expected_primary_manifest[
            "Case_ID"
        ]
        .astype(str)
    )

    if observed_primary_ids != expected_primary_ids:
        raise ValueError(
            "Primary case IDs differ between "
            "the evidence index and primary "
            "case manifest. "
            f"Missing: "
            f"{sorted(expected_primary_ids - observed_primary_ids)}; "
            f"Unexpected: "
            f"{sorted(observed_primary_ids - expected_primary_ids)}."
        )

    alignment = pd.read_csv(
        ALIGNMENT_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    manifest = pd.read_csv(
        MANIFEST_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    zscore = pd.read_csv(
        ZSCORE_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    id_column = find_id_column(
        zscore
    )

    zscore = zscore.set_index(
        id_column,
        drop=False,
    )

    features = identify_features(
        zscore
    )

    overview_records = []
    pair_feature_records = []
    pair_vocab_records = []
    pair_operation_records = []
    fp_assignment_records = []
    fp_feature_records = []

    for _, case in (
        primary.sort_values(
            "Selection_Order"
        )
        .iterrows()
    ):
        case_id = str(
            case["Case_ID"]
        )

        case_dir = resolve_path(
            case["Evidence_Directory"]
        )

        if case["Case_Type"] in {
            "Revised Pair",
            "Control Pair",
        }:
            alignment_row = alignment[
                alignment["Case_ID"]
                .eq(case_id)
            ]

            if len(alignment_row) != 1:
                raise ValueError(
                    f"{case_id}: expected one "
                    "alignment row."
                )

            alignment_row = (
                alignment_row.iloc[0]
            )

            contribution_path = (
                case_dir
                / "primary_feature_cross_author_contributions.csv"
            )

            vocabulary_path = (
                case_dir
                / "full_vocabulary_count_differences.csv"
            )

            operation_path = (
                case_dir
                / "token_sequence_differences.csv"
            )

            for path in [
                contribution_path,
                vocabulary_path,
                operation_path,
            ]:
                if not path.exists():
                    raise FileNotFoundError(
                        path
                    )

            contributions = pd.read_csv(
                contribution_path,
                encoding="utf-8-sig",
            )

            vocabulary = pd.read_csv(
                vocabulary_path,
                encoding="utf-8-sig",
            )

            operations = pd.read_csv(
                operation_path,
                encoding="utf-8-sig",
            )

            positive = (
                contributions[
                    contributions[
                        "Contribution_To_Overall_Closeness"
                    ].gt(0)
                ]
                .sort_values(
                    "Contribution_To_Overall_Closeness",
                    ascending=False,
                )
                .head(10)
            )

            negative = (
                contributions[
                    contributions[
                        "Contribution_To_Overall_Closeness"
                    ].lt(0)
                ]
                .sort_values(
                    "Contribution_To_Overall_Closeness",
                    ascending=True,
                )
                .head(10)
            )

            for direction, frame in [
                (
                    "Later closer",
                    positive,
                ),
                (
                    "Later farther",
                    negative,
                ),
            ]:
                for rank, (
                    _,
                    row,
                ) in enumerate(
                    frame.iterrows(),
                    start=1,
                ):
                    pair_feature_records.append(
                        {
                            "Selection_Order":
                                case[
                                    "Selection_Order"
                                ],
                            "Case_ID":
                                case_id,
                            "Case_Label":
                                case[
                                    "Case_Label"
                                ],
                            "Direction":
                                direction,
                            "Rank": rank,
                            "Feature":
                                row["Feature"],
                            "Contribution":
                                row[
                                    "Contribution_To_Overall_Closeness"
                                ],
                            "RF_1646":
                                row["RF_1646"],
                            "RF_Later":
                                row["RF_Later"],
                            "RF_Difference":
                                row[
                                    "RF_Difference_Later_Minus_1646"
                                ],
                            "Z_1646":
                                row["Z_1646"],
                            "Z_Later":
                                row["Z_Later"],
                        }
                    )

            if not vocabulary.empty:
                vocabulary = (
                    vocabulary.sort_values(
                        [
                            "Absolute_Count_Difference",
                            "Token",
                        ],
                        ascending=[
                            False,
                            True,
                        ],
                    )
                    .head(15)
                )

                for rank, (
                    _,
                    row,
                ) in enumerate(
                    vocabulary.iterrows(),
                    start=1,
                ):
                    pair_vocab_records.append(
                        {
                            "Selection_Order":
                                case[
                                    "Selection_Order"
                                ],
                            "Case_ID":
                                case_id,
                            "Rank": rank,
                            "Token":
                                row["Token"],
                            "Count_1646":
                                row[
                                    "Count_1646"
                                ],
                            "Count_Later":
                                row[
                                    "Count_Later"
                                ],
                            "Difference":
                                row[
                                    "Count_Difference"
                                ],
                            "Retained_Primary_Feature":
                                row[
                                    "Retained_Primary_Feature"
                                ],
                        }
                    )

            operation_counts = (
                operations[
                    "Operation"
                ]
                .value_counts()
            )

            for operation in [
                "replace",
                "insert",
                "delete",
            ]:
                pair_operation_records.append(
                    {
                        "Selection_Order":
                            case[
                                "Selection_Order"
                            ],
                        "Case_ID":
                            case_id,
                        "Operation":
                            operation,
                        "Block_Count":
                            int(
                                operation_counts.get(
                                    operation,
                                    0,
                                )
                            ),
                    }
                )

            top_closer = " | ".join(
                positive["Feature"]
                .astype(str)
                .head(5)
            )

            top_farther = " | ".join(
                negative["Feature"]
                .astype(str)
                .head(5)
            )

            overview_records.append(
                {
                    "Selection_Order":
                        case[
                            "Selection_Order"
                        ],
                    "Case_ID":
                        case_id,
                    "Case_Type":
                        case[
                            "Case_Type"
                        ],
                    "Case_Label":
                        case[
                            "Case_Label"
                        ],
                    "Source_Titles":
                        case[
                            "Source_Titles"
                        ],
                    "Quantitative_Signal":
                        (
                            f"Mean closeness advantage="
                            f"{case['Mean_Closeness_Advantage']}; "
                            f"authors moved closer="
                            f"{case['Authors_Moved_Closer']}/8"
                        ),
                    "Alignment_Classification":
                        alignment_classification(
                            alignment_row
                        ),
                    "Equal_Token_Rate":
                        alignment_row[
                            "Equal_Token_Rate"
                        ],
                    "Same_Position_Equal_Rate":
                        alignment_row[
                            "Same_Position_Equal_Rate"
                        ],
                    "Differing_Word_Types":
                        case[
                            "Differing_Word_Types"
                        ],
                    "Changed_Primary_Features":
                        case[
                            "Changed_Primary_Features"
                        ],
                    "Top_Closer_Features":
                        top_closer,
                    "Top_Farther_Features":
                        top_farther,
                    "Primary_Nearest_Group":
                        "",
                    "Alternative_Group":
                        "",
                    "Feature_Set_Family_Result":
                        "",
                }
            )

        else:
            assignments_path = (
                case_dir
                / "independent_feature_set_nearest_groups.csv"
            )

            ranking_path = (
                case_dir
                / "primary_group_distance_ranking.csv"
            )

            metadata_path = (
                case_dir
                / "case_unit_metadata.csv"
            )

            for path in [
                assignments_path,
                ranking_path,
                metadata_path,
            ]:
                if not path.exists():
                    raise FileNotFoundError(
                        path
                    )

            assignments = pd.read_csv(
                assignments_path,
                encoding="utf-8-sig",
            )

            ranking = pd.read_csv(
                ranking_path,
                encoding="utf-8-sig",
            ).sort_values(
                "Source_Mean_Delta"
            )

            metadata = pd.read_csv(
                metadata_path,
                encoding="utf-8-sig",
            )

            if len(assignments) != 6:
                raise ValueError(
                    f"{case_id}: expected six "
                    "feature-set assignments."
                )

            for _, row in (
                assignments.iterrows()
            ):
                fp_assignment_records.append(
                    {
                        "Selection_Order":
                            case[
                                "Selection_Order"
                            ],
                        "Case_ID":
                            case_id,
                        **row.to_dict(),
                    }
                )

            nearest = ranking.iloc[0]
            nearest_group = str(
                nearest["Target_Group"]
            )

            nearest_family = (
                target_family(
                    nearest_group
                )
            )

            alternatives = ranking[
                ranking["Target_Group"]
                .apply(target_family)
                .ne(nearest_family)
            ]

            if alternatives.empty:
                raise ValueError(
                    f"{case_id}: no alternative "
                    "family group."
                )

            alternative = (
                alternatives.iloc[0]
            )

            alternative_group = str(
                alternative[
                    "Target_Group"
                ]
            )

            source_ids = (
                metadata["Unit_ID"]
                .astype(str)
                .tolist()
            )

            nearest_target_ids = (
                manifest.loc[
                    manifest[
                        "Detailed_Group"
                    ].eq(nearest_group),
                    "Unit_ID",
                ]
                .astype(str)
                .tolist()
            )

            alternative_target_ids = (
                manifest.loc[
                    manifest[
                        "Detailed_Group"
                    ].eq(
                        alternative_group
                    ),
                    "Unit_ID",
                ]
                .astype(str)
                .tolist()
            )

            if not nearest_target_ids:
                raise ValueError(
                    f"{case_id}: no units for "
                    f"{nearest_group}."
                )

            if not alternative_target_ids:
                raise ValueError(
                    f"{case_id}: no units for "
                    f"{alternative_group}."
                )

            source_z = zscore.loc[
                source_ids
            ]

            nearest_z = zscore.loc[
                nearest_target_ids
            ]

            alternative_z = zscore.loc[
                alternative_target_ids
            ]

            nearest_feature_distance = (
                pairwise_feature_distance(
                    source_z,
                    nearest_z,
                    features,
                )
            )

            alternative_feature_distance = (
                pairwise_feature_distance(
                    source_z,
                    alternative_z,
                    features,
                )
            )

            preference = (
                alternative_feature_distance
                - nearest_feature_distance
            )

            nearest_reconstructed = float(
                nearest_feature_distance.mean()
            )

            alternative_reconstructed = float(
                alternative_feature_distance.mean()
            )

            if not np.isclose(
                nearest_reconstructed,
                float(
                    nearest[
                        "Source_Mean_Delta"
                    ]
                ),
                atol=1e-10,
                rtol=0,
            ):
                raise ValueError(
                    f"{case_id}: nearest-group "
                    "distance reconstruction failed."
                )

            if not np.isclose(
                alternative_reconstructed,
                float(
                    alternative[
                        "Source_Mean_Delta"
                    ]
                ),
                atol=1e-10,
                rtol=0,
            ):
                raise ValueError(
                    f"{case_id}: alternative-group "
                    "distance reconstruction failed."
                )

            feature_table = pd.DataFrame(
                {
                    "Feature": features,
                    "Nearest_Group":
                        nearest_group,
                    "Nearest_Family":
                        nearest_family,
                    "Alternative_Group":
                        alternative_group,
                    "Alternative_Family":
                        target_family(
                            alternative_group
                        ),
                    "Distance_To_Nearest_Group":
                        nearest_feature_distance[
                            features
                        ].to_numpy(),
                    "Distance_To_Alternative_Group":
                        alternative_feature_distance[
                            features
                        ].to_numpy(),
                    "Preference_For_Nearest_Group":
                        preference[
                            features
                        ].to_numpy(),
                }
            )

            feature_table[
                "Absolute_Preference"
            ] = (
                feature_table[
                    "Preference_For_Nearest_Group"
                ].abs()
            )

            feature_table[
                "Preference_Direction"
            ] = np.select(
                [
                    feature_table[
                        "Preference_For_Nearest_Group"
                    ].gt(0),
                    feature_table[
                        "Preference_For_Nearest_Group"
                    ].lt(0),
                ],
                [
                    "Favours nearest group",
                    "Favours alternative group",
                ],
                default="Equal",
            )

            feature_table = (
                feature_table.sort_values(
                    [
                        "Absolute_Preference",
                        "Feature",
                    ],
                    ascending=[
                        False,
                        True,
                    ],
                )
            )

            for rank, (
                _,
                row,
            ) in enumerate(
                feature_table.head(20)
                .iterrows(),
                start=1,
            ):
                fp_feature_records.append(
                    {
                        "Selection_Order":
                            case[
                                "Selection_Order"
                            ],
                        "Case_ID":
                            case_id,
                        "Rank": rank,
                        **row.to_dict(),
                    }
                )

            family_counts = (
                assignments[
                    "Nearest_External_Family"
                ]
                .value_counts()
            )

            overview_records.append(
                {
                    "Selection_Order":
                        case[
                            "Selection_Order"
                        ],
                    "Case_ID":
                        case_id,
                    "Case_Type":
                        case[
                            "Case_Type"
                        ],
                    "Case_Label":
                        case[
                            "Case_Label"
                        ],
                    "Source_Titles":
                        case[
                            "Source_Titles"
                        ],
                    "Quantitative_Signal":
                        (
                            f"Crashaw nearest="
                            f"{int(family_counts.get('Crashaw', 0))}/6; "
                            f"comparison author nearest="
                            f"{int(family_counts.get('Comparison Author', 0))}/6"
                        ),
                    "Alignment_Classification":
                        "Not applicable",
                    "Equal_Token_Rate":
                        pd.NA,
                    "Same_Position_Equal_Rate":
                        pd.NA,
                    "Differing_Word_Types":
                        pd.NA,
                    "Changed_Primary_Features":
                        pd.NA,
                    "Top_Closer_Features":
                        "",
                    "Top_Farther_Features":
                        "",
                    "Primary_Nearest_Group":
                        nearest_group,
                    "Alternative_Group":
                        alternative_group,
                    "Feature_Set_Family_Result":
                        (
                            f"Crashaw "
                            f"{int(family_counts.get('Crashaw', 0))}/6; "
                            f"Comparison Author "
                            f"{int(family_counts.get('Comparison Author', 0))}/6"
                        ),
                }
            )

    overview = pd.DataFrame(
        overview_records
    ).sort_values(
        "Selection_Order"
    )

    pair_features = pd.DataFrame(
        pair_feature_records
    )

    pair_vocabulary = pd.DataFrame(
        pair_vocab_records
    )

    pair_operations = pd.DataFrame(
        pair_operation_records
    )

    fp_assignments = pd.DataFrame(
        fp_assignment_records
    )

    fp_features = pd.DataFrame(
        fp_feature_records
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    overview.to_csv(
        OVERVIEW_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    pair_features.to_csv(
        PAIR_FEATURE_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    pair_vocabulary.to_csv(
        PAIR_VOCAB_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    pair_operations.to_csv(
        PAIR_OPERATION_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    fp_assignments.to_csv(
        FP_ASSIGNMENT_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    fp_features.to_csv(
        FP_FEATURE_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        "\nPRIMARY CLOSE-READING OVERVIEW"
    )
    print("=" * 190)

    print(
        overview.to_string(
            index=False
        )
    )

    print(
        "\nTOP PAIR FEATURE CONTRIBUTIONS"
    )
    print("=" * 190)

    print(
        pair_features[
            pair_features["Rank"].le(5)
        ].to_string(index=False)
    )

    print(
        "\nFP1648 FEATURE-SET ASSIGNMENTS"
    )
    print("=" * 190)

    print(
        fp_assignments.to_string(
            index=False
        )
    )

    print(
        "\nTOP FP1648 GROUP-PREFERENCE FEATURES"
    )
    print("=" * 190)

    print(
        fp_features[
            fp_features["Rank"].le(10)
        ].to_string(index=False)
    )

    print("\nQA")
    print("=" * 190)

    print(
        "Primary cases:",
        len(overview),
    )

    print(
        "Primary pair cases:",
        overview[
            "Case_Type"
        ]
        .isin(
            [
                "Revised Pair",
                "Control Pair",
            ]
        )
        .sum(),
    )

    print(
        "Primary FP cases:",
        overview[
            "Case_Type"
        ]
        .eq("FP1648 Source")
        .sum(),
    )

    print(
        "FP feature-set rows:",
        len(fp_assignments),
    )

    assert len(overview) == expected_primary_case_count
    feature_set_reference_path = (
        ROOT
        / "outputs"
        / "main_analysis"
        / "04_cross_author"
        / "cross_author_unordered_feature_set_sensitivity.csv"
    )

    if not feature_set_reference_path.exists():
        raise FileNotFoundError(
            feature_set_reference_path
        )

    feature_set_reference = pd.read_csv(
        feature_set_reference_path,
        encoding="utf-8-sig",
        low_memory=False,
    )

    expected_feature_set_count = int(
        feature_set_reference[
            "Unordered_Feature_Set_ID"
        ]
        .dropna()
        .astype(str)
        .nunique()
    )

    expected_primary_fp_ids = set(
        primary.loc[
            primary[
                "Case_Type"
            ].astype(str).eq(
                "FP1648 Source"
            ),
            "Case_ID",
        ]
        .astype(str)
    )

    expected_primary_fp_case_count = len(
        expected_primary_fp_ids
    )

    expected_fp_assignment_count = (
        expected_primary_fp_case_count
        * expected_feature_set_count
    )

    assert len(fp_assignments) == (
        expected_fp_assignment_count
    ), (
        "Expected "
        f"{expected_fp_assignment_count} "
        "FP feature-set assignment rows "
        f"({expected_primary_fp_case_count} "
        "Primary FP cases × "
        f"{expected_feature_set_count} "
        "feature sets), found "
        f"{len(fp_assignments)}."
    )

    observed_fp_ids = set(
        fp_assignments[
            "Case_ID"
        ]
        .astype(str)
    )

    assert observed_fp_ids == (
        expected_primary_fp_ids
    ), (
        "FP assignment case IDs differ "
        "from the Primary case manifest. "
        "Missing: "
        f"{sorted(expected_primary_fp_ids - observed_fp_ids)}; "
        "Unexpected: "
        f"{sorted(observed_fp_ids - expected_primary_fp_ids)}."
    )

    fp_feature_counts = (
        fp_assignments
        .groupby(
            "Case_ID",
            dropna=False,
        )[
            "Unordered_Feature_Set_ID"
        ]
        .nunique()
    )

    assert (
        fp_feature_counts
        .eq(
            expected_feature_set_count
        )
        .all()
    ), (
        "At least one Primary FP case "
        "does not have the expected "
        f"{expected_feature_set_count} "
        "independent feature-set rows: "
        f"{fp_feature_counts.to_dict()}"
    )

    print(
        "\nPRIMARY CLOSE-READING SUMMARY QA PASSED"
    )

    print("\nOutputs:")

    for path in [
        OVERVIEW_OUTPUT,
        PAIR_FEATURE_OUTPUT,
        PAIR_VOCAB_OUTPUT,
        PAIR_OPERATION_OUTPUT,
        FP_ASSIGNMENT_OUTPUT,
        FP_FEATURE_OUTPUT,
    ]:
        print(path)


if __name__ == "__main__":
    main()
