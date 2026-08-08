#!/usr/bin/env python3
from __future__ import annotations

import difflib
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "scripts"),
)

from run_internal_stylometry import read_tokens


CASE_MANIFEST_PATH = (
    ROOT
    / "outputs"
    / "main_analysis"
    / "05_close_reading"
    / "close_reading_case_manifest.csv"
)

CROSS_MANIFEST_PATH = (
    ROOT
    / "outputs"
    / "cross_author_stylometry"
    / "normalised_exact_500"
    / "cross_author_exact_500_manifest.csv"
)

PRIMARY_RESULT_DIR = (
    ROOT
    / "outputs"
    / "cross_author_stylometry"
    / "normalised_exact_500"
    / "mfw_100"
    / "culling_50_0"
)

RF_PATH = (
    PRIMARY_RESULT_DIR
    / "relative_frequency_matrix.csv"
)

ZSCORE_PATH = (
    PRIMARY_RESULT_DIR
    / "zscore_matrix.csv"
)

UNIT_GROUP_PATH = (
    PRIMARY_RESULT_DIR
    / "unit_to_group_delta.csv"
)

PAIR_AUTHOR_PATH = (
    ROOT
    / "outputs"
    / "main_analysis"
    / "04_cross_author"
    / "cross_author_pair_author_shifts.csv"
)

PAIR_GLOBAL_PATH = (
    ROOT
    / "outputs"
    / "main_analysis"
    / "04_cross_author"
    / "final"
    / "table_cross_author_pair_shifts.csv"
)

FP_PARAMETER_PATH = (
    ROOT
    / "outputs"
    / "main_analysis"
    / "04_cross_author"
    / "fp1648_source_nearest_group_parameter_sensitivity.csv"
)

CONFIG_UFS_PATH = (
    ROOT
    / "outputs"
    / "main_analysis"
    / "04_cross_author"
    / "cross_author_configuration_unordered_feature_set_audit.csv"
)

OUTPUT_ROOT = (
    ROOT
    / "outputs"
    / "main_analysis"
    / "05_close_reading"
    / "evidence_packs"
)

INDEX_OUTPUT = (
    ROOT
    / "outputs"
    / "main_analysis"
    / "05_close_reading"
    / "close_reading_evidence_index.csv"
)

TEMPLATE_OUTPUT = (
    ROOT
    / "outputs"
    / "main_analysis"
    / "05_close_reading"
    / "close_reading_analysis_record_template.csv"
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


def canonical_source(value: object) -> str:
    text = "" if pd.isna(value) else str(value)

    parts = [
        part.strip()
        for part in re.split(
            r"\s*[|;,]\s*",
            text,
        )
        if part.strip()
    ]

    return " | ".join(
        sorted(set(parts))
    )


def safe_name(value: object) -> str:
    text = str(value).strip()

    text = re.sub(
        r"[^A-Za-z0-9._-]+",
        "_",
        text,
    )

    return text.strip("_")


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
    rf: pd.DataFrame,
    zscore: pd.DataFrame,
) -> list[str]:
    features = []

    common = [
        column
        for column in rf.columns
        if column in zscore.columns
        and column not in METADATA_COLUMNS
        and not str(column).startswith(
            "Unnamed:"
        )
    ]

    for column in common:
        rf_numeric = pd.to_numeric(
            rf[column],
            errors="coerce",
        )

        z_numeric = pd.to_numeric(
            zscore[column],
            errors="coerce",
        )

        if (
            rf_numeric.notna().all()
            and z_numeric.notna().all()
        ):
            features.append(
                str(column)
            )

    if len(features) != 73:
        raise ValueError(
            "Expected 73 primary retained features, "
            f"found {len(features)}."
        )

    return features


def write_csv(
    frame: pd.DataFrame,
    path: Path,
) -> None:
    frame.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
    )


def token_sequence_differences(
    tokens_1646: list[str],
    tokens_later: list[str],
) -> pd.DataFrame:
    matcher = difflib.SequenceMatcher(
        a=tokens_1646,
        b=tokens_later,
        autojunk=False,
    )

    records = []

    for operation, i1, i2, j1, j2 in (
        matcher.get_opcodes()
    ):
        if operation == "equal":
            continue

        context_1646_start = max(
            0,
            i1 - 8,
        )

        context_1646_end = min(
            len(tokens_1646),
            i2 + 8,
        )

        context_later_start = max(
            0,
            j1 - 8,
        )

        context_later_end = min(
            len(tokens_later),
            j2 + 8,
        )

        records.append(
            {
                "Operation": operation,
                "Start_1646_1Based":
                    i1 + 1,
                "End_1646_1Based":
                    i2,
                "Start_Later_1Based":
                    j1 + 1,
                "End_Later_1Based":
                    j2,
                "Tokens_1646":
                    " ".join(
                        tokens_1646[i1:i2]
                    ),
                "Tokens_Later":
                    " ".join(
                        tokens_later[j1:j2]
                    ),
                "Context_1646":
                    " ".join(
                        tokens_1646[
                            context_1646_start:
                            context_1646_end
                        ]
                    ),
                "Context_Later":
                    " ".join(
                        tokens_later[
                            context_later_start:
                            context_later_end
                        ]
                    ),
            }
        )

    return pd.DataFrame(
        records
    )


def vocabulary_differences(
    tokens_1646: list[str],
    tokens_later: list[str],
    retained_features: set[str],
) -> pd.DataFrame:
    count_1646 = Counter(
        tokens_1646
    )

    count_later = Counter(
        tokens_later
    )

    records = []

    for token in sorted(
        set(count_1646)
        | set(count_later)
    ):
        difference = (
            count_later[token]
            - count_1646[token]
        )

        if difference == 0:
            continue

        records.append(
            {
                "Token": token,
                "Count_1646":
                    count_1646[token],
                "Count_Later":
                    count_later[token],
                "Count_Difference":
                    difference,
                "Absolute_Count_Difference":
                    abs(difference),
                "Retained_Primary_Feature":
                    token in retained_features,
            }
        )

    output = pd.DataFrame(
        records
    )

    if not output.empty:
        output = output.sort_values(
            [
                "Absolute_Count_Difference",
                "Token",
            ],
            ascending=[
                False,
                True,
            ],
        )

    return output


def copy_case_texts(
    metadata: pd.DataFrame,
    text_dir: Path,
) -> int:
    text_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    missing = 0

    for _, row in metadata.iterrows():
        source = resolve_path(
            row["Output_File"]
        )

        if not source.exists():
            missing += 1
            continue

        destination = (
            text_dir
            / f"{safe_name(row['Unit_ID'])}.txt"
        )

        shutil.copy2(
            source,
            destination,
        )

    return missing


def build_pair_pack(
    case_row: pd.Series,
    metadata: pd.DataFrame,
    case_dir: Path,
    rf: pd.DataFrame,
    zscore: pd.DataFrame,
    features: list[str],
    comparison_unit_ids: list[str],
    pair_author: pd.DataFrame,
    pair_global: pd.DataFrame,
) -> dict[str, object]:
    versions = metadata.set_index(
        "Version"
    )

    if not {
        "1646",
        "Later",
    }.issubset(versions.index):
        raise ValueError(
            f"{case_row['Case_ID']}: "
            "missing 1646 or Later version."
        )

    row_1646 = versions.loc["1646"]
    row_later = versions.loc["Later"]

    unit_1646 = str(
        row_1646["Unit_ID"]
    )

    unit_later = str(
        row_later["Unit_ID"]
    )

    tokens_1646 = read_tokens(
        resolve_path(
            row_1646["Output_File"]
        )
    )

    tokens_later = read_tokens(
        resolve_path(
            row_later["Output_File"]
        )
    )

    sequence = (
        token_sequence_differences(
            tokens_1646,
            tokens_later,
        )
    )

    vocabulary = vocabulary_differences(
        tokens_1646,
        tokens_later,
        set(features),
    )

    feature_table = pd.DataFrame(
        {
            "Feature": features,
            "RF_1646":
                pd.to_numeric(
                    rf.loc[
                        unit_1646,
                        features,
                    ],
                    errors="raise",
                ).to_numpy(),
            "RF_Later":
                pd.to_numeric(
                    rf.loc[
                        unit_later,
                        features,
                    ],
                    errors="raise",
                ).to_numpy(),
            "Z_1646":
                pd.to_numeric(
                    zscore.loc[
                        unit_1646,
                        features,
                    ],
                    errors="raise",
                ).to_numpy(),
            "Z_Later":
                pd.to_numeric(
                    zscore.loc[
                        unit_later,
                        features,
                    ],
                    errors="raise",
                ).to_numpy(),
        }
    )

    feature_table[
        "RF_Difference_Later_Minus_1646"
    ] = (
        feature_table["RF_Later"]
        - feature_table["RF_1646"]
    )

    feature_table[
        "Z_Difference_Later_Minus_1646"
    ] = (
        feature_table["Z_Later"]
        - feature_table["Z_1646"]
    )

    comparison_z = (
        zscore.loc[
            comparison_unit_ids,
            features,
        ]
        .apply(
            pd.to_numeric,
            errors="raise",
        )
    )

    z_1646 = (
        feature_table.set_index(
            "Feature"
        )["Z_1646"]
    )

    z_later = (
        feature_table.set_index(
            "Feature"
        )["Z_Later"]
    )

    distance_1646 = (
        comparison_z
        .sub(
            z_1646,
            axis=1,
        )
        .abs()
        .mean(axis=0)
    )

    distance_later = (
        comparison_z
        .sub(
            z_later,
            axis=1,
        )
        .abs()
        .mean(axis=0)
    )

    raw_feature_advantage = (
        distance_1646
        - distance_later
    )

    contribution = (
        raw_feature_advantage
        / len(features)
    )

    contribution_table = pd.DataFrame(
        {
            "Feature": features,
            "Mean_Absolute_Z_Distance_1646":
                distance_1646[
                    features
                ].to_numpy(),
            "Mean_Absolute_Z_Distance_Later":
                distance_later[
                    features
                ].to_numpy(),
            "Raw_Feature_Closeness_Advantage":
                raw_feature_advantage[
                    features
                ].to_numpy(),
            "Contribution_To_Overall_Closeness":
                contribution[
                    features
                ].to_numpy(),
        }
    )

    contribution_table[
        "Absolute_Contribution"
    ] = (
        contribution_table[
            "Contribution_To_Overall_Closeness"
        ].abs()
    )

    contribution_table[
        "Contribution_Direction"
    ] = np.select(
        [
            contribution_table[
                "Contribution_To_Overall_Closeness"
            ].gt(1e-15),
            contribution_table[
                "Contribution_To_Overall_Closeness"
            ].lt(-1e-15),
        ],
        [
            "Later closer",
            "Later farther",
        ],
        default="No contribution",
    )

    contribution_table = (
        contribution_table.merge(
            feature_table,
            on="Feature",
            how="left",
            validate="one_to_one",
        )
        .sort_values(
            [
                "Absolute_Contribution",
                "Feature",
            ],
            ascending=[
                False,
                True,
            ],
        )
    )

    metric = pair_global[
        pair_global["Unit_Pair_ID"]
        .eq(case_row["Case_ID"])
    ]

    if len(metric) != 1:
        raise ValueError(
            f"{case_row['Case_ID']}: "
            "expected one global pair metric."
        )

    expected_advantage = float(
        metric[
            "Mean_Closeness_Advantage"
        ].iloc[0]
    )

    reconstructed_advantage = float(
        contribution_table[
            "Contribution_To_Overall_Closeness"
        ].sum()
    )

    reconstruction_error = abs(
        reconstructed_advantage
        - expected_advantage
    )

    if reconstruction_error > 1e-10:
        raise ValueError(
            f"{case_row['Case_ID']}: "
            "feature decomposition mismatch. "
            f"Expected {expected_advantage}, "
            f"reconstructed "
            f"{reconstructed_advantage}."
        )

    author_shifts = pair_author[
        pair_author["Unit_Pair_ID"]
        .eq(case_row["Case_ID"])
    ].copy()

    if len(author_shifts) != 8:
        raise ValueError(
            f"{case_row['Case_ID']}: "
            "expected eight author-shift rows, "
            f"found {len(author_shifts)}."
        )

    write_csv(
        sequence,
        case_dir
        / "token_sequence_differences.csv",
    )

    write_csv(
        vocabulary,
        case_dir
        / "full_vocabulary_count_differences.csv",
    )

    write_csv(
        feature_table.sort_values(
            "Feature"
        ),
        case_dir
        / "primary_feature_frequency_zscore_differences.csv",
    )

    write_csv(
        contribution_table,
        case_dir
        / "primary_feature_cross_author_contributions.csv",
    )

    write_csv(
        author_shifts,
        case_dir
        / "comparison_author_distance_shifts.csv",
    )

    top_positive = (
        contribution_table[
            contribution_table[
                "Contribution_To_Overall_Closeness"
            ].gt(0)
        ]
        .head(10)
    )

    top_negative = (
        contribution_table[
            contribution_table[
                "Contribution_To_Overall_Closeness"
            ].lt(0)
        ]
        .head(10)
    )

    report = [
        f"# {case_row['Case_ID']}: "
        f"{case_row['Case_Label']}",
        "",
        f"- Priority: {case_row['Priority']}",
        f"- Type: {case_row['Case_Type']}",
        f"- Poems: {case_row['Source_Titles']}",
        (
            "- Mean closeness advantage: "
            f"{expected_advantage:.6f}"
        ),
        (
            "- Authors moved closer: "
            f"{int(metric['Authors_Moved_Closer'].iloc[0])}"
            "/8"
        ),
        (
            "- Sequence edit blocks: "
            f"{len(sequence)}"
        ),
        (
            "- Differing word types: "
            f"{len(vocabulary)}"
        ),
        (
            "- Changed retained primary features: "
            f"{int(feature_table['RF_Difference_Later_Minus_1646'].abs().gt(1e-15).sum())}"
        ),
        "",
        "## Reading question",
        "",
        str(case_row["Reading_Question"]),
        "",
        "## Largest features moving Later closer",
        "",
    ]

    if top_positive.empty:
        report.append(
            "No positive feature contributions."
        )
    else:
        for _, row in top_positive.iterrows():
            report.append(
                "- "
                f"{row['Feature']}: "
                f"{row['Contribution_To_Overall_Closeness']:.8f}"
            )

    report.extend(
        [
            "",
            "## Largest features moving Later farther",
            "",
        ]
    )

    if top_negative.empty:
        report.append(
            "No negative feature contributions."
        )
    else:
        for _, row in top_negative.iterrows():
            report.append(
                "- "
                f"{row['Feature']}: "
                f"{row['Contribution_To_Overall_Closeness']:.8f}"
            )

    report.extend(
        [
            "",
            "## Interpretation limits",
            "",
            (
                "Feature contribution measures explain "
                "movement within the selected primary "
                "73-feature Delta space. They do not prove "
                "literary influence, authorship, or editorial "
                "intervention."
            ),
        ]
    )

    (
        case_dir
        / "case_reading_guide.md"
    ).write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    return {
        "Sequence_Edit_Blocks":
            len(sequence),
        "Differing_Word_Types":
            len(vocabulary),
        "Changed_Primary_Features":
            int(
                feature_table[
                    "RF_Difference_Later_Minus_1646"
                ]
                .abs()
                .gt(1e-15)
                .sum()
            ),
        "Feature_Reconstruction_Error":
            reconstruction_error,
        "FP_Feature_Set_Rows":
            pd.NA,
    }


def build_fp_pack(
    case_row: pd.Series,
    metadata: pd.DataFrame,
    case_dir: Path,
    rf: pd.DataFrame,
    zscore: pd.DataFrame,
    features: list[str],
    fp_parameter: pd.DataFrame,
    config_ufs: pd.DataFrame,
    unit_group: pd.DataFrame,
) -> dict[str, object]:
    canonical_id = canonical_source(
        case_row["Case_ID"]
    )

    configuration_mapping = (
        config_ufs[
            [
                "Configuration_ID",
                "Unordered_Feature_Set_ID",
            ]
        ]
        .drop_duplicates()
    )

    parameter_rows = fp_parameter[
        fp_parameter[
            "Source_Cluster_ID"
        ]
        .apply(canonical_source)
        .eq(canonical_id)
    ].copy()

    parameter_rows = (
        parameter_rows.merge(
            configuration_mapping,
            on="Configuration_ID",
            how="left",
            validate="many_to_one",
        )
    )

    if (
        parameter_rows[
            "Unordered_Feature_Set_ID"
        ]
        .isna()
        .any()
    ):
        raise ValueError(
            f"{case_row['Case_ID']}: "
            "missing feature-set mapping."
        )

    feature_set_records = []

    for feature_set_id, group in (
        parameter_rows.groupby(
            "Unordered_Feature_Set_ID",
            sort=True,
        )
    ):
        nearest_groups = (
            group["Nearest_External_Group"]
            .dropna()
            .astype(str)
            .unique()
        )

        nearest_families = (
            group["Nearest_External_Family"]
            .dropna()
            .astype(str)
            .unique()
        )

        distances = pd.to_numeric(
            group[
                "Nearest_Source_Mean_Delta"
            ],
            errors="raise",
        ).to_numpy(dtype=float)

        if len(nearest_groups) != 1:
            raise ValueError(
                f"{case_row['Case_ID']}/"
                f"{feature_set_id}: "
                "identical unordered feature set "
                "produced different nearest groups."
            )

        if len(nearest_families) != 1:
            raise ValueError(
                f"{case_row['Case_ID']}/"
                f"{feature_set_id}: "
                "identical unordered feature set "
                "produced different families."
            )

        if not np.allclose(
            distances,
            distances[0],
            atol=1e-12,
            rtol=0,
        ):
            raise ValueError(
                f"{case_row['Case_ID']}/"
                f"{feature_set_id}: "
                "distance mismatch."
            )

        feature_set_records.append(
            {
                "Unordered_Feature_Set_ID":
                    feature_set_id,
                "Feature_Count":
                    int(
                        group[
                            "MFW_Used"
                        ].iloc[0]
                    ),
                "Nearest_External_Group":
                    nearest_groups[0],
                "Nearest_External_Family":
                    nearest_families[0],
                "Nearest_Source_Mean_Delta":
                    distances[0],
                "Configurations":
                    " | ".join(
                        sorted(
                            group[
                                "Configuration_ID"
                            ]
                            .drop_duplicates()
                            .astype(str)
                        )
                    ),
            }
        )

    feature_set_table = pd.DataFrame(
        feature_set_records
    ).sort_values(
        "Unordered_Feature_Set_ID"
    )

    if len(feature_set_table) != 6:
        raise ValueError(
            f"{case_row['Case_ID']}: expected "
            "six independent feature-set rows, "
            f"found {len(feature_set_table)}."
        )

    unit_ids = (
        metadata["Unit_ID"]
        .astype(str)
        .tolist()
    )

    primary_distances = (
        unit_group[
            unit_group["Unit_ID"]
            .isin(unit_ids)
        ]
        .groupby(
            "Target_Group",
            as_index=False,
        )
        .agg(
            Source_Mean_Delta=(
                "Mean_Delta_To_Group",
                "mean",
            ),
            Source_Median_Delta=(
                "Mean_Delta_To_Group",
                "median",
            ),
            FP_Unit_Count=(
                "Unit_ID",
                "nunique",
            ),
        )
        .sort_values(
            "Source_Mean_Delta"
        )
    )

    primary_distances = primary_distances[
        ~primary_distances[
            "Target_Group"
        ].eq("CRA_FP1648_EXACT500")
    ]

    source_rf = (
        rf.loc[
            unit_ids,
            features,
        ]
        .apply(
            pd.to_numeric,
            errors="raise",
        )
        .mean(axis=0)
    )

    source_z = (
        zscore.loc[
            unit_ids,
            features,
        ]
        .apply(
            pd.to_numeric,
            errors="raise",
        )
        .mean(axis=0)
    )

    feature_profile = pd.DataFrame(
        {
            "Feature": features,
            "Source_Mean_Relative_Frequency":
                source_rf[
                    features
                ].to_numpy(),
            "Source_Mean_Zscore":
                source_z[
                    features
                ].to_numpy(),
        }
    )

    feature_profile[
        "Absolute_Mean_Zscore"
    ] = (
        feature_profile[
            "Source_Mean_Zscore"
        ].abs()
    )

    feature_profile = (
        feature_profile.sort_values(
            [
                "Absolute_Mean_Zscore",
                "Feature",
            ],
            ascending=[
                False,
                True,
            ],
        )
    )

    write_csv(
        feature_set_table,
        case_dir
        / "independent_feature_set_nearest_groups.csv",
    )

    write_csv(
        primary_distances,
        case_dir
        / "primary_group_distance_ranking.csv",
    )

    write_csv(
        feature_profile,
        case_dir
        / "primary_feature_profile.csv",
    )

    family_counts = (
        feature_set_table[
            "Nearest_External_Family"
        ]
        .value_counts()
    )

    report = [
        f"# {case_row['Case_ID']}: "
        f"{case_row['Case_Label']}",
        "",
        f"- Priority: {case_row['Priority']}",
        f"- Type: {case_row['Case_Type']}",
        f"- Poems: {case_row['Source_Titles']}",
        f"- Exact-500 units: {len(metadata)}",
        (
            "- Crashaw-nearest feature sets: "
            f"{int(family_counts.get('Crashaw', 0))}/6"
        ),
        (
            "- Comparison-author-nearest feature sets: "
            f"{int(family_counts.get('Comparison Author', 0))}/6"
        ),
        "",
        "## Reading question",
        "",
        str(case_row["Reading_Question"]),
        "",
        "## Independent feature-set results",
        "",
    ]

    for _, row in (
        feature_set_table.iterrows()
    ):
        report.append(
            "- "
            f"{row['Unordered_Feature_Set_ID']} "
            f"({int(row['Feature_Count'])} features): "
            f"{row['Nearest_External_Group']} "
            f"[{row['Nearest_External_Family']}]"
        )

    report.extend(
        [
            "",
            "## Primary-setting nearest external groups",
            "",
        ]
    )

    for _, row in (
        primary_distances.head(6)
        .iterrows()
    ):
        report.append(
            "- "
            f"{row['Target_Group']}: "
            f"{row['Source_Mean_Delta']:.6f}"
        )

    report.extend(
        [
            "",
            "## Interpretation limits",
            "",
            (
                "Nearest-group classifications describe "
                "relative position in a selected feature "
                "space. They do not establish authorship, "
                "direct influence, or common editorial agency."
            ),
        ]
    )

    (
        case_dir
        / "case_reading_guide.md"
    ).write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    return {
        "Sequence_Edit_Blocks":
            pd.NA,
        "Differing_Word_Types":
            pd.NA,
        "Changed_Primary_Features":
            pd.NA,
        "Feature_Reconstruction_Error":
            pd.NA,
        "FP_Feature_Set_Rows":
            len(feature_set_table),
    }


def main() -> None:
    required_paths = [
        CASE_MANIFEST_PATH,
        CROSS_MANIFEST_PATH,
        RF_PATH,
        ZSCORE_PATH,
        UNIT_GROUP_PATH,
        PAIR_AUTHOR_PATH,
        PAIR_GLOBAL_PATH,
        FP_PARAMETER_PATH,
        CONFIG_UFS_PATH,
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(path)

    cases = pd.read_csv(
        CASE_MANIFEST_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    manifest = pd.read_csv(
        CROSS_MANIFEST_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    rf = pd.read_csv(
        RF_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    zscore = pd.read_csv(
        ZSCORE_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    unit_group = pd.read_csv(
        UNIT_GROUP_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    pair_author = pd.read_csv(
        PAIR_AUTHOR_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    pair_global = pd.read_csv(
        PAIR_GLOBAL_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    fp_parameter = pd.read_csv(
        FP_PARAMETER_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    config_ufs = pd.read_csv(
        CONFIG_UFS_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    rf_id = find_id_column(rf)
    zscore_id = find_id_column(
        zscore
    )

    rf = rf.set_index(rf_id)
    zscore = zscore.set_index(
        zscore_id
    )

    features = identify_features(
        rf,
        zscore,
    )

    comparison_unit_ids = (
        manifest.loc[
            manifest["Analytical_Role"]
            .eq("Comparison Author"),
            "Unit_ID",
        ]
        .astype(str)
        .tolist()
    )

    if len(comparison_unit_ids) != 64:
        raise ValueError(
            "Expected 64 comparison-author units, "
            f"found {len(comparison_unit_ids)}."
        )

    manifest[
        "Canonical_Source_Cluster_ID"
    ] = (
        manifest["Source_Poem_IDs"]
        .apply(canonical_source)
    )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    index_records = []
    template_records = []

    for _, case_row in (
        cases.sort_values(
            "Selection_Order"
        )
        .iterrows()
    ):
        case_id = str(
            case_row["Case_ID"]
        )

        case_dir = (
            OUTPUT_ROOT
            / (
                f"{int(case_row['Selection_Order']):02d}_"
                f"{safe_name(case_id)}"
            )
        )

        case_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        if case_row["Case_Type"] in {
            "Revised Pair",
            "Control Pair",
        }:
            metadata = manifest[
                manifest["Unit_Pair_ID"]
                .eq(case_id)
            ].copy()
        else:
            canonical_id = (
                canonical_source(case_id)
            )

            metadata = manifest[
                manifest["Analytical_Role"]
                .eq("1648 First Publication")
                & manifest[
                    "Canonical_Source_Cluster_ID"
                ].eq(canonical_id)
            ].copy()

        if metadata.empty:
            raise ValueError(
                f"{case_id}: no manifest rows."
            )

        write_csv(
            metadata,
            case_dir
            / "case_unit_metadata.csv",
        )

        missing_texts = copy_case_texts(
            metadata,
            case_dir / "texts",
        )

        if missing_texts:
            raise ValueError(
                f"{case_id}: "
                f"{missing_texts} missing texts."
            )

        if case_row["Case_Type"] in {
            "Revised Pair",
            "Control Pair",
        }:
            metrics = build_pair_pack(
                case_row,
                metadata,
                case_dir,
                rf,
                zscore,
                features,
                comparison_unit_ids,
                pair_author,
                pair_global,
            )
        else:
            metrics = build_fp_pack(
                case_row,
                metadata,
                case_dir,
                rf,
                zscore,
                features,
                fp_parameter,
                config_ufs,
                unit_group,
            )

        index_records.append(
            {
                "Selection_Order":
                    case_row[
                        "Selection_Order"
                    ],
                "Priority":
                    case_row["Priority"],
                "Case_Type":
                    case_row[
                        "Case_Type"
                    ],
                "Case_ID": case_id,
                "Case_Label":
                    case_row["Case_Label"],
                "Source_Poem_IDs":
                    case_row[
                        "Source_Poem_IDs"
                    ],
                "Source_Titles":
                    case_row[
                        "Source_Titles"
                    ],
                "Evidence_Directory":
                    str(
                        case_dir.relative_to(
                            ROOT
                        )
                    ),
                "Unit_Count":
                    len(metadata),
                "Missing_Text_Count":
                    missing_texts,
                **metrics,
            }
        )

        template_records.append(
            {
                "Selection_Order":
                    case_row[
                        "Selection_Order"
                    ],
                "Priority":
                    case_row["Priority"],
                "Case_Type":
                    case_row[
                        "Case_Type"
                    ],
                "Case_ID": case_id,
                "Case_Label":
                    case_row["Case_Label"],
                "Source_Titles":
                    case_row[
                        "Source_Titles"
                    ],
                "Reading_Question":
                    case_row[
                        "Reading_Question"
                    ],
                "Quantitative_Signal":
                    "",
                "Key_Textual_Feature":
                    "",
                "Representative_Passage_or_Tokens":
                    "",
                "Revision_or_Affinity_Category":
                    "",
                "Close_Reading_Observation":
                    "",
                "Relationship_To_Quantitative_Result":
                    "",
                "Alternative_Explanation":
                    "",
                "Methodological_Limitation":
                    "",
                "Interpretive_Conclusion":
                    "",
                "Confidence":
                    "",
                "Use_In_Main_Report":
                    "",
            }
        )

    index = pd.DataFrame(
        index_records
    ).sort_values(
        "Selection_Order"
    )

    template = pd.DataFrame(
        template_records
    ).sort_values(
        "Selection_Order"
    )

    write_csv(
        index,
        INDEX_OUTPUT,
    )

    write_csv(
        template,
        TEMPLATE_OUTPUT,
    )

    pair_index = index[
        index["Case_Type"]
        .isin(
            [
                "Revised Pair",
                "Control Pair",
            ]
        )
    ]

    fp_index = index[
        index["Case_Type"]
        .eq("FP1648 Source")
    ]

    print(
        "\nCLOSE-READING EVIDENCE INDEX"
    )
    print("=" * 180)

    print(
        index.to_string(
            index=False
        )
    )

    print("\nQA")
    print("=" * 180)
    print("Cases:", len(index))
    print(
        "Pair cases:",
        len(pair_index),
    )
    print(
        "FP1648 cases:",
        len(fp_index),
    )
    print(
        "Primary features:",
        len(features),
    )
    print(
        "Missing texts:",
        int(
            index[
                "Missing_Text_Count"
            ].sum()
        ),
    )
    print(
        "Maximum feature reconstruction error:",
        pd.to_numeric(
            pair_index[
                "Feature_Reconstruction_Error"
            ],
            errors="coerce",
        ).max(),
    )
    print(
        "FP cases with six feature-set rows:",
        int(
            fp_index[
                "FP_Feature_Set_Rows"
            ]
            .eq(6)
            .sum()
        ),
        "/",
        len(fp_index),
    )

    expected_case_manifest = pd.read_csv(
        ROOT
        / "outputs"
        / "main_analysis"
        / "05_close_reading"
        / "close_reading_case_manifest.csv",
        encoding="utf-8-sig",
        low_memory=False,
    )

    expected_case_count = len(
        expected_case_manifest
    )

    expected_pair_case_count = int(
        expected_case_manifest[
            "Case_Type"
        ]
        .astype(str)
        .str.contains(
            "Pair",
            case=False,
            regex=False,
            na=False,
        )
        .sum()
    )

    expected_fp_case_count = int(
        expected_case_manifest[
            "Case_Type"
        ]
        .astype(str)
        .eq("FP1648 Source")
        .sum()
    )

    assert len(index) == expected_case_count
    assert len(pair_index) == expected_pair_case_count
    assert len(fp_index) == expected_fp_case_count
    assert (
        index[
            "Missing_Text_Count"
        ].sum()
        == 0
    )
    assert (
        pd.to_numeric(
            pair_index[
                "Feature_Reconstruction_Error"
            ],
            errors="raise",
        )
        .le(1e-10)
        .all()
    )
    assert (
        fp_index[
            "FP_Feature_Set_Rows"
        ]
        .eq(6)
        .all()
    )

    print(
        "\nCLOSE-READING EVIDENCE PACK QA PASSED"
    )

    print("\nOutputs:")
    print(OUTPUT_ROOT)
    print(INDEX_OUTPUT)
    print(TEMPLATE_OUTPUT)


if __name__ == "__main__":
    main()
