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

PAIR_FEATURE_PATH = (
    BASE_DIR
    / "primary_summary"
    / "primary_pair_top_feature_contributions.csv"
)

PAIR_VOCAB_PATH = (
    BASE_DIR
    / "primary_summary"
    / "primary_pair_top_vocabulary_changes.csv"
)

FP_FEATURE_PATH = (
    BASE_DIR
    / "primary_summary"
    / "primary_fp_group_preference_feature_contributions.csv"
)

OUTPUT_PATH = (
    BASE_DIR
    / "primary_summary"
    / "primary_close_reading_feature_contexts.csv"
)

WINDOW = 10


def resolve_path(value: object) -> Path:
    path = Path(str(value))

    if not path.is_absolute():
        path = ROOT / path

    return path


def extract_contexts(
    tokens: list[str],
    target: str,
) -> list[dict[str, object]]:
    records = []

    for index, token in enumerate(tokens):
        if token != target:
            continue

        start = max(
            0,
            index - WINDOW,
        )

        end = min(
            len(tokens),
            index + WINDOW + 1,
        )

        records.append(
            {
                "Position_1Based":
                    index + 1,
                "Context_Start_1Based":
                    start + 1,
                "Context_End_1Based":
                    end,
                "Context":
                    " ".join(
                        tokens[start:end]
                    ),
            }
        )

    return records


def main() -> None:
    required_paths = [
        INDEX_PATH,
        PAIR_FEATURE_PATH,
        PAIR_VOCAB_PATH,
        FP_FEATURE_PATH,
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(path)

    index = pd.read_csv(
        INDEX_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    pair_features = pd.read_csv(
        PAIR_FEATURE_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    pair_vocab = pd.read_csv(
        PAIR_VOCAB_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    fp_features = pd.read_csv(
        FP_FEATURE_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    primary = index[
        index["Priority"].eq("Primary")
    ].copy()

    records = []

    for _, case in primary.iterrows():
        case_id = str(
            case["Case_ID"]
        )

        evidence_dir = resolve_path(
            case["Evidence_Directory"]
        )

        metadata_path = (
            evidence_dir
            / "case_unit_metadata.csv"
        )

        if not metadata_path.exists():
            raise FileNotFoundError(
                metadata_path
            )

        metadata = pd.read_csv(
            metadata_path,
            encoding="utf-8-sig",
            low_memory=False,
        )

        targets = []

        if case["Case_Type"] in {
            "Revised Pair",
            "Control Pair",
        }:
            feature_subset = pair_features[
                pair_features["Case_ID"]
                .eq(case_id)
                & pair_features["Rank"]
                .le(5)
            ]

            for _, row in (
                feature_subset.iterrows()
            ):
                targets.append(
                    {
                        "Evidence_Type":
                            "Delta feature contribution",
                        "Target":
                            str(row["Feature"]),
                        "Direction":
                            str(row["Direction"]),
                        "Rank":
                            int(row["Rank"]),
                        "Metric_Value":
                            row["Contribution"],
                    }
                )

            vocabulary_subset = pair_vocab[
                pair_vocab["Case_ID"]
                .eq(case_id)
                & pair_vocab["Rank"]
                .le(10)
            ]

            for _, row in (
                vocabulary_subset.iterrows()
            ):
                targets.append(
                    {
                        "Evidence_Type":
                            "Vocabulary count change",
                        "Target":
                            str(row["Token"]),
                        "Direction":
                            (
                                "Increased in Later"
                                if row["Difference"] > 0
                                else "Decreased in Later"
                            ),
                        "Rank":
                            int(row["Rank"]),
                        "Metric_Value":
                            row["Difference"],
                    }
                )

        else:
            feature_subset = fp_features[
                fp_features["Case_ID"]
                .eq(case_id)
                & fp_features["Rank"]
                .le(10)
            ]

            for _, row in (
                feature_subset.iterrows()
            ):
                targets.append(
                    {
                        "Evidence_Type":
                            "FP group-preference feature",
                        "Target":
                            str(row["Feature"]),
                        "Direction":
                            str(
                                row[
                                    "Preference_Direction"
                                ]
                            ),
                        "Rank":
                            int(row["Rank"]),
                        "Metric_Value":
                            row[
                                "Preference_For_Nearest_Group"
                            ],
                    }
                )

        seen_targets = set()

        for target_record in targets:
            key = (
                target_record[
                    "Evidence_Type"
                ],
                target_record["Target"],
                target_record["Direction"],
            )

            if key in seen_targets:
                continue

            seen_targets.add(key)

            for _, unit in metadata.iterrows():
                text_path = resolve_path(
                    unit["Output_File"]
                )

                if not text_path.exists():
                    raise FileNotFoundError(
                        text_path
                    )

                tokens = read_tokens(
                    text_path
                )

                contexts = extract_contexts(
                    tokens,
                    target_record[
                        "Target"
                    ],
                )

                for context in contexts:
                    records.append(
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
                            "Evidence_Type":
                                target_record[
                                    "Evidence_Type"
                                ],
                            "Target":
                                target_record[
                                    "Target"
                                ],
                            "Direction":
                                target_record[
                                    "Direction"
                                ],
                            "Rank":
                                target_record[
                                    "Rank"
                                ],
                            "Metric_Value":
                                target_record[
                                    "Metric_Value"
                                ],
                            "Unit_ID":
                                unit["Unit_ID"],
                            "Version":
                                unit["Version"],
                            "Source_Poem_IDs":
                                unit[
                                    "Source_Poem_IDs"
                                ],
                            **context,
                        }
                    )

    output = pd.DataFrame(
        records
    )

    if output.empty:
        raise ValueError(
            "No concordance contexts generated."
        )

    output = output.sort_values(
        [
            "Selection_Order",
            "Evidence_Type",
            "Rank",
            "Target",
            "Version",
            "Position_1Based",
        ]
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    for case_id, group in (
        output.groupby(
            "Case_ID",
            sort=False,
        )
    ):
        evidence_directory = resolve_path(
            index.loc[
                index["Case_ID"]
                .eq(case_id),
                "Evidence_Directory",
            ].iloc[0]
        )

        group.to_csv(
            evidence_directory
            / "manual_feature_contexts.csv",
            index=False,
            encoding="utf-8-sig",
        )

    print(
        "\nPRIMARY FEATURE CONTEXT SUMMARY"
    )
    print("=" * 180)

    summary = (
        output.groupby(
            [
                "Case_ID",
                "Evidence_Type",
                "Direction",
            ],
            as_index=False,
        )
        .agg(
            Targets=(
                "Target",
                "nunique",
            ),
            Contexts=(
                "Context",
                "count",
            ),
        )
    )

    print(
        summary.to_string(
            index=False
        )
    )

    print(
        "\nFIRST CONTEXTS BY CASE"
    )
    print("=" * 180)

    print(
        output.groupby(
            "Case_ID",
            sort=False,
        )
        .head(8)[
            [
                "Case_ID",
                "Evidence_Type",
                "Target",
                "Direction",
                "Version",
                "Position_1Based",
                "Context",
            ]
        ]
        .to_string(index=False)
    )

    print("\nQA")
    print("=" * 180)

    print(
        "Primary cases with contexts:",
        output["Case_ID"].nunique(),
    )

    print(
        "Total context rows:",
        len(output),
    )

    print(
        "Pair versions represented:",
        sorted(
            output.loc[
                output["Case_Type"]
                .isin(
                    [
                        "Revised Pair",
                        "Control Pair",
                    ]
                ),
                "Version",
            ]
            .dropna()
            .astype(str)
            .unique()
        ),
    )

    primary_manifest_path = (
        BASE_DIR
        / "close_reading_primary_cases.csv"
    )

    if not primary_manifest_path.exists():
        raise FileNotFoundError(
            primary_manifest_path
        )

    expected_primary = pd.read_csv(
        primary_manifest_path,
        encoding="utf-8-sig",
        low_memory=False,
    )

    expected_primary_ids = set(
        expected_primary[
            "Case_ID"
        ]
        .astype(str)
    )

    observed_primary_ids = set(
        output[
            "Case_ID"
        ]
        .astype(str)
    )

    assert observed_primary_ids == (
        expected_primary_ids
    ), (
        "Primary concordance case IDs differ "
        "from close_reading_primary_cases.csv. "
        "Missing: "
        f"{sorted(expected_primary_ids - observed_primary_ids)}; "
        "Unexpected: "
        f"{sorted(observed_primary_ids - expected_primary_ids)}."
    )

    assert (
        output["Case_ID"]
        .nunique()
        == len(expected_primary_ids)
    )

    print(
        "\nPRIMARY FEATURE CONCORDANCE QA PASSED"
    )

    print("\nOutput:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
