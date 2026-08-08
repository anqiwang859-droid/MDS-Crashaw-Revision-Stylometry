#!/usr/bin/env python3
from __future__ import annotations

import difflib
import sys
from collections import Counter
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "scripts"),
)

from run_internal_stylometry import read_tokens


EVIDENCE_INDEX_PATH = (
    ROOT
    / "outputs"
    / "main_analysis"
    / "05_close_reading"
    / "close_reading_evidence_index.csv"
)

OUTPUT_DIR = (
    ROOT
    / "outputs"
    / "main_analysis"
    / "05_close_reading"
    / "qa"
)

SUMMARY_OUTPUT = (
    OUTPUT_DIR
    / "pair_alignment_summary.csv"
)

OPERATION_OUTPUT = (
    OUTPUT_DIR
    / "pair_alignment_operation_summary.csv"
)

DETAIL_OUTPUT = (
    OUTPUT_DIR
    / "pair_alignment_detailed_operations.csv"
)


def resolve_path(value: object) -> Path:
    path = Path(str(value))

    if not path.is_absolute():
        path = ROOT / path

    return path


def locate_texts(
    evidence_directory: Path,
) -> tuple[Path, Path]:
    metadata_path = (
        evidence_directory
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

    if len(metadata) != 2:
        raise ValueError(
            f"{evidence_directory.name}: "
            f"expected two metadata rows, "
            f"found {len(metadata)}."
        )

    version_rows = (
        metadata.set_index("Version")
    )

    if not {
        "1646",
        "Later",
    }.issubset(version_rows.index):
        raise ValueError(
            f"{evidence_directory.name}: "
            "missing 1646 or Later version."
        )

    path_1646 = resolve_path(
        version_rows.loc[
            "1646",
            "Output_File",
        ]
    )

    path_later = resolve_path(
        version_rows.loc[
            "Later",
            "Output_File",
        ]
    )

    for path in [
        path_1646,
        path_later,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    return path_1646, path_later


def main() -> None:
    if not EVIDENCE_INDEX_PATH.exists():
        raise FileNotFoundError(
            EVIDENCE_INDEX_PATH
        )

    index = pd.read_csv(
        EVIDENCE_INDEX_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    pair_cases = index[
        index["Case_Type"].isin(
            [
                "Revised Pair",
                "Control Pair",
            ]
        )
    ].copy()

    expected_case_manifest_path = (
        ROOT
        / "outputs"
        / "main_analysis"
        / "05_close_reading"
        / "close_reading_case_manifest.csv"
    )

    if not expected_case_manifest_path.exists():
        raise FileNotFoundError(
            expected_case_manifest_path
        )

    expected_case_manifest = pd.read_csv(
        expected_case_manifest_path,
        encoding="utf-8-sig",
        low_memory=False,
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

    if len(pair_cases) != expected_pair_case_count:
        raise ValueError(
            f"Expected {expected_pair_case_count} pair cases, found "
            f"found {len(pair_cases)}."
        )

    summary_records = []
    operation_records = []
    detailed_records = []

    for _, case in pair_cases.iterrows():
        case_id = str(
            case["Case_ID"]
        )

        evidence_dir = resolve_path(
            case["Evidence_Directory"]
        )

        path_1646, path_later = (
            locate_texts(
                evidence_dir
            )
        )

        tokens_1646 = read_tokens(
            path_1646
        )

        tokens_later = read_tokens(
            path_later
        )

        matcher = difflib.SequenceMatcher(
            a=tokens_1646,
            b=tokens_later,
            autojunk=False,
        )

        opcodes = matcher.get_opcodes()

        operation_counter = Counter()

        equal_tokens = 0
        longest_equal_block = 0
        changed_blocks = 0

        replaced_1646 = 0
        replaced_later = 0
        deleted_1646 = 0
        inserted_later = 0

        changed_positions_1646 = []
        changed_positions_later = []

        for operation, i1, i2, j1, j2 in opcodes:
            length_1646 = i2 - i1
            length_later = j2 - j1

            operation_counter[
                operation
            ] += 1

            if operation == "equal":
                equal_tokens += length_1646

                longest_equal_block = max(
                    longest_equal_block,
                    length_1646,
                )

                continue

            changed_blocks += 1

            if operation == "replace":
                replaced_1646 += (
                    length_1646
                )

                replaced_later += (
                    length_later
                )

            elif operation == "delete":
                deleted_1646 += (
                    length_1646
                )

            elif operation == "insert":
                inserted_later += (
                    length_later
                )

            if length_1646:
                changed_positions_1646.extend(
                    range(
                        i1 + 1,
                        i2 + 1,
                    )
                )

            if length_later:
                changed_positions_later.extend(
                    range(
                        j1 + 1,
                        j2 + 1,
                    )
                )

            detailed_records.append(
                {
                    "Case_ID": case_id,
                    "Case_Type":
                        case["Case_Type"],
                    "Priority":
                        case["Priority"],
                    "Operation":
                        operation,
                    "Start_1646_1Based":
                        i1 + 1,
                    "End_1646_1Based":
                        i2,
                    "Start_Later_1Based":
                        j1 + 1,
                    "End_Later_1Based":
                        j2,
                    "Token_Count_1646":
                        length_1646,
                    "Token_Count_Later":
                        length_later,
                    "Tokens_1646":
                        " ".join(
                            tokens_1646[
                                i1:i2
                            ]
                        ),
                    "Tokens_Later":
                        " ".join(
                            tokens_later[
                                j1:j2
                            ]
                        ),
                    "Context_1646":
                        " ".join(
                            tokens_1646[
                                max(0, i1 - 8):
                                min(
                                    len(tokens_1646),
                                    i2 + 8,
                                )
                            ]
                        ),
                    "Context_Later":
                        " ".join(
                            tokens_later[
                                max(0, j1 - 8):
                                min(
                                    len(tokens_later),
                                    j2 + 8,
                                )
                            ]
                        ),
                }
            )

        same_position_equal = sum(
            token_1646 == token_later
            for token_1646, token_later
            in zip(
                tokens_1646,
                tokens_later,
            )
        )

        denominator = max(
            len(tokens_1646),
            len(tokens_later),
        )

        first_change_1646 = (
            min(changed_positions_1646)
            if changed_positions_1646
            else pd.NA
        )

        first_change_later = (
            min(changed_positions_later)
            if changed_positions_later
            else pd.NA
        )

        last_change_1646 = (
            max(changed_positions_1646)
            if changed_positions_1646
            else pd.NA
        )

        last_change_later = (
            max(changed_positions_later)
            if changed_positions_later
            else pd.NA
        )

        has_indel = (
            operation_counter["insert"] > 0
            or operation_counter[
                "delete"
            ] > 0
            or any(
                (
                    operation == "replace"
                    and (i2 - i1)
                    != (j2 - j1)
                )
                for (
                    operation,
                    i1,
                    i2,
                    j1,
                    j2,
                ) in opcodes
            )
        )

        summary_records.append(
            {
                "Selection_Order":
                    case[
                        "Selection_Order"
                    ],
                "Priority":
                    case["Priority"],
                "Case_Type":
                    case["Case_Type"],
                "Case_ID": case_id,
                "Source_Titles":
                    case[
                        "Source_Titles"
                    ],
                "Token_Count_1646":
                    len(tokens_1646),
                "Token_Count_Later":
                    len(tokens_later),
                "SequenceMatcher_Ratio":
                    matcher.ratio(),
                "Equal_Token_Count_Aligned":
                    equal_tokens,
                "Equal_Token_Rate":
                    (
                        equal_tokens
                        / denominator
                    ),
                "Same_Position_Equal_Count":
                    same_position_equal,
                "Same_Position_Equal_Rate":
                    (
                        same_position_equal
                        / denominator
                    ),
                "Changed_Block_Count":
                    changed_blocks,
                "Replace_Block_Count":
                    operation_counter[
                        "replace"
                    ],
                "Insert_Block_Count":
                    operation_counter[
                        "insert"
                    ],
                "Delete_Block_Count":
                    operation_counter[
                        "delete"
                    ],
                "Replaced_Tokens_1646":
                    replaced_1646,
                "Replaced_Tokens_Later":
                    replaced_later,
                "Deleted_Tokens_1646":
                    deleted_1646,
                "Inserted_Tokens_Later":
                    inserted_later,
                "Has_Insertion_Deletion_or_Length_Shift":
                    has_indel,
                "First_Changed_Position_1646":
                    first_change_1646,
                "First_Changed_Position_Later":
                    first_change_later,
                "Last_Changed_Position_1646":
                    last_change_1646,
                "Last_Changed_Position_Later":
                    last_change_later,
                "Longest_Equal_Block":
                    longest_equal_block,
                "Differing_Word_Types":
                    case[
                        "Differing_Word_Types"
                    ],
                "Changed_Primary_Features":
                    case[
                        "Changed_Primary_Features"
                    ],
            }
        )

        for operation in [
            "equal",
            "replace",
            "insert",
            "delete",
        ]:
            matching = [
                opcode
                for opcode in opcodes
                if opcode[0]
                == operation
            ]

            operation_records.append(
                {
                    "Case_ID": case_id,
                    "Case_Type":
                        case["Case_Type"],
                    "Operation":
                        operation,
                    "Block_Count":
                        len(matching),
                    "Total_Tokens_1646":
                        sum(
                            i2 - i1
                            for (
                                _,
                                i1,
                                i2,
                                _,
                                _,
                            ) in matching
                        ),
                    "Total_Tokens_Later":
                        sum(
                            j2 - j1
                            for (
                                _,
                                _,
                                _,
                                j1,
                                j2,
                            ) in matching
                        ),
                }
            )

    summary = pd.DataFrame(
        summary_records
    ).sort_values(
        "Selection_Order"
    )

    operations = pd.DataFrame(
        operation_records
    )

    details = pd.DataFrame(
        detailed_records
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary.to_csv(
        SUMMARY_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    operations.to_csv(
        OPERATION_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    details.to_csv(
        DETAIL_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        "\nPAIR ALIGNMENT SUMMARY"
    )
    print("=" * 190)

    print(
        summary.to_string(
            index=False
        )
    )

    print(
        "\nCONTROL PAIR ALIGNMENT"
    )
    print("=" * 190)

    print(
        summary[
            summary["Case_Type"]
            .eq("Control Pair")
        ].to_string(index=False)
    )

    print("\nQA")
    print("=" * 190)

    print(
        "Pair cases:",
        len(summary),
    )

    print(
        "All text lengths are 500:",
        bool(
            summary[
                [
                    "Token_Count_1646",
                    "Token_Count_Later",
                ]
            ]
            .eq(500)
            .all()
            .all()
        ),
    )

    print(
        "Cases with insertion/deletion "
        "or unequal replacement:",
        int(
            summary[
                "Has_Insertion_Deletion_or_Length_Shift"
            ].sum()
        ),
    )

    print(
        "Lowest aligned equal-token rate:",
        summary[
            "Equal_Token_Rate"
        ].min(),
    )

    print(
        "Lowest same-position equality rate:",
        summary[
            "Same_Position_Equal_Rate"
        ].min(),
    )

    assert len(summary) == expected_pair_case_count
    assert (
        summary[
            [
                "Token_Count_1646",
                "Token_Count_Later",
            ]
        ]
        .eq(500)
        .all()
        .all()
    )

    print(
        "\nPAIR ALIGNMENT AUDIT QA PASSED"
    )

    print("\nOutputs:")
    print(SUMMARY_OUTPUT)
    print(OPERATION_OUTPUT)
    print(DETAIL_OUTPUT)


if __name__ == "__main__":
    main()
