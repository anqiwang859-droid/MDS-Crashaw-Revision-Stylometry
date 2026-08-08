#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

BASE_DIR = (
    ROOT
    / "outputs"
    / "main_analysis"
    / "05_close_reading"
)

ANALYSIS_DIR = (
    BASE_DIR
    / "analysis_records"
)

SUMMARY_DIR = (
    BASE_DIR
    / "primary_summary"
)

QA_DIR = (
    BASE_DIR
    / "qa"
)

MANUAL_REVIEW_PATH = (
    ANALYSIS_DIR
    / "close_reading_analysis_record_manual_review.csv"
)

DRAFT_PATH = (
    ANALYSIS_DIR
    / "close_reading_analysis_record_draft.csv"
)

EVIDENCE_PATH = (
    ANALYSIS_DIR
    / "close_reading_case_evidence_shortlist.csv"
)

CONTEXT_PATH = (
    SUMMARY_DIR
    / "primary_context_source_attribution.csv"
)

CONTEXT_SUMMARY_PATH = (
    SUMMARY_DIR
    / "primary_context_source_attribution_summary.csv"
)

COVERAGE_PATH = (
    SUMMARY_DIR
    / "primary_feature_context_coverage.csv"
)

BOUNDARY_PATH = (
    SUMMARY_DIR
    / "primary_unit_source_boundary_audit.csv"
)

ALIGNMENT_PATH = (
    QA_DIR
    / "pair_alignment_summary.csv"
)

OUTPUT_DIR = (
    ANALYSIS_DIR
    / "manual_review_packets"
)

BUNDLE_OUTPUT = (
    ANALYSIS_DIR
    / "close_reading_manual_review_bundle.md"
)

INDEX_OUTPUT = (
    ANALYSIS_DIR
    / "close_reading_manual_review_bundle_index.csv"
)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        low_memory=False,
    )


def value(row: pd.Series, names: list[str]) -> str:
    for name in names:
        if name not in row.index:
            continue

        item = row[name]

        if pd.isna(item):
            continue

        text = str(item).strip()

        if text:
            return text

    return ""


def markdown_table(
    frame: pd.DataFrame,
    columns: list[str] | None = None,
    limit: int | None = None,
) -> str:
    if frame.empty:
        return "_No records available._"

    output = frame.copy()

    if columns is not None:
        available = [
            column
            for column in columns
            if column in output.columns
        ]

        if available:
            output = output[available]

    if limit is not None:
        output = output.head(limit)

    output = output.fillna("")

    return output.to_markdown(
        index=False
    )


def select_context_examples(
    contexts: pd.DataFrame,
    case_id: str,
) -> pd.DataFrame:
    subset = contexts[
        contexts["Case_ID"]
        .astype(str)
        .eq(case_id)
    ].copy()

    if subset.empty:
        return subset

    grouping = [
        column
        for column in [
            "Evidence_Type",
            "Target",
            "Direction",
            "Version",
            "Source_ID",
        ]
        if column in subset.columns
    ]

    sort_columns = [
        column
        for column in [
            "Evidence_Type",
            "Direction",
            "Rank",
            "Target",
            "Version",
            "Position_1Based",
        ]
        if column in subset.columns
    ]

    if sort_columns:
        subset = subset.sort_values(
            sort_columns
        )

    if grouping:
        subset = (
            subset.groupby(
                grouping,
                dropna=False,
                sort=False,
            )
            .head(2)
        )

    return subset


def main() -> None:
    required_paths = [
        MANUAL_REVIEW_PATH,
        DRAFT_PATH,
        EVIDENCE_PATH,
        CONTEXT_PATH,
        CONTEXT_SUMMARY_PATH,
        COVERAGE_PATH,
        BOUNDARY_PATH,
        ALIGNMENT_PATH,
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(path)

    review = read_csv(
        MANUAL_REVIEW_PATH
    )

    draft = read_csv(
        DRAFT_PATH
    )

    evidence = read_csv(
        EVIDENCE_PATH
    )

    contexts = read_csv(
        CONTEXT_PATH
    )

    context_summary = read_csv(
        CONTEXT_SUMMARY_PATH
    )

    coverage = read_csv(
        COVERAGE_PATH
    )

    boundaries = read_csv(
        BOUNDARY_PATH
    )

    alignment = read_csv(
        ALIGNMENT_PATH
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    review = review.sort_values(
        "Selection_Order"
    )

    bundle_parts = [
        "# Primary Close-Reading Manual Review Bundle",
        "",
        (
            "This bundle combines the quantitative draft, "
            "evidence shortlist, source attribution, feature "
            "coverage, source boundaries and pair alignment "
            "evidence for the eight Primary cases."
        ),
        "",
    ]

    index_records = []

    alignment_id_column = next(
        (
            column
            for column in [
                "Case_ID",
                "Unit_Pair_ID",
            ]
            if column in alignment.columns
        ),
        None,
    )

    for _, review_row in review.iterrows():
        case_id = str(
            review_row["Case_ID"]
        )

        draft_subset = draft[
            draft["Case_ID"]
            .astype(str)
            .eq(case_id)
        ]

        if draft_subset.empty:
            raise ValueError(
                f"No draft row for {case_id}."
            )

        draft_row = draft_subset.iloc[0]

        evidence_subset = evidence[
            evidence["Case_ID"]
            .astype(str)
            .eq(case_id)
        ].copy()

        coverage_subset = coverage[
            coverage["Case_ID"]
            .astype(str)
            .eq(case_id)
        ].copy()

        context_summary_subset = (
            context_summary[
                context_summary["Case_ID"]
                .astype(str)
                .eq(case_id)
            ]
            .copy()
        )

        context_examples = (
            select_context_examples(
                contexts,
                case_id,
            )
        )

        boundary_subset = boundaries[
            boundaries["Case_ID"]
            .astype(str)
            .eq(case_id)
        ].copy()

        if alignment_id_column is not None:
            alignment_subset = alignment[
                alignment[
                    alignment_id_column
                ]
                .astype(str)
                .eq(case_id)
            ].copy()
        else:
            alignment_subset = pd.DataFrame()

        zero_context = pd.DataFrame()

        if (
            not coverage_subset.empty
            and "Zero_Context_Flag"
            in coverage_subset.columns
        ):
            zero_context = coverage_subset[
                coverage_subset[
                    "Zero_Context_Flag"
                ]
                .astype(str)
                .str.lower()
                .isin(
                    [
                        "true",
                        "1",
                        "yes",
                    ]
                )
            ].copy()

        report_role = value(
            review_row,
            [
                "Suggested_Report_Role",
                "Report_Placement",
            ],
        )

        checklist = value(
            review_row,
            [
                "Manual_Verification_Checklist",
            ],
        )

        observation = value(
            draft_row,
            [
                "Draft_Close_Reading_Observation",
                "Draft_Observation",
                "Observation",
            ],
        )

        relationship = value(
            draft_row,
            [
                "Relationship_To_Quantitative_Result",
                "Relationship",
            ],
        )

        alternative = value(
            draft_row,
            [
                "Alternative_Explanation",
                "Alternative",
            ],
        )

        limitation = value(
            draft_row,
            [
                "Limitation",
                "Methodological_Limitation",
            ],
        )

        conclusion = value(
            draft_row,
            [
                "Draft_Interpretive_Conclusion",
                "Conclusion",
            ],
        )

        title = (
            f"{int(review_row['Selection_Order']):02d}_"
            f"{case_id.replace(' | ', '_').replace(' ', '_')}"
        )

        packet_path = (
            OUTPUT_DIR
            / f"{title}.md"
        )

        sections = [
            f"# {case_id}",
            "",
            "## Case role",
            "",
            report_role or "_Not specified._",
            "",
            "## Quantitative overview",
            "",
            markdown_table(
                draft_subset,
                [
                    "Selection_Order",
                    "Case_ID",
                    "Report_Placement",
                    "Interpretive_Category",
                    "Quantitative_Signal",
                    "Source_Composition",
                    "Confidence",
                ],
            ),
            "",
            "## Alignment and full-source window notes",
            "",
            "### Alignment / parameter note",
            "",
            value(
                draft_row,
                ["Alignment_or_Parameter_Note"],
            ) or "_Not available._",
            "",
            "### Full-source window note",
            "",
            value(
                draft_row,
                ["Full_Source_Window_Note"],
            ) or "_Not available._",
            "",
            "## Prefilled interpretation",
            "",
            "### Observation",
            "",
            observation or "_Not available._",
            "",
            "### Relationship to quantitative result",
            "",
            relationship or "_Not available._",
            "",
            "### Alternative explanation",
            "",
            alternative or "_Not available._",
            "",
            "### Limitation",
            "",
            limitation or "_Not available._",
            "",
            "### Provisional conclusion",
            "",
            conclusion or "_Not available._",
            "",
            "## Manual verification checklist",
            "",
            checklist or "_Not specified._",
            "",
            "## Evidence shortlist",
            "",
            markdown_table(
                evidence_subset,
                limit=40,
            ),
            "",
            "## Source boundaries",
            "",
            markdown_table(
                boundary_subset,
                [
                    "Unit_ID",
                    "Version",
                    "Source_Order",
                    "Source_ID",
                    "Reference_Start_1Based",
                    "Reference_End_1Based",
                    "Reference_Token_Count",
                    "Attributed_Unit_Start_1Based",
                    "Attributed_Unit_End_1Based",
                    "Attributed_Unit_Token_Count",
                ],
            ),
            "",
            "## Pair alignment",
            "",
            markdown_table(
                alignment_subset,
            ),
            "",
            "## Feature coverage",
            "",
            markdown_table(
                coverage_subset,
                [
                    "Evidence_Type",
                    "Target",
                    "Direction",
                    "Rank",
                    "Contexts_1646",
                    "Contexts_Later",
                    "Contexts_FP1648",
                    "Total_Contexts",
                    "Zero_Context_Flag",
                    "Coverage_Interpretation",
                ],
                limit=50,
            ),
            "",
            "## Zero-context features",
            "",
            markdown_table(
                zero_context,
                [
                    "Evidence_Type",
                    "Target",
                    "Direction",
                    "Metric_Value",
                    "Coverage_Interpretation",
                ],
            ),
            "",
            "## Context attribution summary",
            "",
            markdown_table(
                context_summary_subset,
                [
                    "Source_ID",
                    "Evidence_Type",
                    "Direction",
                    "Target",
                    "Context_Count",
                    "Versions",
                    "First_Position",
                    "Last_Position",
                    "Non_Exact_Attribution_Count",
                ],
                limit=60,
            ),
            "",
            "## Selected textual contexts",
            "",
            markdown_table(
                context_examples,
                [
                    "Evidence_Type",
                    "Target",
                    "Direction",
                    "Rank",
                    "Version",
                    "Source_ID",
                    "Position_1Based",
                    "Context",
                ],
                limit=80,
            ),
            "",
            "## Human review fields",
            "",
            "- Verification status: Not reviewed",
            "- Confirmed textual pattern:",
            "- Contradictory evidence:",
            "- Final interpretation:",
            "- Final limitation:",
            "- Report-ready quotation/paraphrase:",
            "",
        ]

        packet_text = "\n".join(
            sections
        )

        packet_path.write_text(
            packet_text,
            encoding="utf-8",
        )

        bundle_parts.extend(
            [
                "---",
                "",
                packet_text,
                "",
            ]
        )

        index_records.append(
            {
                "Selection_Order":
                    review_row[
                        "Selection_Order"
                    ],
                "Case_ID":
                    case_id,
                "Report_Role":
                    report_role,
                "Evidence_Rows":
                    len(evidence_subset),
                "Context_Rows":
                    int(
                        contexts[
                            contexts["Case_ID"]
                            .astype(str)
                            .eq(case_id)
                        ].shape[0]
                    ),
                "Context_Summary_Rows":
                    len(
                        context_summary_subset
                    ),
                "Zero_Context_Features":
                    len(zero_context),
                "Source_Boundary_Rows":
                    len(boundary_subset),
                "Alignment_Rows":
                    len(alignment_subset),
                "Packet_Path":
                    str(
                        packet_path.relative_to(
                            ROOT
                        )
                    ),
            }
        )

    BUNDLE_OUTPUT.write_text(
        "\n".join(bundle_parts),
        encoding="utf-8",
    )

    index = pd.DataFrame(
        index_records
    ).sort_values(
        "Selection_Order"
    )

    index.to_csv(
        INDEX_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    expected_ids = set(
        review["Case_ID"]
        .astype(str)
    )

    packet_ids = set(
        index["Case_ID"]
        .astype(str)
    )

    assert packet_ids == expected_ids
    assert len(index) == 8
    assert BUNDLE_OUTPUT.exists()

    print(
        "\nPRIMARY CLOSE-READING REVIEW "
        "BUNDLE QA PASSED"
    )

    print("\nCases:", len(index))
    print("Bundle:", BUNDLE_OUTPUT)
    print("Index:", INDEX_OUTPUT)
    print("Packets:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
