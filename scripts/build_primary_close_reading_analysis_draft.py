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

SUMMARY_DIR = (
    BASE_DIR
    / "primary_summary"
)

OUTPUT_DIR = (
    BASE_DIR
    / "analysis_records"
)

INDEX_PATH = (
    BASE_DIR
    / "close_reading_evidence_index.csv"
)

CASE_MANIFEST_PATH = (
    BASE_DIR
    / "close_reading_case_manifest.csv"
)

OVERVIEW_PATH = (
    SUMMARY_DIR
    / "primary_close_reading_quantitative_overview.csv"
)

PAIR_FEATURE_PATH = (
    SUMMARY_DIR
    / "primary_pair_top_feature_contributions.csv"
)

PAIR_VOCAB_PATH = (
    SUMMARY_DIR
    / "primary_pair_top_vocabulary_changes.csv"
)

FP_FEATURE_PATH = (
    SUMMARY_DIR
    / "primary_fp_group_preference_feature_contributions.csv"
)

FP_ASSIGNMENT_PATH = (
    SUMMARY_DIR
    / "primary_fp_feature_set_assignments.csv"
)

COVERAGE_PATH = (
    SUMMARY_DIR
    / "primary_feature_context_coverage.csv"
)

CONTEXT_PATH = (
    SUMMARY_DIR
    / "primary_context_source_attribution.csv"
)

BOUNDARY_PATH = (
    SUMMARY_DIR
    / "primary_unit_source_boundary_audit.csv"
)

TOKEN_MAP_PATH = (
    SUMMARY_DIR
    / "primary_exact500_token_source_map.csv"
)

SELECTION_PATH = (
    SUMMARY_DIR
    / "primary_source_candidate_selection_by_unit.csv"
)

ALIGNMENT_PATH = (
    BASE_DIR
    / "qa"
    / "pair_alignment_summary.csv"
)

DRAFT_OUTPUT = (
    OUTPUT_DIR
    / "close_reading_analysis_record_draft.csv"
)

EVIDENCE_OUTPUT = (
    OUTPUT_DIR
    / "close_reading_case_evidence_shortlist.csv"
)

DIGEST_OUTPUT = (
    OUTPUT_DIR
    / "close_reading_primary_case_digest.md"
)


CASE_PLANS = {
    "CORE_P005": {
        "Report_Placement":
            "Main results / corrected divergence",
        "Interpretive_Category":
            "Paratext-sensitive corrected divergence",
        "Draft_Observation": (
            "After removal of the edition-specific prose heading "
            "from CRA075, CORE_P005 no longer shows broad "
            "comparison-author convergence. The Later unit has "
            "a mean closeness advantage of approximately -0.0111, "
            "and only two of eight comparison authors move closer. "
            "Features such as will, have, would, you and i make "
            "local positive contributions, but these are outweighed "
            "by farther-moving features including each, o, thus, "
            "his and the. Source attribution places most observable "
            "evidence in CRA070 and CRA073, while CRA075 contributes "
            "only the final 54 tokens in 1646 and 50 tokens in the "
            "Later unit."
        ),
        "Relationship": (
            "The corrected result reverses the earlier interpretation "
            "of CORE_P005 as a strong convergence case. It now "
            "functions as evidence that a result apparently driven "
            "by revision may change direction when paratext is "
            "removed and the pooled 500-token window is rebuilt."
        ),
        "Alternative": (
            "The remaining negative shift may reflect local lexical "
            "changes, the unequal contribution of the three pooled "
            "poems, or fixed-window boundaries rather than a general "
            "movement away from Crashaw's established style."
        ),
        "Limitation": (
            "CORE_P005 pools CRA070, CRA073 and CRA075, and only a "
            "small part of CRA075 falls inside the 500-token unit. "
            "The result is therefore sensitive to source composition "
            "and cannot be interpreted as a uniform property of all "
            "three poems."
        ),
        "Conclusion": (
            "CORE_P005 should be reported as a corrected divergence "
            "and methodological caution. Its main value is to show "
            "how paratext removal and source-aware reconstruction can "
            "change the direction of an apparent stylometric effect."
        ),
        "Confidence": "Medium–High",
    },
    "CORE_P002": {
        "Report_Placement":
            "Main revised-pair result",
        "Interpretive_Category":
            "Strongest corrected revised convergence",
        "Draft_Observation": (
            "CORE_P002 shows the largest positive corrected "
            "comparison-author shift among the selected revised "
            "cases. The Later unit moves closer to seven of the "
            "eight comparison authors. The strongest features "
            "supporting convergence are on, this, be, is and a, "
            "while o, and and the work in the opposite direction. "
            "The 500-token unit combines CRA054, CRA056 and "
            "CRA058, so the signal is distributed across several "
            "source poems rather than attributable to one poem."
        ),
        "Relationship": (
            "This case provides the clearest quantitative example "
            "of revised convergence, but the source attribution "
            "shows that it is a pooled and internally distributed "
            "effect rather than a uniform stylistic movement."
        ),
        "Alternative": (
            "The positive direction may partly reflect local "
            "lexical revision, orthographic redistribution or "
            "the composition and boundaries of the pooled "
            "500-token unit rather than a broad transformation "
            "of Crashaw's authorial style."
        ),
        "Limitation": (
            "Because the fixed 500-token unit pools three source poems, the"
            "observed direction may partly reflect source composition and"
            "window boundaries. It therefore cannot demonstrate corpus-wide"
            "convergence on its own."
        ),
        "Conclusion": (
            "CORE_P002 should be used as the strongest local "
            "example of revised convergence, while retaining "
            "explicit source-composition and feature-selection "
            "caveats."
        ),
        "Confidence": "Medium",
    },
    "CORE_P007": {
        "Report_Placement":
            "Main revised-pair consistency result",
        "Interpretive_Category":
            "Most consistent revised convergence",
        "Draft_Observation": (
            "CORE_P007 moves closer to all eight comparison "
            "authors, making it the most directionally consistent "
            "revised case. The main convergence contributions are "
            "be, that, in and have, while a, and, to and his pull "
            "the Later version farther away. Unlike the pooled "
            "revised cases, both versions derive from the single "
            "source poem CRA106, reducing source-composition "
            "ambiguity."
        ),
        "Relationship": (
            "The agreement across all comparison authors supports "
            "a coherent local convergence pattern. Its single-"
            "source composition also makes the relationship "
            "between textual revision and stylometric direction "
            "clearer than in pooled cases."
        ),
        "Alternative": (
            "The result may still be driven by a small number of "
            "local function-word redistributions within the fixed "
            "500-token window rather than a general movement "
            "towards comparison-author style."
        ),
        "Limitation": (
            "The single-source design reduces pooling ambiguity, but the"
            "result still depends on one fixed 500-token window and a small"
            "group of high-contribution function words. It should not be"
            "generalized to the revised corpus as a whole."
        ),
        "Conclusion": (
            "CORE_P007 is the cleanest source-level convergence "
            "case, but it should be interpreted as a bounded "
            "revision effect rather than evidence of systematic "
            "authorial convergence."
        ),
        "Confidence": "Medium",
    },
    "CORE_P001": {
        "Report_Placement": "Main results",
        "Interpretive_Category":
            "Revised counterexample",
        "Draft_Observation": (
            "The Later version moves away from all eight "
            "comparison authors. The loss of when in CRA002 "
            "and increased use of my and it, especially the "
            "concentration of my in CRA047, outweigh the "
            "opposing contributions of yet, this and as."
        ),
        "Relationship": (
            "The balance of feature-level contributions is "
            "negative, matching the pair's negative mean "
            "closeness advantage."
        ),
        "Alternative": (
            "The movement may reflect the intensification of "
            "first-person devotional or elegiac voice in one "
            "component poem rather than a general move towards "
            "a uniquely Crashavian style."
        ),
        "Limitation": (
            "The exact-500 unit combines three poems, of which "
            "CRA002 and CRA047 supply most of the evidence while "
            "CRA050 contributes only about fifty tokens."
        ),
        "Conclusion": (
            "This counterexample shows that revision did not "
            "uniformly move Crashaw towards the comparison "
            "authors and could instead increase stylistic "
            "distinctiveness within the selected feature space."
        ),
        "Confidence": "Medium–High",
    },
    "CORE_P006": {
        "Report_Placement": "Main methods/results boundary",
        "Interpretive_Category":
            "Delta-invisible textual revision",
        "Draft_Observation": (
            "The two versions contain thirty-two differing word "
            "types but no changes among the retained 73 MFW. "
            "Most identified differences are orthographic, "
            "possessive, tokenisation or low-frequency lexical "
            "changes, including bosome/blossome, "
            "chatting/chatring, earths/earth's and wing d."
        ),
        "Relationship": (
            "Because none of the retained features changes, "
            "the pair has zero Delta movement despite visible "
            "textual variation."
        ),
        "Alternative": (
            "Some differences may result from transcription or "
            "normalisation rather than authorial revision; "
            "others, such as seed/feed or bosome/blossome, "
            "require checking against the edition witnesses."
        ),
        "Limitation": (
            "A zero value represents identity only in the "
            "retained MFW feature space and must not be treated "
            "as textual identity."
        ),
        "Conclusion": (
            "The case demonstrates the selective visibility of "
            "stylometry: Delta captures changes to retained "
            "high-frequency features but may ignore meaningful "
            "low-frequency lexical revision."
        ),
        "Confidence": "High for method; Medium for textual cause",
    },
    "CTRL_P003": {
        "Report_Placement": "Methods limitations",
        "Interpretive_Category":
            "Fixed-window comparability sensitivity",
        "Draft_Observation": (
            "Both units exactly reproduce positions 501–1000 "
            "of their respective versions of Music's Duel. "
            "However, earlier and local insertions, deletions, "
            "token splits and minor wording differences cause "
            "the two independently extracted windows to contain "
            "partly displaced material."
        ),
        "Relationship": (
            "The displacement changes several function-word "
            "counts and produces an unusually negative control "
            "shift, although the source attribution itself is "
            "fully correct."
        ),
        "Alternative": (
            "The result reflects chunk construction and textual "
            "processing sensitivity more plausibly than a "
            "substantive stylistic transformation."
        ),
        "Limitation": (
            "Fixed token positions are not guaranteed to mark "
            "equivalent textual passages when versions contain "
            "earlier insertions or deletions."
        ),
        "Conclusion": (
            "CTRL_P003 should be retained as a methodological "
            "QA example, not interpreted as literary evidence "
            "of control-text stylistic change."
        ),
        "Confidence": "High",
    },
    "GUT016 | GUT019": {
        "Report_Placement": "Appendix / brief supplementary result",
        "Interpretive_Category":
            "Stable external-family affinity",
        "Draft_Observation": (
            "The combined unit is nearest to a comparison-author "
            "group in all six independent feature sets, but the "
            "specific nearest author varies between Cowley, "
            "Davenant and Lovelace. Positive observed features "
            "are divided across the two poems: a and may occur "
            "in GUT016, more in GUT019, and for in both."
        ),
        "Relationship": (
            "The stable family-level result and unstable "
            "author-level result indicate broad external "
            "positioning rather than a specific author affinity."
        ),
        "Alternative": (
            "The classification may reflect generic royal, "
            "devotional or hymnic syntax shared across authors, "
            "as well as several zero-frequency features."
        ),
        "Limitation": (
            "The analytical unit combines two poems, so absent "
            "features cannot be attributed to one poem and the "
            "result should not be presented as poem-specific."
        ),
        "Conclusion": (
            "The case supports heterogeneous external affinity "
            "within FP1648 but not stable proximity to any one "
            "comparison author."
        ),
        "Confidence": "Medium",
    },
    "GUT020": {
        "Report_Placement": "Main FP1648 result",
        "Interpretive_Category":
            "Comparison-author-oriented FP1648 case",
        "Draft_Observation": (
            "GUT020 is nearest to a comparison-author group in "
            "five of six feature sets, most often Edmund Waller. "
            "Observed features favouring the primary nearest "
            "group include from, her, our and but, while several "
            "strong contributions arise from the absence of "
            "those, there, them and each."
        ),
        "Relationship": (
            "The result is produced by the combined distribution "
            "of present and absent high-frequency features, not "
            "by a single lexical resemblance."
        ),
        "Alternative": (
            "The apparent Waller affinity may derive from broad "
            "lyric or devotional grammatical patterns rather "
            "than direct stylistic influence."
        ),
        "Limitation": (
            "Nearest-group classification is relative to the "
            "selected corpus and parameter setting. One feature "
            "set instead places the poem nearest to a Crashaw "
            "control and another nearest to Davenant."
        ),
        "Conclusion": (
            "GUT020 provides evidence of local FP1648 "
            "heterogeneity and comparison-author proximity, "
            "without supporting an authorship or influence claim."
        ),
        "Confidence": "Medium–High",
    },
    "GUT002": {
        "Report_Placement": "Main FP1648 result",
        "Interpretive_Category":
            "Stable Crashaw-affinity FP1648 case",
        "Draft_Observation": (
            "GUT002 is nearest to a Crashaw control group in all "
            "six independent feature sets. Its primary-setting "
            "Crashaw affinity is supported by the distribution "
            "of now, as, own, is, but and it, alongside the "
            "absence-based contribution of do. The frequency of "
            "the and the absence of them and yet provide "
            "countervailing pressure towards Lovelace."
        ),
        "Relationship": (
            "The consistent family assignment across feature "
            "sets shows that the net profile remains closer to "
            "unchanged Crashaw controls despite several opposing "
            "individual features."
        ),
        "Alternative": (
            "The result may partly reflect devotional genre and "
            "the reuse of grammatical patterns common within "
            "Crashaw's sacred poetry."
        ),
        "Limitation": (
            "The analysis establishes relative corpus proximity, "
            "not proof that the Gutenberg text exactly represents "
            "an uncontaminated 1648 witness."
        ),
        "Conclusion": (
            "GUT002 is a strong internal counterweight to the "
            "comparison-oriented FP1648 cases and supports "
            "continued aggregate Crashaw affinity."
        ),
        "Confidence": "High for affinity; Medium for witness status",
    },
}


def resolve_path(value):
    path = Path(str(value))

    if not path.is_absolute():
        path = ROOT / path

    return path


def clean_text(value):
    if pd.isna(value):
        return ""

    return str(value).strip()


def token_count(value):
    text = clean_text(value)

    if not text:
        return 0

    return len(text.split())


def format_source_composition(
    boundaries,
    case_id,
):
    subset = boundaries[
        boundaries["Case_ID"]
        .astype(str)
        .eq(case_id)
    ].copy()

    if subset.empty:
        return ""

    parts = []

    for version, group in (
        subset.groupby(
            "Version",
            sort=False,
        )
    ):
        source_parts = []

        for _, row in (
            group.sort_values(
                "Source_Order"
            )
            .iterrows()
        ):
            source_parts.append(
                (
                    f"{row['Source_ID']}="
                    f"{int(row['Attributed_Unit_Token_Count'])}"
                    " tokens"
                )
            )

        parts.append(
            f"{version}: "
            + "; ".join(source_parts)
        )

    return " || ".join(parts)


def select_context(
    contexts,
    case_id,
    target,
    preferred_version=None,
):
    subset = contexts[
        contexts["Case_ID"]
        .astype(str)
        .eq(case_id)
        & contexts["Target"]
        .astype(str)
        .eq(str(target))
    ].copy()

    if preferred_version:
        preferred = subset[
            subset["Version"]
            .astype(str)
            .eq(preferred_version)
        ]

        if not preferred.empty:
            subset = preferred

    if subset.empty:
        return {
            "Source_ID": "",
            "Version": "",
            "Position": "",
            "Context": "",
        }

    row = subset.sort_values(
        [
            "Version",
            "Position_1Based",
        ]
    ).iloc[0]

    return {
        "Source_ID":
            clean_text(
                row["Source_ID"]
            ),
        "Version":
            clean_text(
                row["Version"]
            ),
        "Position":
            row["Position_1Based"],
        "Context":
            clean_text(
                row["Context"]
            ),
    }


def source_for_operation(
    token_map,
    case_id,
    unit_id,
    version,
    position,
):
    subset = token_map[
        token_map["Case_ID"]
        .astype(str)
        .eq(case_id)
        & token_map["Unit_ID"]
        .astype(str)
        .eq(unit_id)
        & token_map["Version"]
        .astype(str)
        .eq(version)
        & token_map[
            "Unit_Position_1Based"
        ]
        .eq(position)
    ]

    if subset.empty:
        return ""

    return clean_text(
        subset.iloc[0][
            "Source_ID"
        ]
    )


def main():
    required_paths = [
        INDEX_PATH,
        CASE_MANIFEST_PATH,
        OVERVIEW_PATH,
        PAIR_FEATURE_PATH,
        PAIR_VOCAB_PATH,
        FP_FEATURE_PATH,
        FP_ASSIGNMENT_PATH,
        COVERAGE_PATH,
        CONTEXT_PATH,
        BOUNDARY_PATH,
        TOKEN_MAP_PATH,
        SELECTION_PATH,
        ALIGNMENT_PATH,
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(path)

    index = pd.read_csv(
        INDEX_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    cases = pd.read_csv(
        CASE_MANIFEST_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    overview = pd.read_csv(
        OVERVIEW_PATH,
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

    fp_assignments = pd.read_csv(
        FP_ASSIGNMENT_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    coverage = pd.read_csv(
        COVERAGE_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    contexts = pd.read_csv(
        CONTEXT_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    boundaries = pd.read_csv(
        BOUNDARY_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    token_map = pd.read_csv(
        TOKEN_MAP_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    selections = pd.read_csv(
        SELECTION_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    alignment = pd.read_csv(
        ALIGNMENT_PATH,
        encoding="utf-8-sig",
        low_memory=False,
    )

    primary = index[
        index["Priority"]
        .eq("Primary")
    ].copy()

    primary = primary.merge(
        cases[
            [
                "Case_ID",
                "Reading_Question",
                "Selection_Rationale",
            ]
        ],
        on="Case_ID",
        how="left",
        validate="one_to_one",
    )

    primary = primary.merge(
        overview[
            [
                "Case_ID",
                "Quantitative_Signal",
                "Primary_Nearest_Group",
                "Alternative_Group",
                "Feature_Set_Family_Result",
            ]
        ],
        on="Case_ID",
        how="left",
        validate="one_to_one",
    )

    draft_records = []
    evidence_records = []
    markdown_sections = []

    for _, case in (
        primary.sort_values(
            "Selection_Order"
        )
        .iterrows()
    ):
        case_id = str(
            case["Case_ID"]
        )

        if case_id not in CASE_PLANS:
            raise ValueError(
                f"No case plan for {case_id}."
            )

        plan = CASE_PLANS[
            case_id
        ]

        source_composition = (
            format_source_composition(
                boundaries,
                case_id,
            )
        )

        key_features = []
        representative_evidence = []

        if case["Case_Type"] in {
            "Revised Pair",
            "Control Pair",
        }:
            feature_subset = pair_features[
                pair_features["Case_ID"]
                .astype(str)
                .eq(case_id)
                & pair_features["Rank"]
                .le(5)
            ].copy()

            feature_subset = (
                feature_subset.sort_values(
                    [
                        "Direction",
                        "Rank",
                    ]
                )
            )

            for _, row in (
                feature_subset.iterrows()
            ):
                preferred_version = (
                    "Later"
                    if float(
                        row["RF_Later"]
                    )
                    > float(
                        row["RF_1646"]
                    )
                    else "1646"
                )

                context = select_context(
                    contexts,
                    case_id,
                    row["Feature"],
                    preferred_version,
                )

                key_features.append(
                    (
                        f"{row['Feature']} "
                        f"({row['Direction']}, "
                        f"{row['Contribution']:.6f})"
                    )
                )

                evidence_records.append(
                    {
                        "Selection_Order":
                            case[
                                "Selection_Order"
                            ],
                        "Case_ID": case_id,
                        "Evidence_Category":
                            "MFW contribution",
                        "Direction":
                            row["Direction"],
                        "Rank":
                            row["Rank"],
                        "Feature_or_Change":
                            row["Feature"],
                        "Metric_Value":
                            row["Contribution"],
                        "Source_ID":
                            context[
                                "Source_ID"
                            ],
                        "Version":
                            context[
                                "Version"
                            ],
                        "Position_1Based":
                            context[
                                "Position"
                            ],
                        "Evidence_Form":
                            "Observed feature context",
                        "Representative_Text":
                            context[
                                "Context"
                            ],
                    }
                )

                if (
                    int(row["Rank"]) <= 2
                    and context["Context"]
                ):
                    representative_evidence.append(
                        (
                            f"{row['Feature']} "
                            f"[{context['Source_ID']}, "
                            f"{context['Version']}]: "
                            f"{context['Context']}"
                        )
                    )

            vocabulary_subset = pair_vocab[
                pair_vocab["Case_ID"]
                .astype(str)
                .eq(case_id)
                & pair_vocab["Rank"]
                .le(5)
            ].copy()

            for _, row in (
                vocabulary_subset.iterrows()
            ):
                preferred_version = (
                    "Later"
                    if float(
                        row["Difference"]
                    ) > 0
                    else "1646"
                )

                context = select_context(
                    contexts,
                    case_id,
                    row["Token"],
                    preferred_version,
                )

                evidence_records.append(
                    {
                        "Selection_Order":
                            case[
                                "Selection_Order"
                            ],
                        "Case_ID": case_id,
                        "Evidence_Category":
                            "Vocabulary change",
                        "Direction": (
                            "Increased in Later"
                            if float(
                                row["Difference"]
                            ) > 0
                            else "Decreased in Later"
                        ),
                        "Rank":
                            row["Rank"],
                        "Feature_or_Change":
                            row["Token"],
                        "Metric_Value":
                            row["Difference"],
                        "Source_ID":
                            context[
                                "Source_ID"
                            ],
                        "Version":
                            context[
                                "Version"
                            ],
                        "Position_1Based":
                            context[
                                "Position"
                            ],
                        "Evidence_Form":
                            "Observed vocabulary context",
                        "Representative_Text":
                            context[
                                "Context"
                            ],
                    }
                )

            evidence_dir = resolve_path(
                case[
                    "Evidence_Directory"
                ]
            )

            operation_path = (
                evidence_dir
                / "token_sequence_differences.csv"
            )

            metadata_path = (
                evidence_dir
                / "case_unit_metadata.csv"
            )

            operations = pd.read_csv(
                operation_path,
                encoding="utf-8-sig",
                low_memory=False,
            )

            metadata = pd.read_csv(
                metadata_path,
                encoding="utf-8-sig",
                low_memory=False,
            )

            operations[
                "_Change_Size"
            ] = (
                operations[
                    "Tokens_1646"
                ]
                .apply(token_count)
                + operations[
                    "Tokens_Later"
                ]
                .apply(token_count)
            )

            operations = (
                operations.sort_values(
                    [
                        "_Change_Size",
                        "Start_1646_1Based",
                    ],
                    ascending=[
                        False,
                        True,
                    ],
                )
                .head(5)
            )

            unit_1646 = clean_text(
                metadata.loc[
                    metadata["Version"]
                    .eq("1646"),
                    "Unit_ID",
                ].iloc[0]
            )

            unit_later = clean_text(
                metadata.loc[
                    metadata["Version"]
                    .eq("Later"),
                    "Unit_ID",
                ].iloc[0]
            )

            for rank, (_, row) in enumerate(
                operations.iterrows(),
                start=1,
            ):
                later_tokens = clean_text(
                    row["Tokens_Later"]
                )

                if later_tokens:
                    version = "Later"
                    unit_id = unit_later
                    position = int(
                        row[
                            "Start_Later_1Based"
                        ]
                    )
                else:
                    version = "1646"
                    unit_id = unit_1646
                    position = int(
                        row[
                            "Start_1646_1Based"
                        ]
                    )

                source_id = (
                    source_for_operation(
                        token_map,
                        case_id,
                        unit_id,
                        version,
                        position,
                    )
                )

                change_text = (
                    f"{clean_text(row['Tokens_1646'])} "
                    f"→ "
                    f"{clean_text(row['Tokens_Later'])}"
                )

                evidence_records.append(
                    {
                        "Selection_Order":
                            case[
                                "Selection_Order"
                            ],
                        "Case_ID": case_id,
                        "Evidence_Category":
                            "Sequence change block",
                        "Direction":
                            row["Operation"],
                        "Rank": rank,
                        "Feature_or_Change":
                            change_text,
                        "Metric_Value":
                            row["_Change_Size"],
                        "Source_ID":
                            source_id,
                        "Version":
                            version,
                        "Position_1Based":
                            position,
                        "Evidence_Form":
                            "Aligned revision block",
                        "Representative_Text": (
                            "1646: "
                            f"{clean_text(row['Context_1646'])}"
                            " || Later: "
                            f"{clean_text(row['Context_Later'])}"
                        ),
                    }
                )

            pair_alignment = alignment[
                alignment["Case_ID"]
                .astype(str)
                .eq(case_id)
            ]

            if not pair_alignment.empty:
                alignment_note = (
                    "Aligned equal-token rate="
                    f"{float(pair_alignment.iloc[0]['Equal_Token_Rate']):.3f}; "
                    "same-position equality="
                    f"{float(pair_alignment.iloc[0]['Same_Position_Equal_Rate']):.3f}"
                )
            else:
                alignment_note = ""

        else:
            feature_subset = fp_features[
                fp_features["Case_ID"]
                .astype(str)
                .eq(case_id)
                & fp_features["Rank"]
                .le(10)
            ].copy()

            coverage_subset = coverage[
                coverage["Case_ID"]
                .astype(str)
                .eq(case_id)
                & coverage[
                    "Evidence_Type"
                ]
                .eq(
                    "FP group-preference feature"
                )
            ].copy()

            for _, row in (
                feature_subset.iterrows()
            ):
                coverage_row = (
                    coverage_subset[
                        coverage_subset[
                            "Target"
                        ]
                        .astype(str)
                        .eq(
                            str(
                                row[
                                    "Feature"
                                ]
                            )
                        )
                    ]
                )

                zero_context = bool(
                    not coverage_row.empty
                    and coverage_row.iloc[0][
                        "Zero_Context_Flag"
                    ]
                )

                context = select_context(
                    contexts,
                    case_id,
                    row["Feature"],
                    "FP1648",
                )

                if zero_context:
                    evidence_form = (
                        "Zero-frequency profile"
                    )

                    representative_text = (
                        "Feature absent from "
                        "the selected exact-500 unit."
                    )
                else:
                    evidence_form = (
                        "Observed feature context"
                    )

                    representative_text = (
                        context["Context"]
                    )

                key_features.append(
                    (
                        f"{row['Feature']} "
                        f"({row['Preference_Direction']}, "
                        f"{row['Preference_For_Nearest_Group']:.6f}, "
                        f"{evidence_form})"
                    )
                )

                evidence_records.append(
                    {
                        "Selection_Order":
                            case[
                                "Selection_Order"
                            ],
                        "Case_ID": case_id,
                        "Evidence_Category":
                            "FP group-preference feature",
                        "Direction":
                            row[
                                "Preference_Direction"
                            ],
                        "Rank": row["Rank"],
                        "Feature_or_Change":
                            row["Feature"],
                        "Metric_Value":
                            row[
                                "Preference_For_Nearest_Group"
                            ],
                        "Source_ID":
                            context[
                                "Source_ID"
                            ],
                        "Version":
                            "FP1648",
                        "Position_1Based":
                            context[
                                "Position"
                            ],
                        "Evidence_Form":
                            evidence_form,
                        "Representative_Text":
                            representative_text,
                    }
                )

                if (
                    int(row["Rank"]) <= 3
                ):
                    representative_evidence.append(
                        (
                            f"{row['Feature']}: "
                            f"{representative_text}"
                        )
                    )

            assignment_subset = (
                fp_assignments[
                    fp_assignments[
                        "Case_ID"
                    ]
                    .astype(str)
                    .eq(case_id)
                ]
                .sort_values(
                    "Unordered_Feature_Set_ID"
                )
            )

            alignment_note = (
                "Feature-set assignments: "
                + " | ".join(
                    (
                        assignment_subset[
                            "Unordered_Feature_Set_ID"
                        ].astype(str)
                        + "="
                        + assignment_subset[
                            "Nearest_External_Group"
                        ].astype(str)
                    ).tolist()
                )
            )

        full_reference_note = ""

        selection_subset = (
            selections[
                selections["Case_ID"]
                .astype(str)
                .eq(case_id)
            ]
        )

        if (
            case_id == "CTRL_P003"
            and not selection_subset.empty
        ):
            windows = (
                selection_subset[
                    [
                        "Version",
                        "Reference_Window_Start_1Based",
                        "Reference_Window_End_1Based",
                    ]
                ]
                .drop_duplicates()
                .sort_values("Version")
            )

            full_reference_note = (
                "Full-source windows: "
                + " | ".join(
                    (
                        windows["Version"]
                        .astype(str)
                        + "="
                        + windows[
                            "Reference_Window_Start_1Based"
                        ]
                        .astype(int)
                        .astype(str)
                        + "–"
                        + windows[
                            "Reference_Window_End_1Based"
                        ]
                        .astype(int)
                        .astype(str)
                    ).tolist()
                )
            )

        draft_records.append(
            {
                "Selection_Order":
                    case[
                        "Selection_Order"
                    ],
                "Case_ID": case_id,
                "Case_Type":
                    case["Case_Type"],
                "Case_Label":
                    case["Case_Label"],
                "Source_Titles":
                    case["Source_Titles"],
                "Report_Placement":
                    plan[
                        "Report_Placement"
                    ],
                "Interpretive_Category":
                    plan[
                        "Interpretive_Category"
                    ],
                "Reading_Question":
                    case[
                        "Reading_Question"
                    ],
                "Quantitative_Signal":
                    case[
                        "Quantitative_Signal"
                    ],
                "Source_Composition":
                    source_composition,
                "Key_Features":
                    " | ".join(
                        key_features[:10]
                    ),
                "Representative_Evidence":
                    " || ".join(
                        representative_evidence[
                            :6
                        ]
                    ),
                "Draft_Close_Reading_Observation":
                    plan[
                        "Draft_Observation"
                    ],
                "Relationship_To_Quantitative_Result":
                    plan[
                        "Relationship"
                    ],
                "Alternative_Explanation":
                    plan[
                        "Alternative"
                    ],
                "Methodological_Limitation":
                    plan[
                        "Limitation"
                    ],
                "Draft_Interpretive_Conclusion":
                    plan[
                        "Conclusion"
                    ],
                "Alignment_or_Parameter_Note":
                    alignment_note,
                "Full_Source_Window_Note":
                    full_reference_note,
                "Confidence":
                    plan["Confidence"],
                "Needs_Manual_Verification":
                    "Yes",
                "Manual_Verification_Status":
                    "Not reviewed",
                "Final_Use_In_Report":
                    "",
            }
        )

        markdown_sections.extend(
            [
                (
                    f"## {case_id}: "
                    f"{case['Case_Label']}"
                ),
                "",
                (
                    f"**Placement:** "
                    f"{plan['Report_Placement']}"
                ),
                "",
                (
                    f"**Quantitative signal:** "
                    f"{case['Quantitative_Signal']}"
                ),
                "",
                (
                    f"**Source composition:** "
                    f"{source_composition}"
                ),
                "",
                (
                    f"**Draft observation:** "
                    f"{plan['Draft_Observation']}"
                ),
                "",
                (
                    f"**Relationship to result:** "
                    f"{plan['Relationship']}"
                ),
                "",
                (
                    f"**Alternative explanation:** "
                    f"{plan['Alternative']}"
                ),
                "",
                (
                    f"**Limitation:** "
                    f"{plan['Limitation']}"
                ),
                "",
                (
                    f"**Draft conclusion:** "
                    f"{plan['Conclusion']}"
                ),
                "",
            ]
        )

    draft = pd.DataFrame(
        draft_records
    ).sort_values(
        "Selection_Order"
    )

    evidence = pd.DataFrame(
        evidence_records
    ).sort_values(
        [
            "Selection_Order",
            "Evidence_Category",
            "Rank",
        ]
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    draft.to_csv(
        DRAFT_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    evidence.to_csv(
        EVIDENCE_OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    DIGEST_OUTPUT.write_text(
        (
            "# Primary close-reading case digest\n\n"
            "This file contains automatically generated "
            "analytical drafts. All passages and claims "
            "require manual verification before inclusion "
            "in the report.\n\n"
            + "\n".join(
                markdown_sections
            )
        ),
        encoding="utf-8",
    )

    print(
        "\nCLOSE-READING ANALYSIS DRAFT"
    )
    print("=" * 190)

    print(
        draft[
            [
                "Selection_Order",
                "Case_ID",
                "Report_Placement",
                "Interpretive_Category",
                "Quantitative_Signal",
                "Source_Composition",
                "Confidence",
            ]
        ].to_string(index=False)
    )

    print(
        "\nEVIDENCE SHORTLIST SUMMARY"
    )
    print("=" * 190)

    summary = (
        evidence.groupby(
            [
                "Case_ID",
                "Evidence_Category",
                "Evidence_Form",
            ],
            as_index=False,
        )
        .agg(
            Evidence_Rows=(
                "Feature_or_Change",
                "count",
            ),
            Sources=(
                "Source_ID",
                lambda values:
                    " | ".join(
                        sorted(
                            {
                                str(value)
                                for value in values
                                if str(value)
                                and str(value)
                                != "nan"
                            }
                        )
                    ),
            ),
        )
    )

    print(
        summary.to_string(
            index=False
        )
    )

    print("\nQA")
    print("=" * 190)

    print(
        "Draft cases:",
        len(draft),
    )

    print(
        "Evidence rows:",
        len(evidence),
    )

    print(
        "Main results cases:",
        int(
            draft[
                "Report_Placement"
            ]
            .str.contains(
                "Main",
                case=False,
                na=False,
            )
            .sum()
        ),
    )

    print(
        "Cases requiring manual verification:",
        int(
            draft[
                "Needs_Manual_Verification"
            ]
            .eq("Yes")
            .sum()
        ),
    )

    expected_primary_ids = set(
        primary[
            "Case_ID"
        ]
        .dropna()
        .astype(str)
    )

    observed_draft_ids = set(
        draft[
            "Case_ID"
        ]
        .dropna()
        .astype(str)
    )

    assert observed_draft_ids == (
        expected_primary_ids
    ), (
        "Draft case IDs differ from the "
        "current Primary evidence index. "
        "Missing: "
        f"{sorted(expected_primary_ids - observed_draft_ids)}; "
        "Unexpected: "
        f"{sorted(observed_draft_ids - expected_primary_ids)}."
    )

    assert len(draft) == (
        len(expected_primary_ids)
    )

    assert (
        draft["Case_ID"]
        .nunique()
        == len(expected_primary_ids)
    )
    assert (
        draft[
            "Needs_Manual_Verification"
        ]
        .eq("Yes")
        .all()
    )

    print(
        "\nCLOSE-READING ANALYSIS "
        "DRAFT QA PASSED"
    )

    print("\nOutputs:")
    print(DRAFT_OUTPUT)
    print(EVIDENCE_OUTPUT)
    print(DIGEST_OUTPUT)


if __name__ == "__main__":
    main()
