#!/usr/bin/env python3
"""
Build the analysis manifest and whole-text descriptive statistics for the
Crashaw FP1648 Gutenberg cohort.

Inputs
------
1. The audited candidate CSV containing the 17 included texts.
2. The normalised manifest produced by normalise_corpus.py.
3. The directory containing the 17 cleaned, unnormalised texts.

Outputs
-------
- CRA_FP1648_Gutenberg_analysis_manifest.csv
- CRA_FP1648_Gutenberg_descriptive_by_text.csv
- CRA_FP1648_Gutenberg_descriptive_by_group.csv
- CRA_FP1648_Gutenberg_descriptive_summary.txt

The script does not create chunks and does not run PCA/Delta.
"""

from __future__ import annotations

import argparse
import csv
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable


TOKEN_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*|['’][A-Za-z]+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the FP1648 analysis manifest and whole-text "
            "descriptive statistics."
        )
    )
    parser.add_argument(
        "--candidates-csv",
        required=True,
        type=Path,
        help="Audited FP1648 candidates CSV.",
    )
    parser.add_argument(
        "--normalised-manifest",
        required=True,
        type=Path,
        help="Normalised manifest created by normalise_corpus.py.",
    )
    parser.add_argument(
        "--clean-dir",
        required=True,
        type=Path,
        help="Directory containing cleaned FP1648 TXT files.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory for analysis manifests and descriptive reports.",
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        default=17,
        help="Expected number of included texts. Default: 17.",
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(
            handle,
            delimiter=",",
            quotechar='"',
            doublequote=True,
        )
        return [
            {
                (key or "").strip().lstrip("\ufeff"): (value or "").strip()
                for key, value in row.items()
            }
            for row in reader
        ]


def write_csv(
    path: Path,
    rows: list[dict[str, object]],
    fieldnames: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def is_yes(value: str) -> bool:
    return (value or "").strip().casefold() in {"yes", "y", "true", "1"}


def resolve_project_path(path_text: str, project_root: Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return project_root / path


def tokens_from_text(text: str) -> list[str]:
    return [
        token.replace("’", "'").lower()
        for token in TOKEN_RE.findall(text)
    ]


def mattr(tokens: list[str], window: int) -> float | None:
    """Mean average type-token ratio using a fixed rolling window."""
    if len(tokens) < window:
        return None

    values: list[float] = []
    for start in range(0, len(tokens) - window + 1):
        segment = tokens[start : start + window]
        values.append(len(set(segment)) / window)

    return sum(values) / len(values)


def round_or_blank(value: float | None, digits: int = 6) -> object:
    if value is None:
        return ""
    return round(value, digits)


def safe_mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return statistics.mean(values) if values else None


def safe_median(values: Iterable[float]) -> float | None:
    values = list(values)
    return statistics.median(values) if values else None


def group_summary(
    group_name: str,
    rows: list[dict[str, object]],
) -> dict[str, object]:
    clean_counts = [int(row["Clean_Tokens"]) for row in rows]
    norm_counts = [int(row["Normalised_Tokens"]) for row in rows]

    clean_mattr_50 = [
        float(row["Clean_MATTR_50"])
        for row in rows
        if row["Clean_MATTR_50"] != ""
    ]
    norm_mattr_50 = [
        float(row["Normalised_MATTR_50"])
        for row in rows
        if row["Normalised_MATTR_50"] != ""
    ]
    clean_mattr_100 = [
        float(row["Clean_MATTR_100"])
        for row in rows
        if row["Clean_MATTR_100"] != ""
    ]
    norm_mattr_100 = [
        float(row["Normalised_MATTR_100"])
        for row in rows
        if row["Normalised_MATTR_100"] != ""
    ]

    return {
        "Analysis_Group": group_name,
        "Text_Count": len(rows),
        "Total_Clean_Tokens": sum(clean_counts),
        "Mean_Clean_Tokens": round(statistics.mean(clean_counts), 3),
        "Median_Clean_Tokens": round(statistics.median(clean_counts), 3),
        "Minimum_Clean_Tokens": min(clean_counts),
        "Maximum_Clean_Tokens": max(clean_counts),
        "Eligible_250_Count": sum(
            1 for row in rows if row["Eligible_250"] == "Yes"
        ),
        "Eligible_500_Count": sum(
            1 for row in rows if row["Eligible_500"] == "Yes"
        ),
        "Mean_Clean_MATTR_50": round_or_blank(
            safe_mean(clean_mattr_50)
        ),
        "Median_Clean_MATTR_50": round_or_blank(
            safe_median(clean_mattr_50)
        ),
        "Mean_Normalised_MATTR_50": round_or_blank(
            safe_mean(norm_mattr_50)
        ),
        "Median_Normalised_MATTR_50": round_or_blank(
            safe_median(norm_mattr_50)
        ),
        "Texts_With_MATTR_100": len(clean_mattr_100),
        "Mean_Clean_MATTR_100": round_or_blank(
            safe_mean(clean_mattr_100)
        ),
        "Mean_Normalised_MATTR_100": round_or_blank(
            safe_mean(norm_mattr_100)
        ),
        "Token_Count_Match": (
            "Yes" if clean_counts == norm_counts else "No"
        ),
    }


def main() -> int:
    args = parse_args()
    project_root = Path.cwd().resolve()

    for path in (
        args.candidates_csv,
        args.normalised_manifest,
        args.clean_dir,
    ):
        if not path.exists():
            raise FileNotFoundError(f"Input not found: {path}")

    candidates = read_csv(args.candidates_csv)
    included = [
        row
        for row in candidates
        if is_yes(row.get("Include_Exploratory_Analysis", ""))
    ]

    if len(included) != args.expected_count:
        raise ValueError(
            f"Expected {args.expected_count} included candidate rows, "
            f"found {len(included)}."
        )

    normalised_rows = read_csv(args.normalised_manifest)
    normalised_by_id: dict[str, dict[str, str]] = {}

    for row in normalised_rows:
        text_id = (
            row.get("Text_ID")
            or row.get("Gutenberg_ID")
            or row.get("Poem_ID")
            or ""
        ).strip()

        if text_id:
            if text_id in normalised_by_id:
                raise ValueError(
                    f"Duplicate Text_ID in normalised manifest: {text_id}"
                )
            normalised_by_id[text_id] = row

    analysis_rows: list[dict[str, object]] = []
    descriptive_rows: list[dict[str, object]] = []

    for candidate in sorted(
        included,
        key=lambda row: row["Gutenberg_ID"],
    ):
        gid = candidate["Gutenberg_ID"].strip()

        if candidate.get("First_Appearance_Verified", "").strip() != "1648":
            raise ValueError(
                f"{gid} is included but First_Appearance_Verified is not 1648."
            )

        clean_path = (
            args.clean_dir
            / f"{gid}_FP1648_Gutenberg_clean.txt"
        ).resolve()

        if not clean_path.exists():
            raise FileNotFoundError(
                f"Clean text not found for {gid}: {clean_path}"
            )

        normalised_row = normalised_by_id.get(gid)
        if normalised_row is None:
            raise ValueError(
                f"{gid} is missing from the normalised manifest."
            )

        normalised_path_text = (
            normalised_row.get("Later_Clean_File")
            or normalised_row.get("Normalised_File")
            or normalised_row.get("Output_File")
            or ""
        ).strip()

        if not normalised_path_text:
            raise ValueError(
                f"No normalised output path recorded for {gid}."
            )

        normalised_path = resolve_project_path(
            normalised_path_text,
            project_root,
        ).resolve()

        if not normalised_path.exists():
            raise FileNotFoundError(
                f"Normalised text not found for {gid}: {normalised_path}"
            )

        clean_text = clean_path.read_text(
            encoding="utf-8-sig"
        )
        normalised_text = normalised_path.read_text(
            encoding="utf-8-sig"
        )

        clean_tokens = tokens_from_text(clean_text)
        normalised_tokens = tokens_from_text(normalised_text)

        if len(clean_tokens) != len(normalised_tokens):
            raise ValueError(
                f"Token-count mismatch for {gid}: "
                f"clean={len(clean_tokens)}, "
                f"normalised={len(normalised_tokens)}"
            )

        clean_types = len(set(clean_tokens))
        normalised_types = len(set(normalised_tokens))

        clean_mattr_50 = mattr(clean_tokens, 50)
        norm_mattr_50 = mattr(normalised_tokens, 50)
        clean_mattr_100 = mattr(clean_tokens, 100)
        norm_mattr_100 = mattr(normalised_tokens, 100)

        try:
            clean_relative = clean_path.relative_to(project_root)
        except ValueError:
            clean_relative = clean_path

        try:
            norm_relative = normalised_path.relative_to(project_root)
        except ValueError:
            norm_relative = normalised_path

        clean_count = len(clean_tokens)
        norm_count = len(normalised_tokens)

        notes = (
            "First published in 1648; analytical text taken from "
            "the Gutenberg/Grosart edition. Textual basis retained "
            "as a metadata and sensitivity variable."
        )

        analysis_row = {
            "Text_ID": gid,
            "Gutenberg_ID": gid,
            "Title": candidate.get("Gutenberg_Title", ""),
            "First_Appearance": "1648",
            "Gutenberg_Text_Basis": candidate.get(
                "Gutenberg_Text_Basis_Verified",
                "",
            ),
            "Analysis_Group": candidate.get("Analysis_Group", ""),
            "Main_Corpus_Group": "CRA_FP1648_GUTENBERG",
            "Clean_File": str(clean_relative),
            "Normalised_File": str(norm_relative),
            "Clean_Tokens": clean_count,
            "Normalised_Tokens": norm_count,
            "Include_Whole_Poem": "Yes",
            "Eligible_250": "Yes" if clean_count >= 250 else "No",
            "Eligible_500": "Yes" if clean_count >= 500 else "No",
            "Notes": notes,
        }
        analysis_rows.append(analysis_row)

        descriptive_rows.append(
            {
                **analysis_row,
                "Clean_Types": clean_types,
                "Normalised_Types": normalised_types,
                "Clean_TTR": round(
                    clean_types / clean_count,
                    6,
                ),
                "Normalised_TTR": round(
                    normalised_types / norm_count,
                    6,
                ),
                "Clean_MATTR_50": round_or_blank(
                    clean_mattr_50
                ),
                "Normalised_MATTR_50": round_or_blank(
                    norm_mattr_50
                ),
                "Clean_MATTR_100": round_or_blank(
                    clean_mattr_100
                ),
                "Normalised_MATTR_100": round_or_blank(
                    norm_mattr_100
                ),
            }
        )

    if len(analysis_rows) != args.expected_count:
        raise ValueError(
            f"Expected {args.expected_count} analysis rows, "
            f"built {len(analysis_rows)}."
        )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = (
        output_dir
        / "CRA_FP1648_Gutenberg_analysis_manifest.csv"
    )
    by_text_path = (
        output_dir
        / "CRA_FP1648_Gutenberg_descriptive_by_text.csv"
    )
    by_group_path = (
        output_dir
        / "CRA_FP1648_Gutenberg_descriptive_by_group.csv"
    )
    summary_path = (
        output_dir
        / "CRA_FP1648_Gutenberg_descriptive_summary.txt"
    )

    analysis_fields = [
        "Text_ID",
        "Gutenberg_ID",
        "Title",
        "First_Appearance",
        "Gutenberg_Text_Basis",
        "Analysis_Group",
        "Main_Corpus_Group",
        "Clean_File",
        "Normalised_File",
        "Clean_Tokens",
        "Normalised_Tokens",
        "Include_Whole_Poem",
        "Eligible_250",
        "Eligible_500",
        "Notes",
    ]

    descriptive_fields = analysis_fields + [
        "Clean_Types",
        "Normalised_Types",
        "Clean_TTR",
        "Normalised_TTR",
        "Clean_MATTR_50",
        "Normalised_MATTR_50",
        "Clean_MATTR_100",
        "Normalised_MATTR_100",
    ]

    write_csv(
        manifest_path,
        analysis_rows,
        analysis_fields,
    )
    write_csv(
        by_text_path,
        descriptive_rows,
        descriptive_fields,
    )

    groups: dict[str, list[dict[str, object]]] = {}
    for row in descriptive_rows:
        group = str(row["Analysis_Group"])
        groups.setdefault(group, []).append(row)

    group_rows = [
        group_summary(group, rows)
        for group, rows in sorted(groups.items())
    ]
    group_rows.append(
        group_summary(
            "CRA_FP1648_GUTENBERG_ALL",
            descriptive_rows,
        )
    )

    group_fields = [
        "Analysis_Group",
        "Text_Count",
        "Total_Clean_Tokens",
        "Mean_Clean_Tokens",
        "Median_Clean_Tokens",
        "Minimum_Clean_Tokens",
        "Maximum_Clean_Tokens",
        "Eligible_250_Count",
        "Eligible_500_Count",
        "Mean_Clean_MATTR_50",
        "Median_Clean_MATTR_50",
        "Mean_Normalised_MATTR_50",
        "Median_Normalised_MATTR_50",
        "Texts_With_MATTR_100",
        "Mean_Clean_MATTR_100",
        "Mean_Normalised_MATTR_100",
        "Token_Count_Match",
    ]

    write_csv(
        by_group_path,
        group_rows,
        group_fields,
    )

    combined = group_rows[-1]
    under_250 = [
        row["Text_ID"]
        for row in analysis_rows
        if row["Eligible_250"] == "No"
    ]
    under_500 = [
        row["Text_ID"]
        for row in analysis_rows
        if row["Eligible_500"] == "No"
    ]

    basis_counts = Counter(
        str(row["Gutenberg_Text_Basis"])
        for row in analysis_rows
    )
    analysis_group_counts = Counter(
        str(row["Analysis_Group"])
        for row in analysis_rows
    )

    summary_lines = [
        "CRA FP1648 Gutenberg descriptive summary",
        "=" * 48,
        f"Texts: {combined['Text_Count']}",
        f"Total clean tokens: {combined['Total_Clean_Tokens']}",
        f"Mean clean tokens: {combined['Mean_Clean_Tokens']}",
        f"Median clean tokens: {combined['Median_Clean_Tokens']}",
        f"Minimum clean tokens: {combined['Minimum_Clean_Tokens']}",
        f"Maximum clean tokens: {combined['Maximum_Clean_Tokens']}",
        f"Eligible for 250-token analysis: {combined['Eligible_250_Count']}",
        f"Eligible for 500-token analysis: {combined['Eligible_500_Count']}",
        (
            "Mean clean MATTR (50-token window): "
            f"{combined['Mean_Clean_MATTR_50']}"
        ),
        (
            "Mean normalised MATTR (50-token window): "
            f"{combined['Mean_Normalised_MATTR_50']}"
        ),
        "",
        "Analysis-group counts:",
    ]

    for group, count in sorted(analysis_group_counts.items()):
        summary_lines.append(f"- {group}: {count}")

    summary_lines.extend(["", "Gutenberg textual-basis counts:"])
    for basis, count in sorted(basis_counts.items()):
        summary_lines.append(f"- {basis}: {count}")

    summary_lines.extend(
        [
            "",
            "Texts below 250 tokens:",
            "- " + ", ".join(under_250) if under_250 else "- None",
            "",
            "Texts below 500 tokens:",
            "- " + ", ".join(under_500) if under_500 else "- None",
            "",
            "Method note:",
            (
                "- MATTR_50 is available for all texts. MATTR_100 is left "
                "blank for texts shorter than 100 tokens."
            ),
            (
                "- Eligibility flags are descriptive only; chunks have not "
                "been created by this script."
            ),
            (
                "- Cleaned-unnormalised and normalised token counts must match."
            ),
            "",
            "QC PASSED",
        ]
    )

    summary_path.write_text(
        "\n".join(summary_lines) + "\n",
        encoding="utf-8",
    )

    print("\n".join(summary_lines))
    print("")
    print(f"Analysis manifest: {manifest_path}")
    print(f"By-text statistics: {by_text_path}")
    print(f"By-group statistics: {by_group_path}")
    print(f"Summary: {summary_path}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
