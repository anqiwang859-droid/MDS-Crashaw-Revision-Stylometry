from __future__ import annotations

import argparse
import difflib
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd


TOKEN_RE = re.compile(
    r"[A-Za-z]+(?:['’][A-Za-z]+)*|['’][A-Za-z]+"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract one-to-one spelling candidates "
            "from Unchanged Control text pairs."
        )
    )

    parser.add_argument(
        "--manifest",
        required=True,
        type=Path,
        help="Pair Manifest workbook or CSV.",
    )

    parser.add_argument(
        "--sheet",
        default="Pair_Manifest",
        help="Excel sheet name when the manifest is an XLSX file.",
    )

    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output CSV for normalisation candidates.",
    )

    return parser.parse_args()


def safe_value(value: object) -> str:
    if pd.isna(value):
        return ""

    return str(value).strip()


def is_included(value: object) -> bool:
    return safe_value(value).lower() in {
        "yes",
        "y",
        "true",
        "1",
    }


def load_manifest(
    path: Path,
    sheet: str,
) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)

    return pd.read_excel(
        path,
        sheet_name=sheet,
        engine="openpyxl",
    )


def resolve_path(
    project_root: Path,
    path_value: object,
) -> Path:
    path = Path(safe_value(path_value))

    if path.is_absolute():
        return path

    return project_root / path


def read_tokens(path: Path) -> list[str]:
    text = path.read_text(
        encoding="utf-8-sig"
    )

    text = (
        text
        .replace("’", "'")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )

    return [
        token.lower()
        for token in TOKEN_RE.findall(text)
    ]


def main() -> None:
    args = parse_args()

    project_root = Path.cwd().resolve()
    manifest_path = args.manifest.resolve()

    manifest = load_manifest(
        manifest_path,
        args.sheet,
    )

    required_columns = {
        "Include",
        "Poem_ID",
        "Analytical_Role",
        "Original_Clean_File",
        "Later_Clean_File",
    }

    missing = (
        required_columns
        - set(manifest.columns)
    )

    if missing:
        raise ValueError(
            "Manifest is missing columns: "
            + ", ".join(sorted(missing))
        )

    controls = manifest[
        manifest["Include"].apply(
            is_included
        )
        & manifest["Analytical_Role"]
        .fillna("")
        .astype(str)
        .str.contains(
            "Unchanged Control",
            case=False,
            regex=False,
        )
    ].copy()

    occurrences: dict[
        tuple[str, str],
        int,
    ] = defaultdict(int)

    poems: dict[
        tuple[str, str],
        set[str],
    ] = defaultdict(set)

    for _, row in controls.iterrows():
        poem_id = safe_value(
            row["Poem_ID"]
        )

        original_path = resolve_path(
            project_root,
            row["Original_Clean_File"],
        )

        later_path = resolve_path(
            project_root,
            row["Later_Clean_File"],
        )

        original_tokens = read_tokens(
            original_path
        )

        later_tokens = read_tokens(
            later_path
        )

        matcher = difflib.SequenceMatcher(
            None,
            original_tokens,
            later_tokens,
            autojunk=False,
        )

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag != "replace":
                continue

            # Only collect simple one-token-to-one-token replacements.
            if (i2 - i1) != 1 or (j2 - j1) != 1:
                continue

            original_form = original_tokens[i1]
            later_form = later_tokens[j1]

            if original_form == later_form:
                continue

            key = (
                original_form,
                later_form,
            )

            occurrences[key] += 1
            poems[key].add(poem_id)

    rows: list[dict[str, object]] = []

    for (
        original_form,
        later_form,
    ), count in occurrences.items():
        character_similarity = (
            difflib.SequenceMatcher(
                None,
                original_form,
                later_form,
            ).ratio()
        )

        length_difference = (
            len(later_form)
            - len(original_form)
        )

        likely_orthographic = (
            character_similarity >= 0.75
            and abs(length_difference) <= 2
        )

        rows.append(
            {
                "Original_Form": original_form,
                "Later_Form": later_form,
                "Occurrence_Count": count,
                "Poem_Count": len(
                    poems[
                        (
                            original_form,
                            later_form,
                        )
                    ]
                ),
                "Poem_IDs": " | ".join(
                    sorted(
                        poems[
                            (
                                original_form,
                                later_form,
                            )
                        ]
                    )
                ),
                "Character_Similarity": (
                    character_similarity
                ),
                "Length_Difference": (
                    length_difference
                ),
                "Candidate_Flag": (
                    "Likely orthographic"
                    if likely_orthographic
                    else "Review carefully"
                ),
                "Apply": "",
                "Normalised_Form": "",
                "Rule_Type": "",
                "Notes": "",
            }
        )

    candidates = pd.DataFrame(rows)

    if candidates.empty:
        raise ValueError(
            "No one-to-one replacement candidates were found."
        )

    candidates = candidates.sort_values(
        by=[
            "Poem_Count",
            "Occurrence_Count",
            "Character_Similarity",
        ],
        ascending=[
            False,
            False,
            False,
        ],
    )

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    candidates.to_csv(
        args.output,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        f"Control pairs analysed: {len(controls)}"
    )
    print(
        f"Candidates generated: {len(candidates)}"
    )
    print(
        f"Output: {args.output}"
    )


if __name__ == "__main__":
    main()