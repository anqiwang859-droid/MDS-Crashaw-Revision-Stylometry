from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

import pandas as pd


TOKEN_RE = re.compile(
    r"[A-Za-z]+(?:['’][A-Za-z]+)*|['’][A-Za-z]+"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a light-normalised Crashaw corpus."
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
        help="Excel sheet name for an XLSX manifest.",
    )

    parser.add_argument(
        "--map",
        required=True,
        type=Path,
        help="Approved orthographic normalisation map.",
    )

    parser.add_argument(
        "--output-root",
        required=True,
        type=Path,
        help="Root directory for normalised texts.",
    )

    parser.add_argument(
        "--output-manifest",
        required=True,
        type=Path,
        help="Output normalised Pair Manifest CSV.",
    )

    parser.add_argument(
        "--report",
        required=True,
        type=Path,
        help="Output normalisation report CSV.",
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


def load_mapping(
    map_path: Path,
) -> dict[str, str]:
    mapping_table = pd.read_csv(
        map_path
    )

    required = {
        "Original_Form",
        "Later_Form",
        "Apply",
        "Normalised_Form",
    }

    missing = (
        required
        - set(mapping_table.columns)
    )

    if missing:
        raise ValueError(
            "Normalisation map is missing columns: "
            + ", ".join(sorted(missing))
        )

    mapping: dict[str, str] = {}

    approved = mapping_table[
        mapping_table["Apply"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(
            {
                "yes",
                "y",
                "true",
                "1",
            }
        )
    ]

    for _, row in approved.iterrows():
        original_form = safe_value(
            row["Original_Form"]
        ).lower()

        later_form = safe_value(
            row["Later_Form"]
        ).lower()

        normalised_form = safe_value(
            row["Normalised_Form"]
        ).lower()

        if not normalised_form:
            raise ValueError(
                "Approved mapping has no Normalised_Form: "
                f"{original_form} / {later_form}"
            )

        if re.search(r"\s", normalised_form):
            raise ValueError(
                "Normalised_Form must be one token: "
                f"{normalised_form}"
            )

        for source_form in {
            original_form,
            later_form,
        }:
            existing = mapping.get(
                source_form
            )

            if (
                existing
                and existing != normalised_form
            ):
                raise ValueError(
                    "Conflicting mapping for "
                    f"{source_form}: "
                    f"{existing} / {normalised_form}"
                )

            mapping[source_form] = (
                normalised_form
            )

    return mapping


def derive_output_path(
    input_path: Path,
    project_root: Path,
    output_root: Path,
) -> Path:
    try:
        relative = input_path.relative_to(
            project_root
        )
    except ValueError:
        relative = Path(
            input_path.parent.name
        ) / input_path.name

    parts = list(relative.parts)

    if "02_clean" in parts:
        index = parts.index(
            "02_clean"
        )

        remaining = Path(
            *parts[index + 1:]
        )
    else:
        remaining = Path(
            input_path.parent.name
        ) / input_path.name

    output_name = (
        f"{remaining.stem}_normalised"
        f"{remaining.suffix}"
    )

    return (
        output_root
        / remaining.parent
        / output_name
    )


def normalise_token(
    token: str,
    mapping: dict[str, str],
) -> tuple[str, bool]:
    token = unicodedata.normalize(
        "NFC",
        token,
    )

    token = (
        token
        .replace("’", "'")
        .lower()
    )

    normalised = mapping.get(
        token,
        token,
    )

    return (
        normalised,
        normalised != token,
    )


def count_stanzas(text: str) -> int:
    stripped = text.strip()

    if not stripped:
        return 0

    return len(
        re.split(
            r"\n\s*\n",
            stripped,
        )
    )


def normalise_file(
    input_path: Path,
    output_path: Path,
    mapping: dict[str, str],
) -> dict[str, object]:
    text = input_path.read_text(
        encoding="utf-8-sig"
    )

    text = (
        text
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )

    output_lines: list[str] = []

    original_token_count = 0
    normalised_token_count = 0
    mapped_occurrences = 0
    changed_types: set[str] = set()

    for line in text.splitlines():
        if not line.strip():
            output_lines.append("")
            continue

        tokens = TOKEN_RE.findall(
            line
        )

        normalised_tokens: list[str] = []

        for token in tokens:
            original_token_count += 1

            normalised_token, changed = (
                normalise_token(
                    token,
                    mapping,
                )
            )

            normalised_tokens.append(
                normalised_token
            )

            normalised_token_count += 1

            if changed:
                mapped_occurrences += 1
                changed_types.add(
                    token.lower()
                )

        output_lines.append(
            " ".join(normalised_tokens)
        )

    normalised_text = (
        "\n".join(output_lines)
        .strip()
        + "\n"
    )

    if (
        original_token_count
        != normalised_token_count
    ):
        raise ValueError(
            "Token count changed during normalisation: "
            f"{input_path}"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        normalised_text,
        encoding="utf-8",
    )

    return {
        "Input_File": str(input_path),
        "Output_File": str(output_path),
        "Original_Token_Count": (
            original_token_count
        ),
        "Normalised_Token_Count": (
            normalised_token_count
        ),
        "Mapped_Occurrences": (
            mapped_occurrences
        ),
        "Mapped_Types": len(
            changed_types
        ),
        "Original_Line_Count": sum(
            1
            for line in text.splitlines()
            if line.strip()
        ),
        "Normalised_Line_Count": sum(
            1
            for line in normalised_text.splitlines()
            if line.strip()
        ),
        "Original_Stanza_Count": (
            count_stanzas(text)
        ),
        "Normalised_Stanza_Count": (
            count_stanzas(
                normalised_text
            )
        ),
        "Status": "Completed",
    }


def main() -> None:
    args = parse_args()

    project_root = Path.cwd().resolve()

    manifest = load_manifest(
        args.manifest.resolve(),
        args.sheet,
    )

    mapping = load_mapping(
        args.map.resolve()
    )

    required_columns = {
        "Include",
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

    included_manifest = manifest[
        manifest["Include"].apply(
            is_included
        )
    ].copy()

    output_root = (
        args.output_root.resolve()
    )

    path_map: dict[str, str] = {}
    report_rows: list[dict[str, object]] = []

    input_paths: set[str] = set()

    for column in [
        "Original_Clean_File",
        "Later_Clean_File",
    ]:
        for value in included_manifest[column]:
            path_text = safe_value(value)

            if path_text:
                input_paths.add(
                    path_text
                )

    for path_text in sorted(
        input_paths
    ):
        input_path = resolve_path(
            project_root,
            path_text,
        )

        if not input_path.exists():
            raise FileNotFoundError(
                f"Input file not found: {input_path}"
            )

        output_path = derive_output_path(
            input_path,
            project_root,
            output_root,
        )

        result = normalise_file(
            input_path,
            output_path,
            mapping,
        )

        report_rows.append(
            result
        )

        try:
            relative_output = (
                output_path.relative_to(
                    project_root
                )
            )

            path_map[path_text] = str(
                relative_output
            )

        except ValueError:
            path_map[path_text] = str(
                output_path
            )

    normalised_manifest = (
        included_manifest.copy()
    )

    normalised_manifest[
        "Original_Clean_File"
    ] = normalised_manifest[
        "Original_Clean_File"
    ].apply(
        lambda value: path_map.get(
            safe_value(value),
            "",
        )
    )

    normalised_manifest[
        "Later_Clean_File"
    ] = normalised_manifest[
        "Later_Clean_File"
    ].apply(
        lambda value: path_map.get(
            safe_value(value),
            "",
        )
    )

    normalised_manifest[
        "Normalisation_Version"
    ] = "light_normalised_v1"

    args.output_manifest.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    normalised_manifest.to_csv(
        args.output_manifest,
        index=False,
        encoding="utf-8-sig",
    )

    report = pd.DataFrame(
        report_rows
    )

    args.report.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report.to_csv(
        args.report,
        index=False,
        encoding="utf-8-sig",
    )

    print(
        f"Approved mapping forms: {len(mapping)}"
    )
    print(
        f"Files normalised: {len(report)}"
    )
    print(
        f"Manifest: {args.output_manifest}"
    )
    print(
        f"Report: {args.report}"
    )


if __name__ == "__main__":
    main()