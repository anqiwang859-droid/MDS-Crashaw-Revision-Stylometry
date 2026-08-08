#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)*")


@dataclass
class SourceText:
    text_id: str
    title: str
    analysis_group: str
    text_basis: str
    source_path: Path
    tokens: list[str]


@dataclass
class SingleUnit:
    unit_number: int
    analysis_group: str
    text_basis: str
    unit_type: str
    source_text_ids: list[str]
    source_titles: list[str]
    source_files: list[str]
    tokens: list[str]
    notes: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build single-version stylometric units for the Crashaw FP1648 "
            "Gutenberg cohort. Short texts are pooled at poem boundaries; "
            "long texts are split into fixed-length chunks."
        )
    )
    parser.add_argument("--analysis-manifest", required=True, type=Path)
    parser.add_argument(
        "--file-column",
        default="Normalised_File",
        help="Manifest column containing the text path. Default: Normalised_File.",
    )
    parser.add_argument(
        "--include-column",
        default="Include_Whole_Poem",
        help="Manifest inclusion column. Default: Include_Whole_Poem.",
    )
    parser.add_argument(
        "--pool-by-column",
        default="Analysis_Group",
        help=(
            "Pool texts only within this metadata column. "
            "Default: Analysis_Group, which keeps GUT1648 and GUT1652 apart."
        ),
    )
    parser.add_argument("--target-tokens", required=True, type=int)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--output-manifest", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument(
        "--long-poem-factor",
        type=float,
        default=1.5,
        help=(
            "Split a source text internally when its length is at least this "
            "multiple of the target. Default: 1.5."
        ),
    )
    parser.add_argument(
        "--minimum-remainder-fraction",
        type=float,
        default=0.60,
        help=(
            "Retain a final within-text remainder when it reaches this "
            "fraction of the target. Default: 0.60."
        ),
    )
    parser.add_argument(
        "--minimum-pooled-fraction",
        type=float,
        default=0.50,
        help=(
            "Merge an undersized pooled unit with an adjacent pooled unit "
            "when it falls below this fraction of the target. Default: 0.50."
        ),
    )
    parser.add_argument(
        "--representation-label",
        default="normalised",
        help="Metadata label for the textual representation.",
    )
    return parser.parse_args()


def safe_value(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def is_yes(value: object) -> bool:
    return safe_value(value).lower() in {
        "yes", "y", "true", "1", "include", "included"
    }


def resolve_path(project_root: Path, value: object) -> Path:
    path = Path(safe_value(value))
    return path if path.is_absolute() else project_root / path


def read_tokens(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Text file not found: {path}")
    text = (
        path.read_text(encoding="utf-8-sig")
        .replace("’", "'")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .lower()
    )
    return TOKEN_RE.findall(text)


def text_sort_key(text_id: str) -> tuple[int, str]:
    match = re.search(r"(\d+)", text_id)
    return (int(match.group(1)), text_id) if match else (999999, text_id)


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") or "unspecified"


def relative_path(path: Path, project_root: Path) -> str:
    try:
        return str(path.relative_to(project_root))
    except ValueError:
        return str(path)


def load_sources(
    manifest: pd.DataFrame,
    project_root: Path,
    file_column: str,
    include_column: str,
    pool_by_column: str,
) -> list[SourceText]:
    required = {
        "Text_ID",
        "Title",
        "Analysis_Group",
        "Gutenberg_Text_Basis",
        file_column,
        include_column,
        pool_by_column,
    }
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(
            "Analysis manifest is missing columns: "
            + ", ".join(sorted(missing))
        )

    sources: list[SourceText] = []
    for _, row in manifest.iterrows():
        if not is_yes(row[include_column]):
            continue

        text_id = safe_value(row["Text_ID"])
        source_path = resolve_path(project_root, row[file_column])
        tokens = read_tokens(source_path)
        if not tokens:
            raise ValueError(f"No tokens found for {text_id}: {source_path}")

        sources.append(
            SourceText(
                text_id=text_id,
                title=safe_value(row["Title"]),
                analysis_group=safe_value(row[pool_by_column]),
                text_basis=safe_value(row["Gutenberg_Text_Basis"]),
                source_path=source_path,
                tokens=tokens,
            )
        )

    if not sources:
        raise ValueError("No included FP1648 source texts were found.")
    return sources


def make_pooled_unit(
    unit_number: int,
    items: list[SourceText],
) -> SingleUnit:
    tokens: list[str] = []
    for item in items:
        tokens.extend(item.tokens)

    bases = sorted({item.text_basis for item in items if item.text_basis})
    return SingleUnit(
        unit_number=unit_number,
        analysis_group=items[0].analysis_group,
        text_basis=" | ".join(bases),
        unit_type="Pooled poems",
        source_text_ids=[item.text_id for item in items],
        source_titles=[item.title for item in items],
        source_files=[str(item.source_path) for item in items],
        tokens=tokens,
    )


def split_long_text(
    item: SourceText,
    start_number: int,
    target: int,
    minimum_remainder_fraction: float,
) -> tuple[list[SingleUnit], int, int]:
    full_chunks = len(item.tokens) // target
    units: list[SingleUnit] = []
    number = start_number

    for chunk_index in range(full_chunks):
        start = chunk_index * target
        end = start + target
        units.append(
            SingleUnit(
                unit_number=number,
                analysis_group=item.analysis_group,
                text_basis=item.text_basis,
                unit_type="Within-text fixed chunk",
                source_text_ids=[item.text_id],
                source_titles=[item.title],
                source_files=[str(item.source_path)],
                tokens=item.tokens[start:end],
                notes=f"Chunk {chunk_index + 1} from long text {item.text_id}.",
            )
        )
        number += 1

    remainder = item.tokens[full_chunks * target :]
    minimum_remainder = math.ceil(target * minimum_remainder_fraction)

    if len(remainder) >= minimum_remainder:
        units.append(
            SingleUnit(
                unit_number=number,
                analysis_group=item.analysis_group,
                text_basis=item.text_basis,
                unit_type="Within-text remainder",
                source_text_ids=[item.text_id],
                source_titles=[item.title],
                source_files=[str(item.source_path)],
                tokens=remainder,
                notes=(
                    f"Retained final remainder from {item.text_id}; "
                    f"minimum retained size was {minimum_remainder} tokens."
                ),
            )
        )
        number += 1
        dropped = 0
    else:
        dropped = len(remainder)

    return units, number, dropped


def merge_small_pooled_units(
    units: list[SingleUnit],
    target: int,
    minimum_fraction: float,
) -> list[SingleUnit]:
    minimum_tokens = math.ceil(target * minimum_fraction)

    while True:
        small_index = None
        for index, unit in enumerate(units):
            if (
                unit.unit_type == "Pooled poems"
                and len(unit.tokens) < minimum_tokens
            ):
                small_index = index
                break

        if small_index is None:
            break

        small = units[small_index]
        candidate_indexes = [
            index
            for index in (small_index - 1, small_index + 1)
            if (
                0 <= index < len(units)
                and units[index].unit_type == "Pooled poems"
                and units[index].analysis_group == small.analysis_group
            )
        ]

        if not candidate_indexes:
            small.notes = (
                "Undersized pooled unit retained because no adjacent pooled "
                "unit in the same analysis group was available."
            )
            break

        receiver_index = min(
            candidate_indexes,
            key=lambda index: len(units[index].tokens) + len(small.tokens),
        )
        receiver = units[receiver_index]

        if receiver_index < small_index:
            receiver.source_text_ids.extend(small.source_text_ids)
            receiver.source_titles.extend(small.source_titles)
            receiver.source_files.extend(small.source_files)
            receiver.tokens.extend(small.tokens)
        else:
            receiver.source_text_ids = small.source_text_ids + receiver.source_text_ids
            receiver.source_titles = small.source_titles + receiver.source_titles
            receiver.source_files = small.source_files + receiver.source_files
            receiver.tokens = small.tokens + receiver.tokens

        receiver.notes = (
            "An undersized pooled unit was merged with an adjacent pooled "
            "unit in the same analysis group."
        )
        units.pop(small_index)

    return units


def build_units_for_group(
    group_name: str,
    sources: list[SourceText],
    target: int,
    long_poem_factor: float,
    minimum_remainder_fraction: float,
    minimum_pooled_fraction: float,
    start_number: int,
) -> tuple[list[SingleUnit], list[dict[str, object]], int]:
    ordered = sorted(sources, key=lambda item: text_sort_key(item.text_id))
    units: list[SingleUnit] = []
    report_rows: list[dict[str, object]] = []
    pooled_buffer: list[SourceText] = []
    unit_number = start_number

    def flush_buffer() -> None:
        nonlocal pooled_buffer, unit_number
        if not pooled_buffer:
            return
        units.append(make_pooled_unit(unit_number, pooled_buffer))
        unit_number += 1
        pooled_buffer = []

    for item in ordered:
        if len(item.tokens) >= target * long_poem_factor:
            flush_buffer()
            long_units, unit_number, dropped = split_long_text(
                item=item,
                start_number=unit_number,
                target=target,
                minimum_remainder_fraction=minimum_remainder_fraction,
            )
            units.extend(long_units)
            report_rows.append(
                {
                    "Record_Type": "Long-text handling",
                    "Analysis_Group": group_name,
                    "Text_ID": item.text_id,
                    "Treatment": "Split internally as a long text",
                    "Source_Tokens": len(item.tokens),
                    "Dropped_Tokens": dropped,
                }
            )
            continue

        pooled_buffer.append(item)
        if sum(len(buffered.tokens) for buffered in pooled_buffer) >= target:
            flush_buffer()

    flush_buffer()
    units = merge_small_pooled_units(
        units=units,
        target=target,
        minimum_fraction=minimum_pooled_fraction,
    )

    # Re-number globally after any merges.
    for unit in units:
        unit.unit_number = start_number
        start_number += 1

    return units, report_rows, start_number


def write_units(
    units: list[SingleUnit],
    output_root: Path,
    project_root: Path,
    target: int,
    representation_label: str,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    for unit in units:
        set_id = f"FP1648_U{unit.unit_number:03d}"
        unit_id = f"{set_id}_FP1648"
        group_dir = output_root / slug(unit.analysis_group)
        group_dir.mkdir(parents=True, exist_ok=True)
        output_path = group_dir / f"{unit_id}.txt"
        output_path.write_text(" ".join(unit.tokens) + "\n", encoding="utf-8")

        rows.append(
            {
                "Unit_Pair_ID": set_id,
                "Unit_ID": unit_id,
                "Analytical_Role": "1648 First Publication",
                "Version": "FP1648",
                "Unit_Type": unit.unit_type,
                "Source_Poem_IDs": " | ".join(unit.source_text_ids),
                "Source_Titles": " | ".join(unit.source_titles),
                "Source_Files": " | ".join(unit.source_files),
                "Token_Count": len(unit.tokens),
                "Target_Tokens": target,
                "Output_File": relative_path(output_path, project_root),
                "Include_PCA": "Yes",
                "Include_Delta": "Yes",
                "Is_Paired": "No",
                "Corpus_Group": "CRA_FP1648_GUTENBERG",
                "Analysis_Group": unit.analysis_group,
                "Text_Basis": unit.text_basis,
                "Representation": representation_label,
                "Notes": unit.notes,
            }
        )

    return rows


def main() -> None:
    args = parse_args()
    if args.target_tokens <= 0:
        raise ValueError("--target-tokens must be positive.")
    if args.long_poem_factor <= 0:
        raise ValueError("--long-poem-factor must be positive.")
    if not 0 <= args.minimum_remainder_fraction <= 1:
        raise ValueError("--minimum-remainder-fraction must be between 0 and 1.")
    if not 0 <= args.minimum_pooled_fraction <= 1:
        raise ValueError("--minimum-pooled-fraction must be between 0 and 1.")

    project_root = Path.cwd().resolve()
    manifest = pd.read_csv(args.analysis_manifest.resolve(), encoding="utf-8-sig")
    manifest.columns = [str(column).strip() for column in manifest.columns]

    sources = load_sources(
        manifest=manifest,
        project_root=project_root,
        file_column=args.file_column,
        include_column=args.include_column,
        pool_by_column=args.pool_by_column,
    )

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    all_units: list[SingleUnit] = []
    report_rows: list[dict[str, object]] = []
    next_number = 1

    groups = sorted({source.analysis_group for source in sources})
    for group_name in groups:
        group_sources = [
            source for source in sources if source.analysis_group == group_name
        ]
        group_units, group_report, next_number = build_units_for_group(
            group_name=group_name,
            sources=group_sources,
            target=args.target_tokens,
            long_poem_factor=args.long_poem_factor,
            minimum_remainder_fraction=args.minimum_remainder_fraction,
            minimum_pooled_fraction=args.minimum_pooled_fraction,
            start_number=next_number,
        )
        all_units.extend(group_units)
        report_rows.extend(group_report)

    manifest_rows = write_units(
        units=all_units,
        output_root=output_root,
        project_root=project_root,
        target=args.target_tokens,
        representation_label=args.representation_label,
    )
    unit_manifest = pd.DataFrame(manifest_rows)

    if unit_manifest.empty:
        raise ValueError("No stylometric units were created.")
    if unit_manifest["Unit_ID"].duplicated().any():
        duplicates = unit_manifest.loc[
            unit_manifest["Unit_ID"].duplicated(), "Unit_ID"
        ].tolist()
        raise ValueError(f"Duplicate Unit_ID values: {duplicates}")
    if not (unit_manifest["Token_Count"] > 0).all():
        raise ValueError("At least one unit has zero tokens.")

    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    unit_manifest.to_csv(
        args.output_manifest,
        index=False,
        encoding="utf-8-sig",
    )

    summary = (
        unit_manifest.groupby(
            ["Analysis_Group", "Text_Basis", "Unit_Type"],
            dropna=False,
            as_index=False,
        )
        .agg(
            Unit_Count=("Unit_ID", "count"),
            Total_Tokens=("Token_Count", "sum"),
            Minimum_Unit_Tokens=("Token_Count", "min"),
            Median_Unit_Tokens=("Token_Count", "median"),
            Maximum_Unit_Tokens=("Token_Count", "max"),
        )
    )
    summary["Record_Type"] = "Unit summary"

    report = pd.DataFrame(report_rows)
    if not report.empty:
        combined_report = pd.concat(
            [summary, report],
            ignore_index=True,
            sort=False,
        )
    else:
        combined_report = summary

    args.report.parent.mkdir(parents=True, exist_ok=True)
    combined_report.to_csv(
        args.report,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"Source texts used: {len(sources)}")
    print(f"Single-version units created: {len(unit_manifest)}")
    print(f"Target tokens: {args.target_tokens}")
    print(f"Manifest: {args.output_manifest}")
    print(f"Report: {args.report}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
