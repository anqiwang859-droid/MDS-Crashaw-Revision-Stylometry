from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)*")
ELIGIBLE_ROLES = ("Core Revised Pair", "Unchanged Control")


@dataclass
class PairText:
    poem_id: str
    title: str
    role: str
    original_path: Path
    later_path: Path
    original_tokens: list[str]
    later_tokens: list[str]

    @property
    def mean_length(self) -> float:
        return (len(self.original_tokens) + len(self.later_tokens)) / 2


@dataclass
class UnitPair:
    unit_pair_id: str
    role: str
    unit_type: str
    source_poem_ids: list[str]
    source_titles: list[str]
    original_files: list[str]
    later_files: list[str]
    original_tokens: list[str]
    later_tokens: list[str]
    notes: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build matched 1646/later stylometric units from a normalised "
            "Crashaw Pair Manifest. Short poems are pooled at poem boundaries; "
            "long poems are split into paired fixed-length chunks."
        )
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--sheet", default="Pair_Manifest")
    parser.add_argument("--target-tokens", required=True, type=int)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--output-manifest", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument(
        "--exclude-poem-id",
        action="append",
        default=[],
        help="Poem ID to exclude; may be supplied more than once.",
    )
    parser.add_argument(
        "--long-poem-factor",
        type=float,
        default=1.5,
        help="Split a poem internally when its mean pair length is at least this multiple of the target.",
    )
    parser.add_argument(
        "--minimum-remainder-fraction",
        type=float,
        default=0.60,
        help="Keep a final within-poem remainder only when both versions reach this fraction of the target.",
    )
    return parser.parse_args()


def safe_value(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def is_included(value: object) -> bool:
    return safe_value(value).lower() in {
        "yes", "y", "true", "1", "include", "included"
    }


def load_manifest(path: Path, sheet: str) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, encoding="utf-8-sig")
    return pd.read_excel(path, sheet_name=sheet, engine="openpyxl")


def resolve_path(project_root: Path, value: object) -> Path:
    path = Path(safe_value(value))
    return path if path.is_absolute() else project_root / path


def read_tokens(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Text file not found: {path}")
    text = path.read_text(encoding="utf-8-sig")
    text = text.replace("’", "'").replace("\r\n", "\n").replace("\r", "\n").lower()
    return TOKEN_RE.findall(text)


def poem_sort_key(poem_id: str) -> tuple[int, str]:
    match = re.search(r"(\d+)", poem_id)
    return (int(match.group(1)), poem_id) if match else (999999, poem_id)


def role_slug(role: str) -> str:
    if role == "Core Revised Pair":
        return "core"
    if role == "Unchanged Control":
        return "control"
    return re.sub(r"[^a-z0-9]+", "_", role.lower()).strip("_")


def load_pairs(manifest: pd.DataFrame, project_root: Path) -> list[PairText]:
    required = {
        "Include", "Poem_ID", "Standard_Title", "Analytical_Role",
        "Original_Clean_File", "Later_Clean_File",
    }
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError("Manifest is missing columns: " + ", ".join(sorted(missing)))

    rows: list[PairText] = []
    for _, row in manifest.iterrows():
        if not is_included(row["Include"]):
            continue
        role = safe_value(row["Analytical_Role"])
        if role not in ELIGIBLE_ROLES:
            continue
        original_path = resolve_path(project_root, row["Original_Clean_File"])
        later_path = resolve_path(project_root, row["Later_Clean_File"])
        rows.append(
            PairText(
                poem_id=safe_value(row["Poem_ID"]),
                title=safe_value(row["Standard_Title"]),
                role=role,
                original_path=original_path,
                later_path=later_path,
                original_tokens=read_tokens(original_path),
                later_tokens=read_tokens(later_path),
            )
        )
    return rows


def make_pooled_unit(
    role: str,
    unit_number: int,
    items: list[PairText],
) -> UnitPair:
    prefix = "CORE" if role == "Core Revised Pair" else "CTRL"
    unit_pair_id = f"{prefix}_P{unit_number:03d}"
    original_tokens: list[str] = []
    later_tokens: list[str] = []
    for item in items:
        original_tokens.extend(item.original_tokens)
        later_tokens.extend(item.later_tokens)
    return UnitPair(
        unit_pair_id=unit_pair_id,
        role=role,
        unit_type="Paired pooled poems",
        source_poem_ids=[item.poem_id for item in items],
        source_titles=[item.title for item in items],
        original_files=[str(item.original_path) for item in items],
        later_files=[str(item.later_path) for item in items],
        original_tokens=original_tokens,
        later_tokens=later_tokens,
    )

def merge_small_pooled_units(
    units: list[UnitPair],
    target: int,
    minimum_fraction: float = 0.50,
) -> list[UnitPair]:
    minimum_tokens = math.ceil(
        target * minimum_fraction
    )

    while True:
        small_index = None

        for index, unit in enumerate(units):
            if (
                unit.unit_type
                == "Paired pooled poems"
                and min(
                    len(unit.original_tokens),
                    len(unit.later_tokens),
                )
                < minimum_tokens
            ):
                small_index = index
                break

        if small_index is None:
            break

        small = units[small_index]

        candidate_indexes = []

        for candidate_index in (
            small_index - 1,
            small_index + 1,
        ):
            if (
                0 <= candidate_index < len(units)
                and units[candidate_index].unit_type
                == "Paired pooled poems"
            ):
                candidate_indexes.append(
                    candidate_index
                )

        if not candidate_indexes:
            small.notes = (
                "Undersized pooled unit retained because "
                "no adjacent pooled unit was available."
            )
            break

        def combined_size(
            candidate_index: int,
        ) -> int:
            candidate = units[
                candidate_index
            ]

            return max(
                len(candidate.original_tokens)
                + len(small.original_tokens),
                len(candidate.later_tokens)
                + len(small.later_tokens),
            )

        receiver_index = min(
            candidate_indexes,
            key=combined_size,
        )

        receiver = units[receiver_index]

        if receiver_index < small_index:
            receiver.source_poem_ids.extend(
                small.source_poem_ids
            )
            receiver.source_titles.extend(
                small.source_titles
            )
            receiver.original_files.extend(
                small.original_files
            )
            receiver.later_files.extend(
                small.later_files
            )
            receiver.original_tokens.extend(
                small.original_tokens
            )
            receiver.later_tokens.extend(
                small.later_tokens
            )
        else:
            receiver.source_poem_ids = (
                small.source_poem_ids
                + receiver.source_poem_ids
            )
            receiver.source_titles = (
                small.source_titles
                + receiver.source_titles
            )
            receiver.original_files = (
                small.original_files
                + receiver.original_files
            )
            receiver.later_files = (
                small.later_files
                + receiver.later_files
            )
            receiver.original_tokens = (
                small.original_tokens
                + receiver.original_tokens
            )
            receiver.later_tokens = (
                small.later_tokens
                + receiver.later_tokens
            )

        receiver.notes = (
            "An undersized pooled unit was merged "
            "with an adjacent pooled unit."
        )

        units.pop(small_index)

    prefix = (
        "CORE"
        if units
        and units[0].role == "Core Revised Pair"
        else "CTRL"
    )

    for number, unit in enumerate(
        units,
        start=1,
    ):
        unit.unit_pair_id = (
            f"{prefix}_P{number:03d}"
        )

    return units

def split_long_pair(
    item: PairText,
    role: str,
    start_number: int,
    target: int,
    minimum_remainder_fraction: float,
) -> tuple[list[UnitPair], int, int, int]:
    prefix = "CORE" if role == "Core Revised Pair" else "CTRL"
    full_chunks = min(len(item.original_tokens) // target, len(item.later_tokens) // target)
    units: list[UnitPair] = []
    number = start_number

    for chunk_index in range(full_chunks):
        start = chunk_index * target
        end = start + target
        units.append(
            UnitPair(
                unit_pair_id=f"{prefix}_P{number:03d}",
                role=role,
                unit_type="Within-poem fixed chunk",
                source_poem_ids=[item.poem_id],
                source_titles=[item.title],
                original_files=[str(item.original_path)],
                later_files=[str(item.later_path)],
                original_tokens=item.original_tokens[start:end],
                later_tokens=item.later_tokens[start:end],
                notes=f"Chunk {chunk_index + 1} from long poem {item.poem_id}.",
            )
        )
        number += 1

    original_used = full_chunks * target
    later_used = full_chunks * target
    original_remainder = item.original_tokens[original_used:]
    later_remainder = item.later_tokens[later_used:]
    minimum_remainder = math.ceil(target * minimum_remainder_fraction)

    if len(original_remainder) >= minimum_remainder and len(later_remainder) >= minimum_remainder:
        units.append(
            UnitPair(
                unit_pair_id=f"{prefix}_P{number:03d}",
                role=role,
                unit_type="Within-poem remainder",
                source_poem_ids=[item.poem_id],
                source_titles=[item.title],
                original_files=[str(item.original_path)],
                later_files=[str(item.later_path)],
                original_tokens=original_remainder,
                later_tokens=later_remainder,
                notes=(
                    f"Final retained remainder from long poem {item.poem_id}; "
                    f"minimum retained size was {minimum_remainder} tokens per version."
                ),
            )
        )
        number += 1
        original_dropped = 0
        later_dropped = 0
    else:
        original_dropped = len(original_remainder)
        later_dropped = len(later_remainder)

    return units, number, original_dropped, later_dropped


def build_units_for_role(
    role: str,
    pairs: list[PairText],
    target: int,
    long_poem_factor: float,
    minimum_remainder_fraction: float,
) -> tuple[list[UnitPair], list[dict[str, object]]]:
    ordered = sorted(pairs, key=lambda item: poem_sort_key(item.poem_id))
    units: list[UnitPair] = []
    report_rows: list[dict[str, object]] = []
    pooled_buffer: list[PairText] = []
    unit_number = 1

    def flush_buffer() -> None:
        nonlocal pooled_buffer, unit_number
        if not pooled_buffer:
            return
        units.append(make_pooled_unit(role, unit_number, pooled_buffer))
        unit_number += 1
        pooled_buffer = []

    for item in ordered:
        if item.mean_length >= target * long_poem_factor:
            flush_buffer()
            long_units, unit_number, dropped_original, dropped_later = split_long_pair(
                item=item,
                role=role,
                start_number=unit_number,
                target=target,
                minimum_remainder_fraction=minimum_remainder_fraction,
            )
            units.extend(long_units)
            report_rows.append(
                {
                    "Analytical_Role": role,
                    "Poem_ID": item.poem_id,
                    "Treatment": "Split internally as a long poem",
                    "Original_Source_Tokens": len(item.original_tokens),
                    "Later_Source_Tokens": len(item.later_tokens),
                    "Original_Dropped_Tokens": dropped_original,
                    "Later_Dropped_Tokens": dropped_later,
                }
            )
            continue

        pooled_buffer.append(item)
        buffer_mean = sum(x.mean_length for x in pooled_buffer)
        if buffer_mean >= target:
            flush_buffer()

    flush_buffer()

    units = merge_small_pooled_units(
    units=units,
    target=target,
    minimum_fraction=0.50,
)

    return units, report_rows


def relative_path(path: Path, project_root: Path) -> str:
    try:
        return str(path.relative_to(project_root))
    except ValueError:
        return str(path)


def write_units(
    units: Iterable[UnitPair],
    output_root: Path,
    project_root: Path,
    target: int,
) -> list[dict[str, object]]:
    manifest_rows: list[dict[str, object]] = []
    for unit in units:
        role_directory = output_root / role_slug(unit.role)
        for version, tokens in (("1646", unit.original_tokens), ("Later", unit.later_tokens)):
            version_directory = role_directory / version.lower()
            version_directory.mkdir(parents=True, exist_ok=True)
            unit_id = f"{unit.unit_pair_id}_{version.upper()}"
            output_path = version_directory / f"{unit_id}.txt"
            output_path.write_text(" ".join(tokens) + "\n", encoding="utf-8")
            source_files = unit.original_files if version == "1646" else unit.later_files
            manifest_rows.append(
                {
                    "Unit_Pair_ID": unit.unit_pair_id,
                    "Unit_ID": unit_id,
                    "Analytical_Role": unit.role,
                    "Version": version,
                    "Unit_Type": unit.unit_type,
                    "Source_Poem_IDs": " | ".join(unit.source_poem_ids),
                    "Source_Titles": " | ".join(unit.source_titles),
                    "Source_Files": " | ".join(source_files),
                    "Token_Count": len(tokens),
                    "Target_Tokens": target,
                    "Output_File": relative_path(output_path, project_root),
                    "Include_PCA": "Yes",
                    "Include_Delta": "Yes",
                    "Notes": unit.notes,
                }
            )
    return manifest_rows


def main() -> None:
    args = parse_args()
    if args.target_tokens <= 0:
        raise ValueError("--target-tokens must be positive.")

    project_root = Path.cwd().resolve()
    manifest = load_manifest(args.manifest.resolve(), args.sheet)
    manifest.columns = [str(column).strip() for column in manifest.columns]
    pairs = load_pairs(manifest, project_root)

    excluded = {item.strip() for item in args.exclude_poem_id if item.strip()}
    pairs = [pair for pair in pairs if pair.poem_id not in excluded]
    if not pairs:
        raise ValueError("No eligible pairs remain after exclusions.")

    all_units: list[UnitPair] = []
    report_rows: list[dict[str, object]] = []
    for role in ELIGIBLE_ROLES:
        role_pairs = [pair for pair in pairs if pair.role == role]
        role_units, role_report = build_units_for_role(
            role=role,
            pairs=role_pairs,
            target=args.target_tokens,
            long_poem_factor=args.long_poem_factor,
            minimum_remainder_fraction=args.minimum_remainder_fraction,
        )
        all_units.extend(role_units)
        report_rows.extend(role_report)

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_rows = write_units(all_units, output_root, project_root, args.target_tokens)
    unit_manifest = pd.DataFrame(manifest_rows)

    # QA checks.
    if unit_manifest["Unit_ID"].duplicated().any():
        duplicates = unit_manifest.loc[unit_manifest["Unit_ID"].duplicated(), "Unit_ID"].tolist()
        raise ValueError(f"Duplicate Unit_ID values: {duplicates}")
    pair_counts = unit_manifest.groupby("Unit_Pair_ID")["Version"].nunique()
    invalid_pairs = pair_counts[pair_counts != 2]
    if not invalid_pairs.empty:
        raise ValueError(f"Unit pairs without exactly two versions: {invalid_pairs.to_dict()}")

    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    unit_manifest.to_csv(args.output_manifest, index=False, encoding="utf-8-sig")

    report = pd.DataFrame(report_rows)
    summary = (
        unit_manifest.groupby(["Analytical_Role", "Version"], as_index=False)
        .agg(
            Unit_Count=("Unit_ID", "count"),
            Total_Tokens=("Token_Count", "sum"),
            Minimum_Unit_Tokens=("Token_Count", "min"),
            Median_Unit_Tokens=("Token_Count", "median"),
            Maximum_Unit_Tokens=("Token_Count", "max"),
        )
    )
    summary["Record_Type"] = "Unit summary"
    if not report.empty:
        report["Record_Type"] = "Long-poem handling"
        combined_report = pd.concat([summary, report], ignore_index=True, sort=False)
    else:
        combined_report = summary

    args.report.parent.mkdir(parents=True, exist_ok=True)
    combined_report.to_csv(args.report, index=False, encoding="utf-8-sig")

    print(f"Source pairs used: {len(pairs)}")
    print(f"Matched unit pairs created: {unit_manifest['Unit_Pair_ID'].nunique()}")
    print(f"Unit documents created: {len(unit_manifest)}")
    print(f"Manifest: {args.output_manifest}")
    print(f"Report: {args.report}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()