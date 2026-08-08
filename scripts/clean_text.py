from __future__ import annotations

import argparse
import difflib
import re
import sys
import unicodedata
from pathlib import Path
TRAILING_EDITORIAL_NUMBER_RE = re.compile(
    r"(?<=[^\d\s])\s*\d{1,3}\s*$"
)


# 可以安全删除的网页界面行。
DROP_LINE_PATTERNS = [
    re.compile(r"^\s*Page\s+\d+\s*$", re.IGNORECASE),
    re.compile(r"^\s*View Image.*$", re.IGNORECASE),
    re.compile(r"^\s*Image\s+\d+.*$", re.IGNORECASE),
    re.compile(r"^\s*Generate image description\s*$", re.IGNORECASE),
    re.compile(
    r"^\s*(?:\d+\.?|[IVXLCDM]+\.)\s*$",
    re.IGNORECASE,
),
]

# 遇到这些行以后停止读取，避免把编辑说明收入诗歌。
STOP_LINE_PATTERNS = [
    re.compile(
        r"^\s*NOTES AND ILLUSTRATIONS\.?\s*$",
        re.IGNORECASE,
    ),
    re.compile(r"^\s*FOOTNOTES\.?\s*$", re.IGNORECASE),
]

# 只处理形如 [1]、[12] 的脚注标记。
BRACKETED_FOOTNOTE_RE = re.compile(r"\[(\d+)\]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Clean a Crashaw text while preserving original spelling, "
            "punctuation, lines, and stanza boundaries."
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to the raw UTF-8 TXT file.",
    )

    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Path for the cleaned UTF-8 TXT file.",
    )

    parser.add_argument(
        "--title-lines",
        type=int,
        default=1,
        help=(
            "Number of first non-empty title lines to remove. "
            "Default: 1."
        ),
    )

    parser.add_argument(
        "--report",
        type=Path,
        help="Optional path for a cleaning report.",
    )

    parser.add_argument(
        "--diff",
        type=Path,
        help="Optional path for a raw-versus-clean diff.",
    )

    parser.add_argument(
        "--remove-bracketed-footnotes",
        action="store_true",
        help="Remove footnote markers such as [1] and [12].",
    )
    parser.add_argument(
    "--remove-trailing-editorial-numbers",
    action="store_true",
    help=(
        "Remove editorial numbers attached to the ends of lines, "
        "such as ':10', ',25', or '.30'."
    ),
)

    return parser.parse_args()


def remove_first_nonempty_lines(
    lines: list[str],
    count: int,
) -> tuple[list[str], list[str]]:
    """Remove a specified number of first non-empty lines."""

    if count < 0:
        raise ValueError("--title-lines cannot be negative.")

    remaining = count
    removed: list[str] = []
    kept: list[str] = []

    for line in lines:
        if remaining > 0:
            if line.strip():
                removed.append(line)
                remaining -= 1
            continue

        kept.append(line)

    if remaining > 0:
        raise ValueError(
            f"Requested removal of {count} title line(s), "
            "but the file contains fewer non-empty lines."
        )

    return kept, removed


def clean_text(
    raw_text: str,
    title_lines: int,
    remove_bracketed_footnotes: bool,
    remove_trailing_editorial_numbers: bool,
) -> tuple[str, dict[str, object]]:
    """Apply minimal, reproducible cleaning rules."""

    # Standardise encoding-related characters and line endings.
    text = unicodedata.normalize("NFC", raw_text)
    text = (
        text.replace("\ufeff", "")   # byte-order mark
        .replace("\u200b", "")       # zero-width space
        .replace("\u00a0", " ")      # non-breaking space
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )

    raw_lines = text.split("\n")

    # Stop before editorial notes.
    content_lines: list[str] = []
    stopped_at: str | None = None

    for line in raw_lines:
        if any(pattern.match(line) for pattern in STOP_LINE_PATTERNS):
            stopped_at = line
            break

        content_lines.append(line)

    # Remove poem title from analytical clean text.
    content_lines, removed_titles = remove_first_nonempty_lines(
        content_lines,
        title_lines,
    )

    cleaned_lines: list[str] = []
    dropped_interface_lines: list[str] = []
    footnote_markers_removed = 0
    trailing_editorial_numbers_removed = 0

    # Clean every line from the extracted poem.
    for line in content_lines:
        # Remove spaces at the end of the line.
        # Preserve leading indentation.
        line = line.rstrip()

        # Remove standalone interface lines, page numbers,
        # and standalone stanza numbers.
        if any(
            pattern.match(line)
            for pattern in DROP_LINE_PATTERNS
        ):
            dropped_interface_lines.append(line)
            continue

        # Remove bracketed footnote markers such as [1] and [12].
        if remove_bracketed_footnotes:
            line, count = BRACKETED_FOOTNOTE_RE.subn(
                "",
                line,
            )
            footnote_markers_removed += count

        # Remove Gutenberg editorial numbers attached to line endings,
        # such as "up:10", "ere,15", and "wine.30".
        if remove_trailing_editorial_numbers:
            line, count = TRAILING_EDITORIAL_NUMBER_RE.subn(
                "",
                line,
            )
            trailing_editorial_numbers_removed += count
            line = line.rstrip()

        cleaned_lines.append(line)

    # Remove blank lines before and after the poem.
    while cleaned_lines and not cleaned_lines[0].strip():
        cleaned_lines.pop(0)

    while cleaned_lines and not cleaned_lines[-1].strip():
        cleaned_lines.pop()

    # Preserve one blank line between stanzas,
    # but remove repeated blank lines.
    collapsed_lines: list[str] = []
    previous_blank = False

    for line in cleaned_lines:
        is_blank = not line.strip()

        if is_blank and previous_blank:
            continue

        collapsed_lines.append(line)
        previous_blank = is_blank

    cleaned_text = "\n".join(collapsed_lines).rstrip() + "\n"

    # Flag potentially problematic lines instead of deleting them.
    suspicious_lines: list[str] = []

    for line_number, line in enumerate(
        collapsed_lines,
        start=1,
    ):
        if (
            re.search(
                r"https?://|www\.",
                line,
                re.IGNORECASE,
            )
            or "<" in line
            or ">" in line
            or re.search(r"\[\d+\]", line)
        ):
            suspicious_lines.append(
                f"{line_number}: {line}"
            )

    cleaned_lines.append(line)

    report = {
        "input_lines": len(raw_lines),
        "output_lines": len(collapsed_lines),
        "removed_title_lines": removed_titles,
        "dropped_interface_lines": dropped_interface_lines,
        "stopped_at": stopped_at,
        "footnote_markers_removed": footnote_markers_removed,
        "suspicious_lines": suspicious_lines,
        "trailing_editorial_numbers_removed": (
    trailing_editorial_numbers_removed
),
    }

    return cleaned_text, report


def format_report(
    input_path: Path,
    output_path: Path,
    report: dict[str, object],
) -> str:
    """Convert cleaning metadata into a readable report."""

    lines = [
        "Crashaw cleaning report",
        f"Input:  {input_path}",
        f"Output: {output_path}",
        f"Input lines:  {report['input_lines']}",
        f"Output lines: {report['output_lines']}",
        "",
        "Removed title lines:",
    ]

    removed_titles = report["removed_title_lines"]

    if removed_titles:
        lines.extend(f"- {line}" for line in removed_titles)
    else:
        lines.append("- None")

    lines.extend(
        [
            "",
            "Dropped interface lines:",
        ]
    )

    dropped_lines = report["dropped_interface_lines"]

    if dropped_lines:
        lines.extend(f"- {line}" for line in dropped_lines)
    else:
        lines.append("- None")

    lines.extend(
        [
            "",
            f"Stopped at: {report['stopped_at'] or 'None'}",
            (
                "Bracketed footnote markers removed: "
                f"{report['footnote_markers_removed']}"
            ),
            (
                "Trailing editorial numbers removed: "
                 f"{report['trailing_editorial_numbers_removed']}"
        ),
            "",
            "Suspicious lines requiring manual review:",
        ]
    )

    suspicious_lines = report["suspicious_lines"]

    if suspicious_lines:
        lines.extend(f"- {line}" for line in suspicious_lines)
    else:
        lines.append("- None")

    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()

    if args.input.suffix.lower() != ".txt":
        print(
            "Error: --input must be a .txt file.",
            file=sys.stderr,
        )
        return 2

    if not args.input.exists():
        print(
            f"Error: input file not found: {args.input}",
            file=sys.stderr,
        )
        return 2

    try:
        raw_text = args.input.read_text(encoding="utf-8-sig")

        cleaned_text, report = clean_text(
            raw_text=raw_text,
            title_lines=args.title_lines,
            remove_bracketed_footnotes=(
            args.remove_bracketed_footnotes
            ),
            remove_trailing_editorial_numbers=(
                args.remove_trailing_editorial_numbers
            ),
        )

    except (UnicodeDecodeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    args.output.parent.mkdir(parents=True, exist_ok=True)

    args.output.write_text(
        cleaned_text,
        encoding="utf-8",
    )

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)

        args.report.write_text(
            format_report(args.input, args.output, report),
            encoding="utf-8",
        )

    if args.diff:
        args.diff.parent.mkdir(parents=True, exist_ok=True)

        diff_text = "".join(
            difflib.unified_diff(
                raw_text.splitlines(keepends=True),
                cleaned_text.splitlines(keepends=True),
                fromfile=str(args.input),
                tofile=str(args.output),
            )
        )

        args.diff.write_text(
            diff_text,
            encoding="utf-8",
        )

    print(f"Cleaned: {args.input} -> {args.output}")

    if args.report:
        print(f"Report:  {args.report}")

    if args.diff:
        print(f"Diff:    {args.diff}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())