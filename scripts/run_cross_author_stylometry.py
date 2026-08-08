#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)*")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run cross-author PCA and Burrows-style Delta "
            "on a unified 500-token manifest."
        )
    )
    parser.add_argument(
        "--manifest",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--mfw",
        nargs="+",
        type=int,
        default=[50, 100, 200],
    )
    parser.add_argument(
        "--culling",
        nargs="+",
        type=float,
        default=[0, 50],
    )
    return parser.parse_args()


def safe_value(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def is_yes(value: object) -> bool:
    return safe_value(value).casefold() in {
        "yes", "y", "true", "1"
    }


def resolve_path(
    project_root: Path,
    value: object,
) -> Path:
    path = Path(safe_value(value))
    if path.is_absolute():
        return path
    return project_root / path


def read_tokens(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(
            f"Unit file not found: {path}"
        )
    text = path.read_text(
        encoding="utf-8-sig"
    )
    text = (
        text.replace("’", "'")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .lower()
    )
    return TOKEN_RE.findall(text)


def build_count_matrix(
    manifest: pd.DataFrame,
    project_root: Path,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    token_lookup: dict[str, list[str]] = {}
    vocabulary: set[str] = set()

    for _, row in manifest.iterrows():
        unit_id = safe_value(row["Unit_ID"])
        tokens = read_tokens(
            resolve_path(
                project_root,
                row["Output_File"],
            )
        )
        if not tokens:
            raise ValueError(
                f"Unit has no tokens: {unit_id}"
            )
        token_lookup[unit_id] = tokens
        vocabulary.update(tokens)

    columns = sorted(vocabulary)
    matrix = pd.DataFrame(
        0.0,
        index=manifest["Unit_ID"].astype(str),
        columns=columns,
    )

    for unit_id, tokens in token_lookup.items():
        counts = pd.Series(tokens).value_counts()
        matrix.loc[
            unit_id,
            counts.index,
        ] = counts.values

    return matrix, token_lookup


def select_features(
    counts: pd.DataFrame,
    token_lookup: dict[str, list[str]],
    mfw: int,
    culling_percent: float,
) -> tuple[pd.DataFrame, list[str]]:
    document_presence = (
        (counts > 0).sum(axis=0)
    )
    minimum_documents = max(
        1,
        math.ceil(
            len(counts)
            * culling_percent
            / 100
        ),
    )
    eligible = document_presence[
        document_presence >= minimum_documents
    ].index

    totals = (
        counts[eligible]
        .sum(axis=0)
        .sort_values(ascending=False)
    )
    selected = totals.head(mfw).index.tolist()

    if len(selected) < 2:
        raise ValueError(
            f"Only {len(selected)} features survived "
            f"MFW={mfw}, culling={culling_percent}."
        )

    relative = counts[selected].copy()

    for unit_id in relative.index:
        denominator = len(token_lookup[unit_id])
        relative.loc[unit_id] = (
            relative.loc[unit_id]
            / denominator
            * 1000
        )

    nonzero = (
        relative.std(axis=0, ddof=0) > 0
    )
    relative = relative.loc[:, nonzero]

    if relative.shape[1] < 2:
        raise ValueError(
            "Fewer than two non-zero-variance "
            "features remain."
        )

    return relative, relative.columns.tolist()


def delta_matrix(zscores: np.ndarray) -> np.ndarray:
    distances = np.zeros(
        (zscores.shape[0], zscores.shape[0]),
        dtype=float,
    )
    for index in range(zscores.shape[0]):
        distances[index] = np.mean(
            np.abs(
                zscores[index] - zscores
            ),
            axis=1,
        )
    return distances


def group_distance_matrix(
    distances: pd.DataFrame,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    groups = sorted(
        metadata["Detailed_Group"]
        .astype(str)
        .unique()
    )

    rows: list[dict[str, object]] = []

    for source_group in groups:
        source_ids = metadata.index[
            metadata["Detailed_Group"]
            .astype(str)
            .eq(source_group)
        ].tolist()

        for target_group in groups:
            target_ids = metadata.index[
                metadata["Detailed_Group"]
                .astype(str)
                .eq(target_group)
            ].tolist()

            values: list[float] = []

            for source_id in source_ids:
                for target_id in target_ids:
                    if source_id == target_id:
                        continue
                    if (
                        source_group == target_group
                        and source_id > target_id
                    ):
                        continue
                    values.append(
                        float(
                            distances.loc[
                                source_id,
                                target_id,
                            ]
                        )
                    )

            rows.append(
                {
                    "Source_Group": source_group,
                    "Target_Group": target_group,
                    "Source_Document_Count":
                        len(source_ids),
                    "Target_Document_Count":
                        len(target_ids),
                    "Pairwise_Distance_Count":
                        len(values),
                    "Mean_Delta":
                        np.mean(values)
                        if values else np.nan,
                    "Median_Delta":
                        np.median(values)
                        if values else np.nan,
                }
            )

    return pd.DataFrame(rows)


def unit_to_group_distances(
    distances: pd.DataFrame,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    groups = sorted(
        metadata["Detailed_Group"]
        .astype(str)
        .unique()
    )
    rows: list[dict[str, object]] = []

    for unit_id in distances.index:
        source_meta = metadata.loc[unit_id]

        for target_group in groups:
            target_ids = metadata.index[
                metadata["Detailed_Group"]
                .astype(str)
                .eq(target_group)
            ].tolist()

            target_ids = [
                target_id
                for target_id in target_ids
                if target_id != unit_id
            ]

            values = [
                float(
                    distances.loc[
                        unit_id,
                        target_id,
                    ]
                )
                for target_id in target_ids
            ]

            if not values:
                continue

            rows.append(
                {
                    "Unit_ID": unit_id,
                    "Source_Group":
                        source_meta["Detailed_Group"],
                    "Source_Category":
                        source_meta["Source_Category"],
                    "Author_ID":
                        source_meta["Author_ID"],
                    "Target_Group": target_group,
                    "Target_Document_Count":
                        len(target_ids),
                    "Mean_Delta_To_Group":
                        np.mean(values),
                    "Median_Delta_To_Group":
                        np.median(values),
                }
            )

    return pd.DataFrame(rows)


def nearest_group_table(
    unit_group: pd.DataFrame,
) -> pd.DataFrame:
    keys = [
        "Unit_ID",
        "Source_Group",
        "Source_Category",
        "Author_ID",
    ]

    nearest = (
        unit_group.sort_values(
            keys
            + [
                "Mean_Delta_To_Group",
                "Target_Group",
            ]
        )
        .groupby(
            keys,
            as_index=False,
        )
        .first()
        .rename(
            columns={
                "Target_Group":
                    "Nearest_Mean_Distance_Group",
                "Mean_Delta_To_Group":
                    "Nearest_Group_Mean_Delta",
            }
        )
    )

    nearest[
        "Nearest_Group_Is_Source_Group"
    ] = np.where(
        nearest["Source_Group"]
        == nearest[
            "Nearest_Mean_Distance_Group"
        ],
        "Yes",
        "No",
    )

    return nearest


def nearest_individual_table(
    distances: pd.DataFrame,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for unit_id in distances.index:
        ordered = (
            distances.loc[unit_id]
            .drop(index=unit_id)
            .sort_values()
        )
        nearest_id = ordered.index[0]
        source = metadata.loc[unit_id]
        target = metadata.loc[nearest_id]

        rows.append(
            {
                "Unit_ID": unit_id,
                "Source_Group":
                    source["Detailed_Group"],
                "Source_Category":
                    source["Source_Category"],
                "Author_ID":
                    source["Author_ID"],
                "Nearest_Unit_ID": nearest_id,
                "Nearest_Group":
                    target["Detailed_Group"],
                "Nearest_Author_ID":
                    target["Author_ID"],
                "Delta_Distance":
                    float(ordered.iloc[0]),
                "Nearest_Is_Same_Author":
                    "Yes"
                    if source["Author_ID"]
                    == target["Author_ID"]
                    else "No",
                "Nearest_Is_Same_Group":
                    "Yes"
                    if source["Detailed_Group"]
                    == target["Detailed_Group"]
                    else "No",
            }
        )

    return pd.DataFrame(rows)


def matched_pair_table(
    distances: pd.DataFrame,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    paired = metadata[
        metadata["Is_Paired"]
        .apply(is_yes)
    ].copy()

    rows: list[dict[str, object]] = []

    for pair_id, group in paired.groupby(
        "Unit_Pair_ID"
    ):
        if len(group) != 2:
            continue

        versions = set(
            group["Version"].astype(str)
        )
        if versions != {"1646", "Later"}:
            continue

        original_id = group.index[
            group["Version"].eq("1646")
        ][0]
        later_id = group.index[
            group["Version"].eq("Later")
        ][0]

        rows.append(
            {
                "Unit_Pair_ID": pair_id,
                "Analytical_Role":
                    group["Analytical_Role"].iloc[0],
                "Original_Unit_ID":
                    original_id,
                "Later_Unit_ID":
                    later_id,
                "Matched_Pair_Delta":
                    float(
                        distances.loc[
                            original_id,
                            later_id,
                        ]
                    ),
            }
        )

    return pd.DataFrame(rows)


def write_pca_plot(
    coordinates: pd.DataFrame,
    explained: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    fig, ax = plt.subplots(
        figsize=(12, 9)
    )

    for group_name, group in coordinates.groupby(
        "Detailed_Group"
    ):
        ax.scatter(
            group["PC1"],
            group["PC2"],
            label=group_name,
            alpha=0.78,
        )

    for _, row in coordinates.iterrows():
        ax.annotate(
            row["Unit_ID"],
            (row["PC1"], row["PC2"]),
            fontsize=5.5,
            alpha=0.55,
        )

    ax.set_xlabel(
        f"PC1 ({explained[0] * 100:.1f}% variance)"
    )
    ax.set_ylabel(
        f"PC2 ({explained[1] * 100:.1f}% variance)"
    )
    ax.set_title(title)
    ax.legend(
        fontsize=7,
        ncol=2,
    )
    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=220,
    )
    plt.close(fig)


def run_configuration(
    manifest: pd.DataFrame,
    project_root: Path,
    output_root: Path,
    mfw: int,
    culling: float,
) -> dict[str, object]:
    counts, token_lookup = build_count_matrix(
        manifest,
        project_root,
    )

    relative, features = select_features(
        counts,
        token_lookup,
        mfw,
        culling,
    )

    scaler = StandardScaler(
        with_mean=True,
        with_std=True,
    )
    z_array = scaler.fit_transform(relative)
    zscores = pd.DataFrame(
        z_array,
        index=relative.index,
        columns=relative.columns,
    )

    if min(
        zscores.shape[0],
        zscores.shape[1],
    ) < 2:
        raise ValueError(
            "PCA requires at least two documents "
            "and two features."
        )

    pca = PCA(n_components=2)
    coord_array = pca.fit_transform(z_array)

    metadata = (
        manifest.set_index("Unit_ID")
        .loc[relative.index]
    )

    coordinates = pd.DataFrame(
        coord_array,
        index=relative.index,
        columns=["PC1", "PC2"],
    )
    coordinates.insert(
        0,
        "Unit_ID",
        coordinates.index,
    )

    for column in (
        "Detailed_Group",
        "Source_Category",
        "Author_ID",
        "Author_Name",
        "Analytical_Role",
        "Version",
        "Unit_Pair_ID",
        "Token_Count",
    ):
        coordinates[column] = metadata[
            column
        ].values

    loadings = pd.DataFrame(
        pca.components_.T,
        index=features,
        columns=[
            "PC1_Loading",
            "PC2_Loading",
        ],
    )
    loadings.insert(
        0,
        "Feature",
        loadings.index,
    )

    distance_array = delta_matrix(z_array)
    distances = pd.DataFrame(
        distance_array,
        index=relative.index,
        columns=relative.index,
    )

    group_distances = group_distance_matrix(
        distances,
        metadata,
    )
    unit_group = unit_to_group_distances(
        distances,
        metadata,
    )
    nearest_group = nearest_group_table(
        unit_group,
    )
    nearest_individual = nearest_individual_table(
        distances,
        metadata,
    )
    matched_pairs = matched_pair_table(
        distances,
        metadata,
    )

    classification = (
        nearest_group.groupby(
            [
                "Source_Group",
                "Nearest_Mean_Distance_Group",
            ],
            as_index=False,
        )
        .agg(
            Unit_Count=("Unit_ID", "count")
        )
    )

    fp_units = unit_group[
        unit_group["Source_Category"]
        .eq("Crashaw_FP1648")
    ].copy()

    fp_summary = (
        fp_units.groupby(
            [
                "Source_Group",
                "Target_Group",
            ],
            as_index=False,
        )
        .agg(
            FP_Unit_Count=("Unit_ID", "nunique"),
            Target_Document_Count=(
                "Target_Document_Count",
                "max",
            ),
            Mean_Of_Mean_Delta=(
                "Mean_Delta_To_Group",
                "mean",
            ),
            Median_Of_Mean_Delta=(
                "Mean_Delta_To_Group",
                "median",
            ),
        )
        .sort_values(
            [
                "Source_Group",
                "Mean_Of_Mean_Delta",
            ]
        )
    )

    crashaw_units = unit_group[
        unit_group["Author_ID"].eq("CRA")
    ].copy()

    crashaw_to_author = crashaw_units[
        crashaw_units["Target_Group"]
        .str.startswith("COMP_")
    ].copy()

    crashaw_to_author_summary = (
        crashaw_to_author.groupby(
            [
                "Source_Group",
                "Target_Group",
            ],
            as_index=False,
        )
        .agg(
            Source_Unit_Count=(
                "Unit_ID",
                "nunique",
            ),
            Mean_Of_Mean_Delta=(
                "Mean_Delta_To_Group",
                "mean",
            ),
            Median_Of_Mean_Delta=(
                "Mean_Delta_To_Group",
                "median",
            ),
        )
        .sort_values(
            [
                "Source_Group",
                "Mean_Of_Mean_Delta",
            ]
        )
    )

    config_dir = (
        output_root
        / f"mfw_{mfw}"
        / (
            "culling_"
            + str(culling).replace(".", "_")
        )
    )
    config_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    relative.to_csv(
        config_dir
        / "relative_frequency_matrix.csv",
        encoding="utf-8-sig",
    )
    zscores.to_csv(
        config_dir / "zscore_matrix.csv",
        encoding="utf-8-sig",
    )
    coordinates.to_csv(
        config_dir / "pca_coordinates.csv",
        index=False,
        encoding="utf-8-sig",
    )
    loadings.to_csv(
        config_dir / "pca_loadings.csv",
        index=False,
        encoding="utf-8-sig",
    )
    distances.to_csv(
        config_dir / "delta_distance_matrix.csv",
        encoding="utf-8-sig",
    )
    group_distances.to_csv(
        config_dir / "group_delta_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    unit_group.to_csv(
        config_dir / "unit_to_group_delta.csv",
        index=False,
        encoding="utf-8-sig",
    )
    nearest_group.to_csv(
        config_dir / "nearest_mean_distance_group.csv",
        index=False,
        encoding="utf-8-sig",
    )
    nearest_individual.to_csv(
        config_dir / "delta_nearest_neighbours.csv",
        index=False,
        encoding="utf-8-sig",
    )
    classification.to_csv(
        config_dir / "nearest_group_counts.csv",
        index=False,
        encoding="utf-8-sig",
    )
    matched_pairs.to_csv(
        config_dir / "matched_pair_delta.csv",
        index=False,
        encoding="utf-8-sig",
    )
    fp_summary.to_csv(
        config_dir / "fp1648_cross_author_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    crashaw_to_author_summary.to_csv(
        config_dir / "crashaw_to_comparison_author_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    variance = pd.DataFrame(
        {
            "Component": ["PC1", "PC2"],
            "Explained_Variance_Ratio":
                pca.explained_variance_ratio_,
        }
    )
    variance.to_csv(
        config_dir
        / "pca_explained_variance.csv",
        index=False,
        encoding="utf-8-sig",
    )

    write_pca_plot(
        coordinates,
        pca.explained_variance_ratio_,
        config_dir / "pca_plot.png",
        (
            "Crashaw and comparison authors: "
            f"MFW={mfw}, culling={culling:g}%"
        ),
    )

    same_author_rate = (
        nearest_individual[
            "Nearest_Is_Same_Author"
        ].eq("Yes").mean()
    )

    same_group_rate = (
        nearest_individual[
            "Nearest_Is_Same_Group"
        ].eq("Yes").mean()
    )

    fp_nearest_group = nearest_group[
        nearest_group["Source_Category"]
        .eq("Crashaw_FP1648")
    ]

    fp_nearest_crashaw_rate = (
        fp_nearest_group[
            "Nearest_Mean_Distance_Group"
        ]
        .str.startswith(
            (
                "CORE_",
                "CONTROL_",
                "FP1648_",
            )
        )
        .mean()
        if not fp_nearest_group.empty
        else np.nan
    )

    return {
        "MFW_Requested": mfw,
        "MFW_Used": len(features),
        "Culling_Percent": culling,
        "Document_Count": len(manifest),
        "Detailed_Group_Count":
            manifest["Detailed_Group"].nunique(),
        "Author_Count":
            manifest["Author_ID"].nunique(),
        "PC1_Explained":
            pca.explained_variance_ratio_[0],
        "PC2_Explained":
            pca.explained_variance_ratio_[1],
        "Nearest_Individual_Same_Author_Rate":
            same_author_rate,
        "Nearest_Mean_Group_Same_Group_Rate":
            same_group_rate,
        "FP1648_Nearest_Group_Is_Crashaw_Rate":
            fp_nearest_crashaw_rate,
        "Matched_Pair_Mean_Delta":
            matched_pairs[
                "Matched_Pair_Delta"
            ].mean()
            if not matched_pairs.empty
            else np.nan,
        "Status": "Completed",
        "Error": "",
    }


def main() -> None:
    args = parse_args()
    project_root = Path.cwd().resolve()

    manifest = pd.read_csv(
        args.manifest.resolve(),
        encoding="utf-8-sig",
    )

    required = {
        "Unit_Pair_ID",
        "Unit_ID",
        "Analytical_Role",
        "Version",
        "Author_ID",
        "Author_Name",
        "Detailed_Group",
        "Source_Category",
        "Token_Count",
        "Target_Tokens",
        "Output_File",
        "Is_Paired",
        "Include_PCA",
        "Include_Delta",
    }
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(
            "Cross-author manifest is missing columns: "
            + ", ".join(sorted(missing))
        )

    manifest = manifest[
        manifest["Include_PCA"].apply(is_yes)
        & manifest["Include_Delta"].apply(is_yes)
    ].copy()

    if manifest.empty:
        raise ValueError(
            "No units are marked for PCA and Delta."
        )

    if manifest["Unit_ID"].duplicated().any():
        raise ValueError(
            "The cross-author manifest contains "
            "duplicate Unit_ID values."
        )

    output_root = args.output_dir.resolve()
    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_rows: list[dict[str, object]] = []

    for mfw in args.mfw:
        for culling in args.culling:
            print(
                f"Running MFW={mfw}, "
                f"culling={culling:g}%..."
            )
            try:
                summary_rows.append(
                    run_configuration(
                        manifest,
                        project_root,
                        output_root,
                        mfw,
                        culling,
                    )
                )
            except Exception as exc:
                summary_rows.append(
                    {
                        "MFW_Requested": mfw,
                        "Culling_Percent": culling,
                        "Status": "Skipped",
                        "Error": str(exc),
                    }
                )
                print(f"  Skipped: {exc}")

    summary = pd.DataFrame(summary_rows)
    summary_path = (
        output_root
        / "cross_author_configuration_summary.csv"
    )
    summary.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"\nSummary: {summary_path}")


if __name__ == "__main__":
    main()
