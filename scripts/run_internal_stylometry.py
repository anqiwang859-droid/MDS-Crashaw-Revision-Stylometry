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
            "Run internal PCA and Burrows-style Delta analyses on matched "
            "Crashaw stylometric units. Core and control corpora are analysed "
            "separately; a combined analysis is also produced as supplementary output."
        )
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--mfw", nargs="+", type=int, default=[50, 100, 200])
    parser.add_argument("--culling", nargs="+", type=float, default=[0, 50])
    return parser.parse_args()


def safe_value(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def is_yes(value: object) -> bool:
    return safe_value(value).lower() in {"yes", "y", "true", "1"}


def read_tokens(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Unit file not found: {path}")
    text = path.read_text(encoding="utf-8-sig").replace("’", "'").lower()
    return TOKEN_RE.findall(text)


def resolve_path(project_root: Path, value: object) -> Path:
    path = Path(safe_value(value))
    return path if path.is_absolute() else project_root / path


def analysis_slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def build_count_matrix(
    subset: pd.DataFrame,
    project_root: Path,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    token_lookup: dict[str, list[str]] = {}
    vocabulary: set[str] = set()
    for _, row in subset.iterrows():
        unit_id = safe_value(row["Unit_ID"])
        tokens = read_tokens(resolve_path(project_root, row["Output_File"]))
        token_lookup[unit_id] = tokens
        vocabulary.update(tokens)

    columns = sorted(vocabulary)
    matrix = pd.DataFrame(0, index=subset["Unit_ID"].astype(str), columns=columns, dtype=float)
    for unit_id, tokens in token_lookup.items():
        counts = pd.Series(tokens).value_counts()
        matrix.loc[unit_id, counts.index] = counts.values
    return matrix, token_lookup


def select_features(
    counts: pd.DataFrame,
    token_lookup: dict[str, list[str]],
    mfw: int,
    culling_percent: float,
) -> tuple[pd.DataFrame, list[str]]:
    document_presence = (counts > 0).sum(axis=0)
    minimum_documents = max(1, math.ceil(len(counts) * culling_percent / 100))
    eligible = document_presence[document_presence >= minimum_documents].index
    totals = counts[eligible].sum(axis=0).sort_values(ascending=False)
    selected = totals.head(mfw).index.tolist()
    if len(selected) < 2:
        raise ValueError(
            f"Only {len(selected)} features survived MFW={mfw}, culling={culling_percent}."
        )

    relative = counts[selected].copy()
    for unit_id in relative.index:
        denominator = len(token_lookup[unit_id])
        relative.loc[unit_id] = relative.loc[unit_id] / denominator * 1000

    nonzero_variance = relative.std(axis=0, ddof=0) > 0
    relative = relative.loc[:, nonzero_variance]
    selected = relative.columns.tolist()
    if len(selected) < 2:
        raise ValueError("Fewer than two non-zero-variance features remain.")
    return relative, selected


def delta_matrix(zscores: np.ndarray) -> np.ndarray:
    n = zscores.shape[0]
    distances = np.zeros((n, n), dtype=float)
    for i in range(n):
        distances[i] = np.mean(np.abs(zscores[i] - zscores), axis=1)
    return distances


def write_pca_plot(
    coordinates: pd.DataFrame,
    explained: np.ndarray,
    title: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    for version, group in coordinates.groupby("Version"):
        ax.scatter(group["PC1"], group["PC2"], label=version, alpha=0.85)
    for _, row in coordinates.iterrows():
        ax.annotate(row["Unit_Pair_ID"], (row["PC1"], row["PC2"]), fontsize=7, alpha=0.75)
    ax.set_xlabel(f"PC1 ({explained[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({explained[1] * 100:.1f}% variance)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def run_one_analysis(
    subset: pd.DataFrame,
    analysis_name: str,
    project_root: Path,
    output_root: Path,
    mfw: int,
    culling: float,
) -> dict[str, object]:
    counts, token_lookup = build_count_matrix(subset, project_root)
    relative, selected_features = select_features(counts, token_lookup, mfw, culling)

    scaler = StandardScaler(with_mean=True, with_std=True)
    zscores_array = scaler.fit_transform(relative)
    zscores = pd.DataFrame(zscores_array, index=relative.index, columns=relative.columns)

    n_components = min(2, zscores.shape[0], zscores.shape[1])
    if n_components < 2:
        raise ValueError("PCA requires at least two samples and two features.")
    pca = PCA(n_components=2)
    coordinates_array = pca.fit_transform(zscores_array)

    metadata = subset.set_index("Unit_ID").loc[relative.index]
    coordinates = pd.DataFrame(
        coordinates_array,
        index=relative.index,
        columns=["PC1", "PC2"],
    )
    coordinates.insert(0, "Unit_ID", coordinates.index)
    coordinates["Unit_Pair_ID"] = metadata["Unit_Pair_ID"].values
    coordinates["Analytical_Role"] = metadata["Analytical_Role"].values
    coordinates["Version"] = metadata["Version"].values
    coordinates["Token_Count"] = metadata["Token_Count"].values

    loadings = pd.DataFrame(
        pca.components_.T,
        index=selected_features,
        columns=["PC1_Loading", "PC2_Loading"],
    )
    loadings.insert(0, "Feature", loadings.index)

    distances_array = delta_matrix(zscores_array)
    distances = pd.DataFrame(distances_array, index=relative.index, columns=relative.index)

    nearest_rows: list[dict[str, object]] = []
    for unit_id in distances.index:
        row = distances.loc[unit_id].drop(index=unit_id).sort_values()
        nearest_id = row.index[0]
        source_meta = metadata.loc[unit_id]
        nearest_meta = metadata.loc[nearest_id]
        nearest_rows.append(
            {
                "Unit_ID": unit_id,
                "Unit_Pair_ID": source_meta["Unit_Pair_ID"],
                "Version": source_meta["Version"],
                "Nearest_Unit_ID": nearest_id,
                "Nearest_Unit_Pair_ID": nearest_meta["Unit_Pair_ID"],
                "Nearest_Version": nearest_meta["Version"],
                "Delta_Distance": row.iloc[0],
                "Nearest_Is_Matched_Pair": (
                    "Yes" if source_meta["Unit_Pair_ID"] == nearest_meta["Unit_Pair_ID"] else "No"
                ),
                "Nearest_Is_Same_Version": (
                    "Yes" if source_meta["Version"] == nearest_meta["Version"] else "No"
                ),
            }
        )
    nearest = pd.DataFrame(nearest_rows)

    paired_rows: list[dict[str, object]] = []
    for pair_id, group in metadata.groupby("Unit_Pair_ID"):
        if set(group["Version"]) != {"1646", "Later"} or len(group) != 2:
            continue
        original_id = group.index[group["Version"] == "1646"][0]
        later_id = group.index[group["Version"] == "Later"][0]
        paired_rows.append(
            {
                "Unit_Pair_ID": pair_id,
                "Original_Unit_ID": original_id,
                "Later_Unit_ID": later_id,
                "Matched_Pair_Delta": distances.loc[original_id, later_id],
            }
        )
    paired = pd.DataFrame(paired_rows)

    within_1646: list[float] = []
    within_later: list[float] = []
    between_versions: list[float] = []
    ids = list(distances.index)
    for i, first in enumerate(ids):
        for second in ids[i + 1:]:
            first_version = metadata.loc[first, "Version"]
            second_version = metadata.loc[second, "Version"]
            value = distances.loc[first, second]
            if first_version == second_version == "1646":
                within_1646.append(value)
            elif first_version == second_version == "Later":
                within_later.append(value)
            else:
                between_versions.append(value)

    configuration_dir = (
        output_root
        / analysis_slug(analysis_name)
        / f"mfw_{mfw}"
        / f"culling_{str(culling).replace('.', '_')}"
    )
    configuration_dir.mkdir(parents=True, exist_ok=True)

    relative.to_csv(configuration_dir / "relative_frequency_matrix.csv", encoding="utf-8-sig")
    zscores.to_csv(configuration_dir / "zscore_matrix.csv", encoding="utf-8-sig")
    coordinates.to_csv(configuration_dir / "pca_coordinates.csv", index=False, encoding="utf-8-sig")
    loadings.to_csv(configuration_dir / "pca_loadings.csv", index=False, encoding="utf-8-sig")
    distances.to_csv(configuration_dir / "delta_distance_matrix.csv", encoding="utf-8-sig")
    nearest.to_csv(configuration_dir / "delta_nearest_neighbours.csv", index=False, encoding="utf-8-sig")
    paired.to_csv(configuration_dir / "matched_pair_delta.csv", index=False, encoding="utf-8-sig")

    variance = pd.DataFrame(
        {
            "Component": ["PC1", "PC2"],
            "Explained_Variance_Ratio": pca.explained_variance_ratio_,
        }
    )
    variance.to_csv(configuration_dir / "pca_explained_variance.csv", index=False, encoding="utf-8-sig")

    write_pca_plot(
        coordinates,
        pca.explained_variance_ratio_,
        f"{analysis_name}: MFW={mfw}, culling={culling:g}%",
        configuration_dir / "pca_plot.png",
    )

    return {
        "Analysis": analysis_name,
        "MFW_Requested": mfw,
        "MFW_Used": len(selected_features),
        "Culling_Percent": culling,
        "Document_Count": len(subset),
        "Unit_Pair_Count": subset["Unit_Pair_ID"].nunique(),
        "PC1_Explained": pca.explained_variance_ratio_[0],
        "PC2_Explained": pca.explained_variance_ratio_[1],
        "Mean_Matched_Pair_Delta": paired["Matched_Pair_Delta"].mean() if not paired.empty else np.nan,
        "Median_Matched_Pair_Delta": paired["Matched_Pair_Delta"].median() if not paired.empty else np.nan,
        "Mean_Within_1646_Delta": np.mean(within_1646) if within_1646 else np.nan,
        "Mean_Within_Later_Delta": np.mean(within_later) if within_later else np.nan,
        "Mean_Between_Version_Delta": np.mean(between_versions) if between_versions else np.nan,
        "Matched_Pair_Nearest_Rate": (
            (nearest["Nearest_Is_Matched_Pair"] == "Yes").mean() if not nearest.empty else np.nan
        ),
        "Same_Version_Nearest_Rate": (
            (nearest["Nearest_Is_Same_Version"] == "Yes").mean() if not nearest.empty else np.nan
        ),
    }


def main() -> None:
    args = parse_args()
    project_root = Path.cwd().resolve()
    manifest = pd.read_csv(args.manifest.resolve(), encoding="utf-8-sig")
    required = {
        "Unit_Pair_ID", "Unit_ID", "Analytical_Role", "Version",
        "Token_Count", "Output_File", "Include_PCA", "Include_Delta",
    }
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError("Unit manifest is missing columns: " + ", ".join(sorted(missing)))

    manifest = manifest[
        manifest["Include_PCA"].apply(is_yes)
        & manifest["Include_Delta"].apply(is_yes)
    ].copy()
    if manifest.empty:
        raise ValueError("No analysis units are marked for PCA and Delta.")

    analyses = {
        "Core Revised Pair only": manifest[manifest["Analytical_Role"] == "Core Revised Pair"].copy(),
        "Unchanged Control only": manifest[manifest["Analytical_Role"] == "Unchanged Control"].copy(),
        "Combined supplementary": manifest.copy(),
    }

    output_root = args.output_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, object]] = []

    for analysis_name, subset in analyses.items():
        if subset["Unit_ID"].nunique() < 4:
            print(f"Skipping {analysis_name}: fewer than four documents.")
            continue
        for mfw in args.mfw:
            for culling in args.culling:
                print(f"Running {analysis_name}, MFW={mfw}, culling={culling}%...")
                try:
                    summary_rows.append(
                        run_one_analysis(
                            subset=subset,
                            analysis_name=analysis_name,
                            project_root=project_root,
                            output_root=output_root,
                            mfw=mfw,
                            culling=culling,
                        )
                    )
                except ValueError as error:
                    summary_rows.append(
                        {
                            "Analysis": analysis_name,
                            "MFW_Requested": mfw,
                            "Culling_Percent": culling,
                            "Status": "Skipped",
                            "Error": str(error),
                        }
                    )
                    print(f"  Skipped: {error}")

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_root / "stylometry_configuration_summary.csv", index=False, encoding="utf-8-sig")
    print(f"Summary: {output_root / 'stylometry_configuration_summary.csv'}")


if __name__ == "__main__":
    main()