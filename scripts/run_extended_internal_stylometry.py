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
FP_ROLE = "1648 First Publication"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run extended Crashaw PCA and Burrows-style Delta analyses on "
            "paired 1646/later units plus single-version FP1648 units."
        )
    )
    parser.add_argument("--paired-manifest", required=True, type=Path)
    parser.add_argument("--fp1648-manifest", required=True, type=Path)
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


def derive_detailed_group(row: pd.Series) -> str:
    role = safe_value(row["Analytical_Role"])
    version = safe_value(row["Version"])
    if role == "Core Revised Pair":
        return "CORE_1646" if version == "1646" else "CORE_LATER"
    if role == "Unchanged Control":
        return "CONTROL_1646" if version == "1646" else "CONTROL_LATER"
    if role == FP_ROLE:
        return safe_value(row.get("Analysis_Group", "")) or "FP1648"
    return f"{analysis_slug(role).upper()}_{analysis_slug(version).upper()}"


def derive_primary_group(row: pd.Series) -> str:
    role = safe_value(row["Analytical_Role"])
    version = safe_value(row["Version"])
    if role == "Core Revised Pair":
        return "CORE_1646" if version == "1646" else "CORE_LATER"
    if role == "Unchanged Control":
        return "CONTROL_1646" if version == "1646" else "CONTROL_LATER"
    if role == FP_ROLE:
        return "FP1648"
    return safe_value(row.get("Corpus_Group", "")) or role


def load_and_prepare_manifests(
    paired_path: Path,
    fp_path: Path,
) -> pd.DataFrame:
    paired = pd.read_csv(paired_path, encoding="utf-8-sig")
    fp = pd.read_csv(fp_path, encoding="utf-8-sig")

    required = {
        "Unit_Pair_ID",
        "Unit_ID",
        "Analytical_Role",
        "Version",
        "Token_Count",
        "Target_Tokens",
        "Output_File",
        "Include_PCA",
        "Include_Delta",
    }
    for label, frame in (("paired", paired), ("FP1648", fp)):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(
                f"{label} manifest is missing columns: "
                + ", ".join(sorted(missing))
            )

    paired = paired.copy()
    fp = fp.copy()

    if "Is_Paired" not in paired.columns:
        paired["Is_Paired"] = "Yes"
    if "Corpus_Group" not in paired.columns:
        paired["Corpus_Group"] = "CRA_PAIRED"
    if "Analysis_Group" not in paired.columns:
        paired["Analysis_Group"] = ""
    if "Text_Basis" not in paired.columns:
        paired["Text_Basis"] = paired["Version"]
    if "Representation" not in paired.columns:
        paired["Representation"] = ""

    if "Is_Paired" not in fp.columns:
        fp["Is_Paired"] = "No"
    if "Corpus_Group" not in fp.columns:
        fp["Corpus_Group"] = "CRA_FP1648_GUTENBERG"
    if "Analysis_Group" not in fp.columns:
        fp["Analysis_Group"] = "FP1648"
    if "Text_Basis" not in fp.columns:
        fp["Text_Basis"] = ""
    if "Representation" not in fp.columns:
        fp["Representation"] = ""

    paired["Source_Manifest"] = str(paired_path)
    fp["Source_Manifest"] = str(fp_path)

    combined = pd.concat([paired, fp], ignore_index=True, sort=False)
    combined["Unit_ID"] = combined["Unit_ID"].astype(str)

    if combined["Unit_ID"].duplicated().any():
        duplicates = combined.loc[
            combined["Unit_ID"].duplicated(), "Unit_ID"
        ].tolist()
        raise ValueError(f"Duplicate Unit_ID values across manifests: {duplicates}")

    targets = sorted(
        {
            int(float(value))
            for value in combined["Target_Tokens"]
            if safe_value(value)
        }
    )
    if len(targets) != 1:
        raise ValueError(
            f"All units must share one target-token setting; found {targets}."
        )

    combined["Detailed_Group"] = combined.apply(
        derive_detailed_group,
        axis=1,
    )
    combined["Primary_Group"] = combined.apply(
        derive_primary_group,
        axis=1,
    )
    return combined


def build_count_matrix(
    subset: pd.DataFrame,
    project_root: Path,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    token_lookup: dict[str, list[str]] = {}
    vocabulary: set[str] = set()

    for _, row in subset.iterrows():
        unit_id = safe_value(row["Unit_ID"])
        tokens = read_tokens(resolve_path(project_root, row["Output_File"]))
        if not tokens:
            raise ValueError(f"No tokens found for unit {unit_id}.")
        token_lookup[unit_id] = tokens
        vocabulary.update(tokens)

    columns = sorted(vocabulary)
    matrix = pd.DataFrame(
        0,
        index=subset["Unit_ID"].astype(str),
        columns=columns,
        dtype=float,
    )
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
    minimum_documents = max(
        1,
        math.ceil(len(counts) * culling_percent / 100),
    )
    eligible = document_presence[
        document_presence >= minimum_documents
    ].index
    totals = counts[eligible].sum(axis=0).sort_values(ascending=False)
    selected = totals.head(mfw).index.tolist()

    if len(selected) < 2:
        raise ValueError(
            f"Only {len(selected)} features survived "
            f"MFW={mfw}, culling={culling_percent}."
        )

    relative = counts[selected].copy()
    for unit_id in relative.index:
        relative.loc[unit_id] = (
            relative.loc[unit_id] / len(token_lookup[unit_id]) * 1000
        )

    nonzero_variance = relative.std(axis=0, ddof=0) > 0
    relative = relative.loc[:, nonzero_variance]
    selected = relative.columns.tolist()

    if len(selected) < 2:
        raise ValueError("Fewer than two non-zero-variance features remain.")
    return relative, selected


def delta_matrix(zscores: np.ndarray) -> np.ndarray:
    distances = np.zeros((zscores.shape[0], zscores.shape[0]), dtype=float)
    for index in range(zscores.shape[0]):
        distances[index] = np.mean(
            np.abs(zscores[index] - zscores),
            axis=1,
        )
    return distances


def write_pca_plot(
    coordinates: pd.DataFrame,
    explained: np.ndarray,
    title: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    for group_name, group in coordinates.groupby("Detailed_Group"):
        ax.scatter(
            group["PC1"],
            group["PC2"],
            label=group_name,
            alpha=0.82,
        )

    for _, row in coordinates.iterrows():
        ax.annotate(
            row["Unit_ID"],
            (row["PC1"], row["PC2"]),
            fontsize=6,
            alpha=0.70,
        )

    ax.set_xlabel(f"PC1 ({explained[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({explained[1] * 100:.1f}% variance)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def pairwise_group_distances(
    distances: pd.DataFrame,
    metadata: pd.DataFrame,
    group_column: str,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    groups = sorted(metadata[group_column].dropna().astype(str).unique())

    for first_index, first_group in enumerate(groups):
        first_ids = metadata.index[
            metadata[group_column].astype(str) == first_group
        ].tolist()

        for second_group in groups[first_index:]:
            second_ids = metadata.index[
                metadata[group_column].astype(str) == second_group
            ].tolist()
            values: list[float] = []

            for first_id in first_ids:
                for second_id in second_ids:
                    if first_id == second_id:
                        continue
                    if first_group == second_group and first_id > second_id:
                        continue
                    values.append(float(distances.loc[first_id, second_id]))

            if not values:
                continue

            rows.append(
                {
                    "Grouping": group_column,
                    "Group_1": first_group,
                    "Group_2": second_group,
                    "Distance_Count": len(values),
                    "Mean_Delta": float(np.mean(values)),
                    "Median_Delta": float(np.median(values)),
                    "Minimum_Delta": float(np.min(values)),
                    "Maximum_Delta": float(np.max(values)),
                }
            )

    return pd.DataFrame(rows)


def fp_distance_outputs(
    distances: pd.DataFrame,
    metadata: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fp_ids = metadata.index[
        metadata["Analytical_Role"] == FP_ROLE
    ].tolist()
    rows: list[dict[str, object]] = []

    for fp_id in fp_ids:
        source_meta = metadata.loc[fp_id]
        for target_group in sorted(
            metadata["Detailed_Group"].dropna().astype(str).unique()
        ):
            target_ids = metadata.index[
                metadata["Detailed_Group"].astype(str) == target_group
            ].tolist()
            target_ids = [unit_id for unit_id in target_ids if unit_id != fp_id]
            if not target_ids:
                continue

            values = distances.loc[fp_id, target_ids].sort_values()
            rows.append(
                {
                    "FP_Unit_ID": fp_id,
                    "FP_Analysis_Group": source_meta["Detailed_Group"],
                    "Target_Group": target_group,
                    "Target_Document_Count": len(target_ids),
                    "Mean_Delta_To_Group": float(values.mean()),
                    "Median_Delta_To_Group": float(values.median()),
                    "Minimum_Delta_To_Group": float(values.iloc[0]),
                    "Nearest_Unit_In_Group": values.index[0],
                }
            )

    by_unit = pd.DataFrame(rows)
    if by_unit.empty:
        return by_unit, pd.DataFrame(), pd.DataFrame()

    aggregate = (
        by_unit.groupby(
            ["FP_Analysis_Group", "Target_Group"],
            as_index=False,
        )
        .agg(
            FP_Unit_Count=("FP_Unit_ID", "nunique"),
            Mean_Of_Mean_Delta=("Mean_Delta_To_Group", "mean"),
            Median_Of_Mean_Delta=("Mean_Delta_To_Group", "median"),
            Mean_Minimum_Delta=("Minimum_Delta_To_Group", "mean"),
        )
    )

    nearest_reference = (
        by_unit.sort_values(
            ["FP_Unit_ID", "Mean_Delta_To_Group", "Target_Group"]
        )
        .groupby("FP_Unit_ID", as_index=False)
        .first()
    )
    nearest_counts = (
        nearest_reference.groupby(
            ["FP_Analysis_Group", "Target_Group"],
            as_index=False,
        )
        .agg(FP_Unit_Count=("FP_Unit_ID", "count"))
        .rename(columns={"Target_Group": "Nearest_Mean_Distance_Group"})
    )

    return by_unit, aggregate, nearest_counts


def run_one_analysis(
    subset: pd.DataFrame,
    analysis_name: str,
    project_root: Path,
    output_root: Path,
    mfw: int,
    culling: float,
) -> dict[str, object]:
    counts, token_lookup = build_count_matrix(subset, project_root)
    relative, selected_features = select_features(
        counts,
        token_lookup,
        mfw,
        culling,
    )

    scaler = StandardScaler(with_mean=True, with_std=True)
    zscores_array = scaler.fit_transform(relative)
    zscores = pd.DataFrame(
        zscores_array,
        index=relative.index,
        columns=relative.columns,
    )

    if min(zscores.shape[0], zscores.shape[1]) < 2:
        raise ValueError("PCA requires at least two samples and two features.")

    pca = PCA(n_components=2)
    coordinates_array = pca.fit_transform(zscores_array)

    metadata = subset.set_index("Unit_ID").loc[relative.index].copy()
    coordinates = pd.DataFrame(
        coordinates_array,
        index=relative.index,
        columns=["PC1", "PC2"],
    )
    coordinates.insert(0, "Unit_ID", coordinates.index)

    for column in (
        "Unit_Pair_ID",
        "Analytical_Role",
        "Version",
        "Detailed_Group",
        "Primary_Group",
        "Analysis_Group",
        "Text_Basis",
        "Token_Count",
        "Is_Paired",
    ):
        coordinates[column] = metadata[column].values

    loadings = pd.DataFrame(
        pca.components_.T,
        index=selected_features,
        columns=["PC1_Loading", "PC2_Loading"],
    )
    loadings.insert(0, "Feature", loadings.index)

    distances_array = delta_matrix(zscores_array)
    distances = pd.DataFrame(
        distances_array,
        index=relative.index,
        columns=relative.index,
    )

    nearest_rows: list[dict[str, object]] = []
    for unit_id in distances.index:
        ordered = distances.loc[unit_id].drop(index=unit_id).sort_values()
        nearest_id = ordered.index[0]
        source_meta = metadata.loc[unit_id]
        nearest_meta = metadata.loc[nearest_id]

        matched_pair = (
            is_yes(source_meta["Is_Paired"])
            and is_yes(nearest_meta["Is_Paired"])
            and source_meta["Unit_Pair_ID"] == nearest_meta["Unit_Pair_ID"]
        )

        nearest_rows.append(
            {
                "Unit_ID": unit_id,
                "Unit_Pair_ID": source_meta["Unit_Pair_ID"],
                "Analytical_Role": source_meta["Analytical_Role"],
                "Version": source_meta["Version"],
                "Detailed_Group": source_meta["Detailed_Group"],
                "Primary_Group": source_meta["Primary_Group"],
                "Source_Is_Paired": source_meta["Is_Paired"],
                "Nearest_Unit_ID": nearest_id,
                "Nearest_Unit_Pair_ID": nearest_meta["Unit_Pair_ID"],
                "Nearest_Analytical_Role": nearest_meta["Analytical_Role"],
                "Nearest_Version": nearest_meta["Version"],
                "Nearest_Detailed_Group": nearest_meta["Detailed_Group"],
                "Nearest_Primary_Group": nearest_meta["Primary_Group"],
                "Delta_Distance": float(ordered.iloc[0]),
                "Nearest_Is_Matched_Pair": "Yes" if matched_pair else "No",
                "Nearest_Is_Same_Detailed_Group": (
                    "Yes"
                    if source_meta["Detailed_Group"]
                    == nearest_meta["Detailed_Group"]
                    else "No"
                ),
                "Nearest_Is_Same_Primary_Group": (
                    "Yes"
                    if source_meta["Primary_Group"]
                    == nearest_meta["Primary_Group"]
                    else "No"
                ),
            }
        )
    nearest = pd.DataFrame(nearest_rows)

    paired_rows: list[dict[str, object]] = []
    for pair_id, group in metadata.groupby("Unit_Pair_ID"):
        if len(group) != 2:
            continue
        if not all(is_yes(value) for value in group["Is_Paired"]):
            continue
        if set(group["Version"]) != {"1646", "Later"}:
            continue

        original_id = group.index[group["Version"] == "1646"][0]
        later_id = group.index[group["Version"] == "Later"][0]
        paired_rows.append(
            {
                "Unit_Pair_ID": pair_id,
                "Original_Unit_ID": original_id,
                "Later_Unit_ID": later_id,
                "Analytical_Role": group["Analytical_Role"].iloc[0],
                "Matched_Pair_Delta": float(
                    distances.loc[original_id, later_id]
                ),
            }
        )
    paired = pd.DataFrame(paired_rows)

    detailed_group_distances = pairwise_group_distances(
        distances,
        metadata,
        "Detailed_Group",
    )
    primary_group_distances = pairwise_group_distances(
        distances,
        metadata,
        "Primary_Group",
    )
    group_distances = pd.concat(
        [detailed_group_distances, primary_group_distances],
        ignore_index=True,
        sort=False,
    )

    fp_by_unit, fp_summary, fp_nearest_counts = fp_distance_outputs(
        distances,
        metadata,
    )

    configuration_dir = (
        output_root
        / analysis_slug(analysis_name)
        / f"mfw_{mfw}"
        / f"culling_{str(culling).replace('.', '_')}"
    )
    configuration_dir.mkdir(parents=True, exist_ok=True)

    relative.to_csv(
        configuration_dir / "relative_frequency_matrix.csv",
        encoding="utf-8-sig",
    )
    zscores.to_csv(
        configuration_dir / "zscore_matrix.csv",
        encoding="utf-8-sig",
    )
    coordinates.to_csv(
        configuration_dir / "pca_coordinates.csv",
        index=False,
        encoding="utf-8-sig",
    )
    loadings.to_csv(
        configuration_dir / "pca_loadings.csv",
        index=False,
        encoding="utf-8-sig",
    )
    distances.to_csv(
        configuration_dir / "delta_distance_matrix.csv",
        encoding="utf-8-sig",
    )
    nearest.to_csv(
        configuration_dir / "delta_nearest_neighbours.csv",
        index=False,
        encoding="utf-8-sig",
    )
    paired.to_csv(
        configuration_dir / "matched_pair_delta.csv",
        index=False,
        encoding="utf-8-sig",
    )
    group_distances.to_csv(
        configuration_dir / "group_delta_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    fp_by_unit.to_csv(
        configuration_dir / "fp1648_distance_by_unit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    fp_summary.to_csv(
        configuration_dir / "fp1648_distance_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    fp_nearest_counts.to_csv(
        configuration_dir / "fp1648_nearest_group_counts.csv",
        index=False,
        encoding="utf-8-sig",
    )

    variance = pd.DataFrame(
        {
            "Component": ["PC1", "PC2"],
            "Explained_Variance_Ratio": pca.explained_variance_ratio_,
        }
    )
    variance.to_csv(
        configuration_dir / "pca_explained_variance.csv",
        index=False,
        encoding="utf-8-sig",
    )

    write_pca_plot(
        coordinates,
        pca.explained_variance_ratio_,
        f"{analysis_name}: MFW={mfw}, culling={culling:g}%",
        configuration_dir / "pca_plot.png",
    )

    fp_nearest_same_primary = np.nan
    fp_rows = nearest[nearest["Analytical_Role"] == FP_ROLE]
    if not fp_rows.empty:
        fp_nearest_same_primary = (
            fp_rows["Nearest_Is_Same_Primary_Group"] == "Yes"
        ).mean()

    return {
        "Analysis": analysis_name,
        "MFW_Requested": mfw,
        "MFW_Used": len(selected_features),
        "Culling_Percent": culling,
        "Document_Count": len(subset),
        "Paired_Unit_Pair_Count": (
            metadata[metadata["Is_Paired"].apply(is_yes)][
                "Unit_Pair_ID"
            ].nunique()
        ),
        "FP1648_Document_Count": int(
            (metadata["Analytical_Role"] == FP_ROLE).sum()
        ),
        "PC1_Explained": pca.explained_variance_ratio_[0],
        "PC2_Explained": pca.explained_variance_ratio_[1],
        "Mean_Matched_Pair_Delta": (
            paired["Matched_Pair_Delta"].mean()
            if not paired.empty
            else np.nan
        ),
        "Median_Matched_Pair_Delta": (
            paired["Matched_Pair_Delta"].median()
            if not paired.empty
            else np.nan
        ),
        "Matched_Pair_Nearest_Rate": (
            (
                nearest.loc[
                    nearest["Source_Is_Paired"].apply(is_yes),
                    "Nearest_Is_Matched_Pair",
                ]
                == "Yes"
            ).mean()
            if not nearest.loc[
                nearest["Source_Is_Paired"].apply(is_yes)
            ].empty
            else np.nan
        ),
        "FP1648_Nearest_FP1648_Rate": fp_nearest_same_primary,
        "Status": "Completed",
    }


def main() -> None:
    args = parse_args()
    project_root = Path.cwd().resolve()

    manifest = load_and_prepare_manifests(
        paired_path=args.paired_manifest.resolve(),
        fp_path=args.fp1648_manifest.resolve(),
    )
    manifest = manifest[
        manifest["Include_PCA"].apply(is_yes)
        & manifest["Include_Delta"].apply(is_yes)
    ].copy()

    if manifest.empty:
        raise ValueError("No units are marked for both PCA and Delta.")

    analyses = {
        "Core Revised Pair only": manifest[
            manifest["Analytical_Role"] == "Core Revised Pair"
        ].copy(),
        "Unchanged Control only": manifest[
            manifest["Analytical_Role"] == "Unchanged Control"
        ].copy(),
        "Paired Crashaw only": manifest[
            manifest["Analytical_Role"].isin(
                ["Core Revised Pair", "Unchanged Control"]
            )
        ].copy(),
        "FP1648 only": manifest[
            manifest["Analytical_Role"] == FP_ROLE
        ].copy(),
        "Core plus FP1648": manifest[
            manifest["Analytical_Role"].isin(
                ["Core Revised Pair", FP_ROLE]
            )
        ].copy(),
        "Control plus FP1648": manifest[
            manifest["Analytical_Role"].isin(
                ["Unchanged Control", FP_ROLE]
            )
        ].copy(),
        "All Crashaw groups": manifest.copy(),
    }

    output_root = args.output_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    combined_manifest_path = output_root / "combined_unit_manifest.csv"
    manifest.to_csv(
        combined_manifest_path,
        index=False,
        encoding="utf-8-sig",
    )

    summary_rows: list[dict[str, object]] = []

    print(f"Combined units: {len(manifest)}")
    print(
        manifest.groupby(
            ["Analytical_Role", "Version"],
            dropna=False,
        )["Unit_ID"].count().to_string()
    )

    for analysis_name, subset in analyses.items():
        if subset["Unit_ID"].nunique() < 4:
            print(f"Skipping {analysis_name}: fewer than four documents.")
            continue

        for mfw in args.mfw:
            for culling in args.culling:
                print(
                    f"Running {analysis_name}, "
                    f"MFW={mfw}, culling={culling}%..."
                )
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
    summary_path = output_root / "stylometry_configuration_summary.csv"
    summary.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"Combined manifest: {combined_manifest_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
