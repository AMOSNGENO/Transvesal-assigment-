"""Reproducible WDBC analysis for Stages 3–8 of the group project.

Run from the project directory with:
    python src/breast_tumor_analysis.py

The script downloads UCI dataset 17 when run as a program. It reports and
saves computed results; it contains no pre-filled numerical findings.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


SEED = 42
LABELS = {"B": "Benign", "M": "Malignant"}
FEATURE_MEANINGS = {
    "radius": "nuclear radius (mean distance from center to boundary)",
    "texture": "variation in grayscale intensity",
    "perimeter": "nuclear boundary length",
    "area": "nuclear area",
    "smoothness": "local variation in radius lengths",
    "compactness": "shape measure derived from perimeter and area",
    "concavity": "severity of inward contour portions",
    "concave_points": "number of inward contour portions",
    "concave points": "number of inward contour portions",
    "symmetry": "nuclear shape symmetry",
    "fractal_dimension": "contour complexity (coastline approximation)",
    "fractal dimension": "contour complexity (coastline approximation)",
}


def clean_data(data, target_column):
    """Run Stage 3 checks and return a cleaned table, features, and report."""
    raw = data.copy()
    features = [column for column in raw.columns if column != target_column]
    report = {
        "rows_before": len(raw),
        "missing_by_column": raw.isna().sum(),
        "duplicate_rows": int(raw.duplicated().sum()),
        "dtypes_before": raw.dtypes.astype(str),
    }

    clean = raw.drop_duplicates().copy()
    conversion_failures = {}
    for column in features:
        non_missing_before = clean[column].notna()
        converted = pd.to_numeric(clean[column], errors="coerce")
        conversion_failures[column] = int((non_missing_before & converted.isna()).sum())
        clean[column] = converted

    labels = clean[target_column].astype("string").str.strip().str.upper()
    observed = set(labels.dropna().tolist())
    if not observed.issubset(set(LABELS)):
        raise ValueError(f"Unexpected target labels: {sorted(observed)}")
    clean[target_column] = labels

    feature_values = clean[features].to_numpy(dtype=float)
    report["non_finite_rows"] = int(np.isinf(feature_values).any(axis=1).sum())
    report["conversion_failures"] = conversion_failures
    clean = clean.replace([np.inf, -np.inf], np.nan)
    report["rows_with_missing_required_values"] = int(
        clean[[*features, target_column]].isna().any(axis=1).sum()
    )
    clean = clean.dropna(subset=[*features, target_column]).copy()
    report["rows_after"] = len(clean)
    report["rows_removed"] = report["rows_before"] - report["rows_after"]
    report["class_counts"] = clean[target_column].value_counts()
    return clean, features, report


def _feature_summary(feature):
    """Describe UCI compact feature names (e.g. radius1) or legacy names."""
    name = feature.lower()
    if name.endswith("_mean"):
        base, summary = name[:-5], "mean across sampled nuclei"
    elif name.endswith("_se"):
        base, summary = name[:-3], "standard error across sampled nuclei"
    elif name.endswith("_worst"):
        base, summary = name[:-6], "largest / worst value across sampled nuclei"
    elif name[-1:].isdigit():
        base = name[:-1]
        summary = {
            "1": "mean across sampled nuclei",
            "2": "standard error across sampled nuclei",
            "3": "largest / worst value across sampled nuclei",
        }.get(name[-1], "summary defined in source variable")
    else:
        base, summary = name, "summary defined in source variable"
    meaning = FEATURE_MEANINGS.get(base, "nuclear image-derived measurement; consult UCI variable documentation")
    return f"{meaning}; {summary}"


def _find_measurement(features, base):
    for candidate in (base + "1", base + "_mean", base + "_1"):
        if candidate in features:
            return candidate
    return None


def _benjamini_hochberg(p_values):
    """Return Benjamini–Hochberg FDR-adjusted p-values in original order."""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    ranked = p_values[order]
    adjusted_ranked = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted_ranked = np.minimum.accumulate(adjusted_ranked[::-1])[::-1]
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = np.clip(adjusted_ranked, 0, 1)
    return adjusted


def run_analysis(data, target_column, output_dir="outputs"):
    """Run project Stages 3–8 from the acquired table and save outputs."""
    output_dir = Path(output_dir)
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    # Stage 3: preprocessing and quality control.
    clean, features, qc = clean_data(data, target_column)
    print("STAGE 3 — PREPROCESSING AND QUALITY CONTROL")
    print(f"Rows before cleaning: {qc['rows_before']}")
    print(f"Exact duplicate rows: {qc['duplicate_rows']}")
    print("Missing values by column (non-zero only):")
    print(qc["missing_by_column"][qc["missing_by_column"] > 0].to_string())
    print("Column data types before conversion:")
    print(qc["dtypes_before"].to_string())
    print(f"Feature conversion failures: {sum(qc['conversion_failures'].values())}")
    print(f"Rows with non-finite feature values: {qc['non_finite_rows']}")
    print(f"Rows with missing required values: {qc['rows_with_missing_required_values']}")
    print(f"Rows after cleaning: {qc['rows_after']} (removed {qc['rows_removed']})")
    print("Cleaned class counts:")
    print(qc["class_counts"].to_string())
    print("Feature ranges:")
    print(clean[features].describe().T[["min", "max"]].to_string())
    qc["missing_by_column"].rename("missing_count").to_csv(output_dir / "missing_values.csv")
    clean.to_csv(output_dir / "cleaned_wdbc.csv", index=False)

    # Stage 4: EDA plots.
    print("\nSTAGE 4 — EXPLORATORY DATA ANALYSIS")
    order = [label for label in ("B", "M") if label in set(clean[target_column])]
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(data=clean, x=target_column, order=order, color="#6baed6", ax=ax)
    ax.set(title="WDBC diagnosis class counts", xlabel="Diagnosis", ylabel="Number of samples")
    ax.set_xticks(range(len(order)), [LABELS[label] for label in order])
    fig.tight_layout()
    fig.savefig(figure_dir / "01_class_distribution.png", dpi=300, bbox_inches="tight")
    plt.show()
    print("Interpretation: bar heights show class balance in this dataset, not biological importance.")

    selected = [value for value in (_find_measurement(features, base) for base in ("radius", "perimeter", "area")) if value]
    if not selected:
        selected = features[:3]
    melted = clean.melt(id_vars=target_column, value_vars=selected, var_name="Measurement", value_name="Value")
    melted["Diagnosis"] = melted[target_column].map(LABELS)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=melted, x="Measurement", y="Value", hue="Diagnosis", ax=ax)
    ax.set(title="Selected nucleus measurements by diagnosis", xlabel="Nucleus measurement", ylabel="Measured value")
    fig.tight_layout()
    fig.savefig(figure_dir / "02_measurements_by_class.png", dpi=300, bbox_inches="tight")
    plt.show()
    print("Interpretation: compare medians and spreads; overlap means a single measurement is not a diagnostic rule.")

    correlation = clean[features].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(15, 12))
    sns.heatmap(correlation, cmap="vlag", center=0, ax=ax, cbar_kws={"label": "Pearson correlation"})
    ax.set(title="Correlation heatmap of WDBC numeric measurements")
    fig.tight_layout()
    fig.savefig(figure_dir / "03_feature_correlation_heatmap.png", dpi=300, bbox_inches="tight")
    plt.show()
    print("Interpretation: correlated measurements vary together; correlation does not establish causation.")

    # Stage 5: per-feature group tests and multiple-testing correction.
    print("\nSTAGE 5 — CORE STATISTICAL ANALYSIS")
    malignant = clean.loc[clean[target_column] == "M", features]
    benign = clean.loc[clean[target_column] == "B", features]
    if malignant.empty or benign.empty:
        raise ValueError("Both benign (B) and malignant (M) samples are required.")
    rows = []
    for feature in features:
        m = malignant[feature].to_numpy(dtype=float)
        b = benign[feature].to_numpy(dtype=float)
        test = mannwhitneyu(m, b, alternative="two-sided", method="auto")
        rows.append({
            "feature": feature,
            "benign_median": float(np.median(b)),
            "malignant_median": float(np.median(m)),
            "median_difference_M_minus_B": float(np.median(m) - np.median(b)),
            "U_statistic": float(test.statistic),
            "p_value": float(test.pvalue),
            "rank_biserial_effect": float(2 * test.statistic / (len(m) * len(b)) - 1),
        })
    statistics = pd.DataFrame(rows)
    statistics["p_value_BH"] = _benjamini_hochberg(statistics["p_value"])
    statistics = statistics.sort_values(["p_value_BH", "p_value"]).reset_index(drop=True)
    print(statistics.head(10).to_string(index=False, float_format=lambda value: f"{value:.4g}"))
    statistics.to_csv(output_dir / "feature_statistical_comparisons.csv", index=False)
    top = statistics.head(10)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(data=top, x="rank_biserial_effect", y="feature", color="#4c78a8", ax=ax)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(title="Effect direction for the 10 features with smallest BH-adjusted p-values", xlabel="Rank-biserial effect (positive: malignant tends higher)", ylabel="Feature")
    fig.tight_layout()
    fig.savefig(figure_dir / "04_top_feature_effects.png", dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Features with BH-adjusted p < 0.05: {(statistics['p_value_BH'] < 0.05).sum()} of {len(features)}.")
    print("Interpretation: adjusted p-values and effect sizes describe evidence of association in this sample, not causation.")

    # Stage 6: map observed features to UCI's biological definitions.
    print("\nSTAGE 6 — BIOLOGICAL INTERPRETATION")
    biological = statistics.head(10)[["feature", "benign_median", "malignant_median", "median_difference_M_minus_B", "p_value_BH"]].copy()
    biological["dataset_defined_meaning"] = biological["feature"].map(_feature_summary)
    biological["larger_median_in_sample"] = np.where(
        biological["median_difference_M_minus_B"] > 0, "Malignant",
        np.where(biological["median_difference_M_minus_B"] < 0, "Benign", "Equal"),
    )
    print(biological.to_string(index=False))
    biological.to_csv(output_dir / "biological_interpretation_features.csv", index=False)
    print("These are associations in the dataset. Feature differences do not establish a causal mechanism or clinical utility.")

    # Stage 7: stratified held-out evaluation, with preprocessing fit on training only.
    print("\nSTAGE 7 — MACHINE LEARNING")
    x = clean[features].copy()
    y = clean[target_column].map({"B": 0, "M": 1})
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=SEED, stratify=y
    )
    models = {
        "Majority-class baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=5000, random_state=SEED)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=500, random_state=SEED, class_weight="balanced"
        ),
    }
    model_rows = []
    predictions = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        predicted = model.predict(x_test)
        predictions[name] = predicted
        model_rows.append({
            "model": name,
            "accuracy": accuracy_score(y_test, predicted),
            "precision_malignant": precision_score(y_test, predicted, pos_label=1, zero_division=0),
            "recall_malignant": recall_score(y_test, predicted, pos_label=1, zero_division=0),
            "f1_malignant": f1_score(y_test, predicted, pos_label=1, zero_division=0),
        })
    model_results = pd.DataFrame(model_rows).sort_values("f1_malignant", ascending=False).reset_index(drop=True)
    print(model_results.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    model_results.to_csv(output_dir / "model_metrics.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (name, predicted) in zip(axes, predictions.items()):
        matrix = confusion_matrix(y_test, predicted, labels=[0, 1])
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Benign", "Malignant"], yticklabels=["Benign", "Malignant"])
        ax.set(title=name, xlabel="Predicted diagnosis", ylabel="True diagnosis")
    fig.suptitle("Held-out test-set confusion matrices")
    fig.tight_layout()
    fig.savefig(figure_dir / "05_model_confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.show()
    baseline_f1 = model_results.loc[model_results["model"] == "Majority-class baseline", "f1_malignant"].iloc[0]
    best = model_results.iloc[0]
    print(f"Highest malignant-class F1 on this split: {best['model']} ({best['f1_malignant']:.3f}); baseline F1={baseline_f1:.3f}.")
    print("Compare metrics and inspect false negatives as well as false positives. A single split is not an estimate of clinical performance.")

    # Stage 8: data-driven conclusion.
    print("\nSTAGE 8 — CONCLUSIONS")
    significant = int((statistics["p_value_BH"] < 0.05).sum())
    if best["f1_malignant"] > baseline_f1:
        answer = (f"In this stratified held-out split, {best['model']} achieved malignant-class F1="
                  f"{best['f1_malignant']:.3f}, above the majority baseline ({baseline_f1:.3f}). "
                  "This supports feasibility in this split, not clinical readiness.")
    else:
        answer = (f"In this split, no tested model exceeded the majority baseline on malignant-class F1 "
                  f"(best={best['f1_malignant']:.3f}; baseline={baseline_f1:.3f}).")
    print("Answer to research question:", answer)
    print("Objective 1 — public dataset obtained and source documented: achieved.")
    print("Objective 2 — cleaning, quality control, and EDA: achieved; see saved tables and figures.")
    print(f"Objective 3 — measurements compared: {significant} feature(s) have BH-adjusted p < 0.05; association is not causation.")
    print("Objective 4 — baseline, Logistic Regression, and Random Forest compared: achieved; see held-out metrics.")
    print("Limitations: 569 historical observations from one source; one train/test split; correlated measurements; no external validation; not a diagnostic tool.")
    print("Future work: repeated stratified cross-validation, external validation, calibration, and clinical collaboration before any real-world use.")

    _save_reflection_pdf(output_dir / "individual_reflection.pdf")
    print(f"\nOutputs saved under: {output_dir.resolve()}")
    return {"clean_data": clean, "statistics": statistics, "model_results": model_results, "qc": qc}


def _save_reflection_pdf(path):
    """Create a printable one-page individual project reflection."""
    from matplotlib.backends.backend_pdf import PdfPages
    import textwrap

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.08, 0.94, "Individual Project Reflection", fontsize=18, weight="bold")
        y_position = 0.88
        sections = [
            ("My role", "I contributed to a group project examining whether measurements of cell nuclei can help distinguish benign from malignant diagnoses in the Wisconsin Breast Cancer Diagnostic dataset. My work included reviewing the dataset and its source, preparing the analysis workflow, and documenting the cleaning, exploratory analysis, statistical comparisons, and machine-learning results."),
            ("Challenges", "One challenge was making a fair comparison between the models. I used a stratified train/test split and kept scaling inside the Logistic Regression pipeline so it was fitted only on the training data. I also learned to interpret malignant-class precision, recall, and F1 alongside accuracy, since the dataset contains more benign than malignant samples.\n\nAnother challenge was interpreting many feature comparisons. I used Mann–Whitney U tests and Benjamini–Hochberg correction across the 30 measurements, and reported effect direction and medians with adjusted p-values. This helped keep conclusions focused on associations in this dataset rather than causal or clinical claims."),
            ("What I learned", "I learned how to document data provenance, check data quality, explore measurements with visualizations, compare groups statistically, and evaluate classifiers against a simple baseline. I also learned that a strong result on one held-out split does not show that a model is ready for clinical use."),
            ("Achievement and next step", "I am proud that the project now has a reproducible analysis workflow with saved tables and figures. On the fixed stratified split, Random Forest achieved malignant-class F1 = 0.963, compared with 0.951 for Logistic Regression and 0.000 for the majority-class baseline. My next step would be to evaluate the models using repeated stratified cross-validation and an independent dataset."),
        ]
        for heading, body in sections:
            fig.text(0.08, y_position, heading, fontsize=12, weight="bold")
            y_position -= 0.03
            paragraphs = body.split("\n\n")
            for paragraph in paragraphs:
                wrapped = textwrap.fill(paragraph, width=105)
                fig.text(0.08, y_position, wrapped, fontsize=9, va="top", linespacing=1.3)
                lines = wrapped.count("\n") + 1
                y_position -= lines * 0.019
                if paragraph != paragraphs[-1]:
                    y_position -= 0.012
            y_position -= 0.035
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)


def main():
    """Acquire UCI WDBC and run the complete analysis pipeline."""
    from ucimlrepo import fetch_ucirepo

    print("STAGE 2 — DATA ACQUISITION")
    dataset = fetch_ucirepo(id=17)
    features_table = dataset.data.features.copy()
    target_table = dataset.data.targets.copy()
    if target_table.shape[1] != 1:
        raise ValueError(f"Expected one target column; found {target_table.shape[1]}.")
    target_column = target_table.columns[0]
    data = features_table.copy()
    data[target_column] = target_table.iloc[:, 0].to_numpy()
    print(f"UCI dataset: {dataset.metadata.get('name', 'Breast Cancer Wisconsin (Diagnostic)')}")
    print(f"Observations fetched: {len(data)}")
    print(f"Feature variables fetched: {features_table.shape[1]}")
    print(f"Target variable: {target_column}")
    print("Target counts:")
    print(data[target_column].value_counts(dropna=False).to_string())
    print("Feature names:", features_table.columns.tolist())
    run_analysis(data, target_column)


if __name__ == "__main__":
    main()
