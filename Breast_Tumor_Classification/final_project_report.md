# Machine Learning-Based Classification of Breast Tumors Using Cell Nucleus Measurements

## Abstract

This project examined whether measurements derived from digitized fine-needle aspirate (FNA) images are associated with benign and malignant breast-mass diagnoses, and compared simple classifiers on the Wisconsin Breast Cancer Diagnostic dataset. The dataset contained 569 observations and 30 numeric features. Quality checks found no duplicate records, missing required values, conversion failures, or non-finite feature values, so all observations were retained. Two-sided Mann–Whitney U tests with Benjamini–Hochberg correction found 27 of 30 features with adjusted *p* < 0.05. On a fixed stratified 80/20 split, Random Forest achieved malignant-class F1 = 0.963, compared with 0.951 for Logistic Regression and 0.000 for the majority-class baseline. These findings support classification feasibility on this dataset and split only; they do not establish clinical performance or utility.

## 1. Introduction

Computerized image analysis can summarize cell-nucleus properties such as size, shape, and contour. The Wisconsin Breast Cancer Diagnostic (WBCD) dataset contains measurements extracted from digitized FNA images of breast masses and diagnosis labels of benign or malignant. This project asks: **Can measurements of cell nuclei obtained from breast tumor samples be used to distinguish malignant tumors from benign tumors?**

The project objectives were to obtain and document a public dataset; check, clean, and explore its measurements; compare measurements between diagnosis groups; and evaluate Logistic Regression and Random Forest against a majority-class baseline. The analysis is an educational exercise and is not a diagnostic tool.

## 2. Dataset and methods

### 2.1 Dataset

The data were fetched from the UCI Machine Learning Repository, dataset ID 17. It contains 569 observations, 30 real-valued measurements, and one diagnosis label: 357 benign (B) and 212 malignant (M). Feature families include radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension. The suffixes identify the mean (`1`), standard error (`2`), or largest/worst value (`3`) for a feature family.

### 2.2 Quality checks and exploratory analysis

The analysis checked duplicate rows, missing values, data types, failed numeric conversions, and non-finite feature values. Exact duplicates were removed if present; records missing required values were excluded if present. Ranges were inspected but not automatically filtered. The pipeline produced a diagnosis-count plot, boxplots for selected measurements, and a feature-correlation heatmap.

### 2.3 Statistical comparisons

For each of the 30 measurements, malignant and benign groups were compared using a two-sided Mann–Whitney U test. Benjamini–Hochberg false-discovery-rate correction was applied across the 30 p-values. The report includes group medians, the malignant-minus-benign median difference, and rank-biserial effect direction.

### 2.4 Classification

The data were split once into 80% training and 20% test data using a stratified split and random seed 42. The models were a majority-class `DummyClassifier`, Logistic Regression, and Random Forest (500 trees, balanced class weights). Standardization for Logistic Regression was fitted within a pipeline on the training data only. Accuracy and malignant-class precision, recall, and F1 were reported, alongside confusion matrices.

## 3. Results

### 3.1 Data quality

All 569 observations and all 30 numeric features were retained. There were no exact duplicates, missing values, feature conversion failures, non-finite feature values, or rows removed during cleaning. The class counts were 357 benign and 212 malignant.

### 3.2 Group comparisons

Twenty-seven of the 30 features had Benjamini–Hochberg adjusted *p* < 0.05. The ten smallest adjusted p-values were associated with `perimeter3`, `radius3`, `area3`, `concave_points3`, `concave_points1`, `perimeter1`, `area1`, `concavity1`, `radius1`, and `area2`. Each of these features had a higher median in the malignant group in this sample. The strongest ranked measurements largely describe nuclear size and contour. These group differences are associations and do not show that a measurement causes malignancy.

### 3.3 Held-out classification

| Model | Accuracy | Malignant precision | Malignant recall | Malignant F1 |
|---|---:|---:|---:|---:|
| Majority-class baseline | 0.632 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.965 | 0.975 | 0.929 | 0.951 |
| Random Forest | 0.974 | 1.000 | 0.929 | 0.963 |

The baseline predicts every test observation as benign, so it has zero malignant recall and F1 despite its 0.632 accuracy. Random Forest had the highest malignant-class F1 on this particular test split. Logistic Regression had the same malignant recall on this split.

## 4. Discussion

In this dataset, several nuclear size and contour measurements differed between the two diagnosis groups, and both trained classifiers performed better than the majority baseline on the held-out split. These results answer the research question for the analyzed dataset in a limited sense: the measurements contained information that helped distinguish the dataset labels in this split. The findings do not establish general performance on new populations or clinical samples.

The results should be interpreted with several limitations in mind. The data contain 569 historical observations from one source, the predictors are correlated, and model evaluation used one train/test split. There was no external validation, calibration analysis, or clinical assessment. A high score on this dataset is not evidence that a model can safely diagnose patients.

## 5. Conclusion and future work

The project completed data acquisition, quality checks, exploratory analysis, group comparisons, and a baseline/model comparison. Twenty-seven features showed adjusted group differences, and Random Forest achieved malignant-class F1 = 0.963 on the fixed stratified test split. Future work should use repeated stratified cross-validation, evaluate calibration, and validate on independent data before drawing broader conclusions. The current classifier is for coursework only and must not be used for diagnosis.

## References

1. Wolberg, W., Mangasarian, O., Street, W., & Street, O. (1993). *Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B.
2. Street, W. N., Wolberg, W. H., & Mangasarian, O. L. (1993). Nuclear feature extraction for breast tumor diagnosis. *Proceedings of SPIE 1905*, 861–870. https://doi.org/10.1117/12.148698.
3. Wolberg, W. H., Street, W. N., & Mangasarian, O. L. (1994). Machine learning techniques to diagnose breast cancer from image-processed nuclear features of fine needle aspirates. *Cancer Letters, 77*(2–3), 163–171. https://doi.org/10.1016/0304-3835(94)90099-X.
