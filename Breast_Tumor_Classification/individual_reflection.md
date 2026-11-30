# Individual Project Reflection

## My role

I contributed to a group project examining whether measurements of cell nuclei can help distinguish benign from malignant diagnoses in the Wisconsin Breast Cancer Diagnostic dataset. My work included reviewing the dataset and its source, preparing the analysis workflow, and documenting the cleaning, exploratory analysis, statistical comparisons, and machine-learning results.

## Challenges

One challenge was making a fair comparison between the models. I used a stratified train/test split and kept scaling inside the Logistic Regression pipeline so it was fitted only on the training data. I also learned to interpret the malignant-class precision, recall, and F1 alongside accuracy, since the dataset contains more benign than malignant samples.

Another challenge was interpreting many feature comparisons. I used Mann–Whitney U tests and Benjamini–Hochberg correction across the 30 measurements, and reported effect direction and medians with the adjusted p-values. This helped keep the conclusions focused on associations in this dataset rather than causal or clinical claims.

## What I learned

I learned how to document data provenance, check data quality, explore measurements with visualizations, compare groups statistically, and evaluate classifiers against a simple baseline. I also learned that a strong result on one held-out split does not show that a model is ready for clinical use.

## Achievement and next step

I am proud that the project now has a reproducible analysis workflow with saved tables and figures. On the fixed stratified split, the Random Forest achieved a malignant-class F1 of 0.963, compared with 0.951 for Logistic Regression and 0.000 for the majority-class baseline. My next step would be to evaluate the models using repeated stratified cross-validation and an independent dataset.
