# Machine Learning-Based Classification of Breast Tumors Using Cell Nucleus Measurements

This project studies whether cell-nucleus measurements from breast-mass fine-needle aspirate images can distinguish benign from malignant diagnoses.

## Approval status

**Stage 1 question and objectives have been approved by the lecturer.** The approval was confirmed by the student; record the formal date or any requested wording changes in the notebook when available.

## Dataset source

The planned dataset is the UCI Machine Learning Repository's [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) dataset (WDBC). UCI describes 569 observations and 30 real-valued features computed from digitized fine-needle aspirate images. Dataset citation: Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B. UCI lists the license as CC BY 4.0.

The source was verified against the UCI record. The analysis code fetches the data at run time and computes all reported results from that fetched copy.

## Project contents

- `notebooks/breast_tumor_classification.ipynb` — Colab notebook organized into the eight project stages.
- `src/breast_tumor_analysis.py` — standalone analysis source for Stages 3–8; it also fetches WDBC when run directly.
- `final_project_report.md` — written report with methods and computed findings.
- `outputs/` — computed result tables, cleaned data, one-page reflection PDF, and figures.
- `individual_reflection.md` — completed individual reflection in editable form.
- `presentation_outline.md` — group presentation outline.
- `requirements.txt` — Python package requirements for the eventual project.

## Planned workflow

Install packages with `pip install -r requirements.txt`. Run the full analysis from this folder with `python src/breast_tumor_analysis.py`. To run the notebook in Colab, make the complete project folder available in the session (for example, clone the GitHub repository after it is published), then set the working directory to `Breast_Tumor_Classification` and run all cells from the top. The notebook reuses the Stage 2 data and calls the same analysis source. All statistics and model results are generated from the fetched dataset; no results are assumed in advance. The classifier is an educational research exercise and is not a diagnostic tool.

## References

- Street, W. N., Wolberg, W. H., & Mangasarian, O. L. (1993). Nuclear feature extraction for breast tumor diagnosis. *Proceedings of SPIE 1905*, 861–870. https://doi.org/10.1117/12.148698.
- Wolberg, W. H., Street, W. N., & Mangasarian, O. L. (1994). Machine learning techniques to diagnose breast cancer from image-processed nuclear features of fine needle aspirates. *Cancer Letters, 77*(2–3), 163–171. https://doi.org/10.1016/0304-3835(94)90099-X.
