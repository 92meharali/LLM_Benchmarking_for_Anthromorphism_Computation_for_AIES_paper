# LLM Benchmarking for Anthropomorphism Computation (AIES Paper)

## Overview
This repository contains a pipeline for benchmarking Large Language Models (LLMs) based on anthropomorphic characteristics. The notebook processes human annotations to compute normalized anthropomorphism scores (HumT) and composite scores for research purposes, specifically aligned with an AIES paper submission.

## Features
- **Data Reshaping:** Automatically converts wide-format annotated CSV data into a long-format structure for easier analysis.
- **Score Computation:** Computes normalized HumT and composite S scores based on human evaluations.
- **Data Visualization:** Generates comprehensive plots and summary tables for research reporting and analysis.

## Technologies Used
- Pandas (Data Manipulation)
- Seaborn & Matplotlib (Data Visualization)
- NumPy (Numerical Computation)

## How to Use
1. Clone the repository.
2. Ensure you have the `annotated_dataset_wide 2.csv` placed in the `prompt_data/` directory.
3. Install dependencies: `pip install pandas seaborn matplotlib numpy`.
4. Run the notebook to generate the visual reports and summary tables.
