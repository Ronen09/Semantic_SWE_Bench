# Semantic Overfitting Detection in Automated Program Repair

This repository implements the methodology described in the research paper [Semantic Overfitting in Automated Program Repair: Detection and Analysis Using Intent Similarity](report/ResearchReport.pdf).

## Overview

This repository provides two main implementations:

### 1. Complete Pipeline (`semantic_overfitting_detection.py`)
Full end-to-end pipeline for semantic overfitting detection:
- **Intent Extraction**: Uses DeepSeek API to extract semantic intents from problem statements and patches
- **Similarity Computation**: Leverages CodeT5 embeddings to compute cosine similarities
- **Classification**: Applies machine learning models to detect semantic overfitting
- **Statistical Analysis**: Validates results using statistical methods

### 2. XGBoost K-Fold Classifier (`xgboost_kfold_classifier.py`)
Focused implementation of the cost-sensitive XGBoost model with k-fold cross-validation:
- **Cost-sensitive learning** using `scale_pos_weight` for handling class imbalance
- **Stratified 5-fold cross-validation** for robust model evaluation
- **Hyperparameter optimization** with RandomizedSearchCV (50 iterations)
- **PR-AUC optimization** as primary metric for imbalanced classification

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd semantic-overfitting-detection
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Configure the API key:
   - Copy `config.json` and update the `deepseek_api_key` field with your actual API key
   - Optionally modify other configuration parameters

## Usage

### 1. Complete Pipeline

**Basic Usage:**
```bash
python semantic_overfitting_detection.py \
    --config config.json \
    --input data.csv \
    --output results.csv
```

**Command Line Arguments:**
- `--config`: Path to configuration JSON file
- `--input`: Path to input CSV file containing patch data
- `--output`: Path to save processed results (default: results.csv)
- `--plots-dir`: Directory to save visualization plots (default: plots/)
- `--threshold`: Optional threshold for classification (auto-determined if not provided)

### 2. XGBoost K-Fold Classifier

**Basic Cross-Validation:**
```bash
python xgboost_kfold_classifier.py \
    --config xgboost_config.json \
    --input data.csv \
    --text-columns problem_statement_intent patch_intent \
    --label-column label_numeric \
    --output-dir results/
```

**With Hyperparameter Tuning:**
```bash
python xgboost_kfold_classifier.py \
    --config xgboost_config.json \
    --input data.csv \
    --text-columns problem_statement_intent patch_intent \
    --label-column label_numeric \
    --tune-hyperparameters \
    --test-split 0.2 \
    --output-dir results/
```

## Input Data Formats

### 1. Complete Pipeline Input
The input CSV file must contain the following columns:
- `problem_statement`: Description of the bug/issue
- `model_patch`: LLM-generated patch content
- `human_patch`: Human-authored patch content

Example CSV structure:
```csv
problem_statement,model_patch,human_patch
"Fix IndexError in function...","+++ modified_file.py\n@@ -10,3 +10,3 @@\n- old_code\n+ new_code","diff --git a/file.py..."
```

### 2. XGBoost Classifier Input
The input CSV must contain:
- **Text columns**: Intent columns to combine as features (e.g., `problem_statement_intent`, `patch_intent`)
- **Label column**: Binary classification labels (0 = Overfitting, 1 = Correct)

Example:
```csv
problem_statement_intent,patch_intent,label_numeric
"Fix IndexError by adding bounds checking","Add validation before array access",1
"Handle null pointer exception","Return early if null",1
"Optimize performance issue","Use more efficient algorithm",0
```

## Output

### 1. Complete Pipeline Output
- **results.csv**: Processed dataset with intent extractions, similarities, and classifications
- **analysis_summary.json**: Summary statistics and analysis results
- **plots/**: Directory containing visualization plots:
  - `similarity_difference_distribution.png`: Distribution of similarity differences
  - `bug_type_distribution.png`: Distribution of bug types
  - `classification_distribution.png`: Pie chart of classification results

### 2. XGBoost Classifier Output
- **Console Output**: Cross-validation metrics, hyperparameter tuning progress, test evaluation
- **Results Directory**:
  - `xgboost_results.json`: Complete results and configuration
  - `xgboost_cv_metrics.png`: Visualization of CV performance across folds
- **Key Metrics**: PR-AUC, ROC-AUC, F1, Precision, Recall, F0.5 Score, Confusion matrices

## Key Features

### Complete Pipeline Features
- **Intent Extraction**: Extracts semantic intents from problem statements and patches using DeepSeek LLM
- **Bug Classification**: Classifies bugs into 9 predefined categories (ERROR_HANDLING, LOGIC_ERROR, etc.)
- **Similarity Analysis**: Generates CodeT5 embeddings and computes cosine similarities
- **Threshold Optimization**: Automatically determines optimal classification threshold using Gaussian Mixture Model
- **Statistical Validation**: Performs chi-squared tests and provides confidence intervals

### XGBoost Classifier Features
- **Cost-Sensitive Learning**: Uses `scale_pos_weight` for handling class imbalance (90%-10% distribution)
- **Robust Cross-Validation**: Stratified 5-fold CV maintaining class distributions
- **Hyperparameter Optimization**: RandomizedSearchCV with 50 iterations across parameter space
- **PR-AUC Optimization**: Uses PR-AUC as primary metric for imbalanced classification
- **TF-IDF Feature Engineering**: Combines text columns into effective features

## Configuration Options

### 1. Complete Pipeline Configuration (`config.json`)
```json
{
  "deepseek_api_key": "your-api-key",
  "deepseek_base_url": "https://api.deepseek.com",
  "deepseek_model": "deepseek-coder",
  "embedding_model": "Salesforce/codet5-base",
  "max_length": 512,
  "temperature": 0,
  "max_chars": 4000
}
```

### 2. XGBoost Configuration (`xgboost_config.json`)
```json
{
  "n_splits": 5,
  "random_state": 42,
  "n_iter": 50,
  "max_features": 10000,
  "ngram_range": [1, 2],
  "tfidf_params": {
    "stop_words": "english",
    "min_df": 2,
    "max_df": 0.95
  }
}
```

## Research Context

The [revised report](report/ResearchReport.pdf) examines 876 patches that passed SWE-bench Verified evaluation. The intent similarity rule flagged 88 (10.05%) for review. A flag indicates possible semantic divergence. It does not establish that a patch is defective.

Flag rates varied by bug type. The revised patch-level test gives χ²(8) = 16.423 and a Monte Carlo p-value of 0.0438. Patches may share an issue, so this association is exploratory. The reported XGBoost test accuracy (79.8%) and balanced accuracy (96.63%) require verification against the original evaluation splits and class definitions.

To rebuild the [LaTeX report](report/ResearchReport.tex) with Tectonic and reproduce the bug-type calculation with Python's standard library, run the following from the repository root.

```sh
cd report
tectonic --untrusted ResearchReport.tex
python3 check_bug_types.py
```

## Requirements

- Python 3.7+
- CUDA-compatible GPU (recommended for faster processing)
- DeepSeek API key for intent extraction
- Sufficient memory for CodeT5 model loading

## Notes

- The script automatically handles model loading and GPU usage if available
- Progress bars are displayed for long-running operations
- All intermediate results are cached to prevent recomputation
- The implementation maintains compatibility with the original research methodology

## Citation

If you use this code in your research, please cite the original paper:

```
[Paper citation to be added]
```
