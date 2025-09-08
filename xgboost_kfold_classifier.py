#!/usr/bin/env python3
"""
XGBoost K-Fold Cross-Validation Classifier for Semantic Overfitting Detection
=============================================================================

This script implements the cost-sensitive XGBoost model training with k-fold cross-validation
as described in the research paper for semantic overfitting detection in automated program repair.

Key features:
- Cost-sensitive XGBoost with scale_pos_weight optimization
- Stratified k-fold cross-validation
- Hyperparameter tuning with RandomizedSearchCV
- Comprehensive metrics calculation (PR-AUC, F1, Precision, Recall)
- TF-IDF feature extraction from text data

Authors: Research Paper Implementation
"""

import pandas as pd
import numpy as np
import argparse
import json
from typing import Dict, List, Tuple, Any, Optional

# Core ML libraries
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    roc_auc_score, f1_score, confusion_matrix, precision_score, 
    recall_score, average_precision_score, fbeta_score
)
from scipy.stats import uniform, randint

# XGBoost
import xgboost as xgb
from xgboost import XGBClassifier

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns


class XGBoostKFoldClassifier:
    """
    Cost-sensitive XGBoost classifier with k-fold cross-validation for semantic overfitting detection.
    
    Implements the methodology described in the research paper using:
    - Scale_pos_weight for handling class imbalance
    - Stratified k-fold cross-validation
    - Hyperparameter optimization with RandomizedSearchCV
    - PR-AUC optimization for imbalanced classification
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the XGBoost classifier with configuration parameters.
        
        Args:
            config: Configuration dictionary containing model parameters
        """
        self.config = config
        self.n_splits = config.get('n_splits', 5)
        self.random_state = config.get('random_state', 42)
        self.n_iter = config.get('n_iter', 50)
        
        # Initialize components
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=config.get('max_features', 10000),
            ngram_range=config.get('ngram_range', (1, 2)),
            stop_words='english'
        )
        self.best_model = None
        self.best_params = None
        self.cv_results = {}
        
    def calculate_scale_pos_weight(self, y: pd.Series) -> float:
        """
        Calculate scale_pos_weight for cost-sensitive learning.
        
        Args:
            y: Target labels
            
        Returns:
            Scale positive weight ratio
        """
        neg_count = (y == 0).sum()
        pos_count = (y == 1).sum()
        scale_pos_weight = neg_count / pos_count
        
        print(f"Class distribution - Negative: {neg_count}, Positive: {pos_count}")
        print(f"Calculated scale_pos_weight: {scale_pos_weight:.4f}")
        
        return scale_pos_weight
        
    def prepare_features(self, df: pd.DataFrame, text_columns: List[str]) -> np.ndarray:
        """
        Prepare text features using TF-IDF vectorization.
        
        Args:
            df: Input DataFrame
            text_columns: List of text column names to combine
            
        Returns:
            TF-IDF feature matrix
        """
        # Combine text columns
        df['combined_text'] = df[text_columns].apply(
            lambda row: ' '.join(row.values.astype(str)), axis=1
        )
        
        # Fit and transform TF-IDF
        X_tfidf = self.tfidf_vectorizer.fit_transform(df['combined_text'])
        print(f"TF-IDF feature matrix shape: {X_tfidf.shape}")
        
        return X_tfidf
        
    def get_hyperparameter_space(self) -> Dict[str, Any]:
        """
        Define hyperparameter search space for XGBoost.
        
        Returns:
            Parameter distribution dictionary
        """
        return {
            'n_estimators': randint(50, 300),
            'max_depth': randint(3, 10),
            'learning_rate': uniform(0.01, 0.2),
            'subsample': uniform(0.6, 0.4),
            'colsample_bytree': uniform(0.6, 0.4),
            'gamma': uniform(0, 0.5),
            'min_child_weight': randint(1, 10),
        }
        
    def train_with_kfold_cv(self, X: np.ndarray, y: pd.Series) -> Dict[str, Any]:
        """
        Train XGBoost model using stratified k-fold cross-validation.
        
        Args:
            X: Feature matrix
            y: Target labels
            
        Returns:
            Cross-validation results
        """
        print(f"Starting {self.n_splits}-fold cross-validation...")
        
        # Calculate scale_pos_weight
        scale_pos_weight = self.calculate_scale_pos_weight(y)
        
        # Initialize stratified k-fold
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        
        # Initialize results storage
        fold_results = {
            'auc_scores': [],
            'f1_scores': [],
            'precision_scores': [],
            'recall_scores': [],
            'pr_auc_scores': [],
            'confusion_matrices': []
        }
        
        # Base model configuration
        base_model = XGBClassifier(
            objective='binary:logistic',
            eval_metric='aucpr',
            use_label_encoder=False,
            random_state=self.random_state,
            scale_pos_weight=scale_pos_weight
        )
        
        # Perform cross-validation
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            print(f"Training fold {fold + 1}/{self.n_splits}")
            
            # Split data
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # Train model
            base_model.fit(X_train, y_train)
            
            # Predictions
            y_pred_proba = base_model.predict_proba(X_val)[:, 1]
            y_pred = base_model.predict(X_val)
            
            # Calculate metrics
            auc = roc_auc_score(y_val, y_pred_proba)
            f1 = f1_score(y_val, y_pred)
            precision = precision_score(y_val, y_pred)
            recall = recall_score(y_val, y_pred)
            pr_auc = average_precision_score(y_val, y_pred_proba)
            cm = confusion_matrix(y_val, y_pred)
            
            # Store results
            fold_results['auc_scores'].append(auc)
            fold_results['f1_scores'].append(f1)
            fold_results['precision_scores'].append(precision)
            fold_results['recall_scores'].append(recall)
            fold_results['pr_auc_scores'].append(pr_auc)
            fold_results['confusion_matrices'].append(cm)
            
            print(f"  Fold {fold + 1} - AUC: {auc:.4f}, F1: {f1:.4f}, PR-AUC: {pr_auc:.4f}")
        
        # Calculate averages
        avg_results = {
            'avg_auc': np.mean(fold_results['auc_scores']),
            'avg_f1': np.mean(fold_results['f1_scores']),
            'avg_precision': np.mean(fold_results['precision_scores']),
            'avg_recall': np.mean(fold_results['recall_scores']),
            'avg_pr_auc': np.mean(fold_results['pr_auc_scores']),
            'std_auc': np.std(fold_results['auc_scores']),
            'std_f1': np.std(fold_results['f1_scores']),
            'std_pr_auc': np.std(fold_results['pr_auc_scores'])
        }
        
        print("\n" + "="*50)
        print("CROSS-VALIDATION RESULTS")
        print("="*50)
        print(f"Average AUC: {avg_results['avg_auc']:.4f} ± {avg_results['std_auc']:.4f}")
        print(f"Average F1: {avg_results['avg_f1']:.4f} ± {avg_results['std_f1']:.4f}")
        print(f"Average Precision: {avg_results['avg_precision']:.4f}")
        print(f"Average Recall: {avg_results['avg_recall']:.4f}")
        print(f"Average PR-AUC: {avg_results['avg_pr_auc']:.4f} ± {avg_results['std_pr_auc']:.4f}")
        
        # Store results
        self.cv_results = {**fold_results, **avg_results}
        
        return self.cv_results
        
    def hyperparameter_tuning(self, X: np.ndarray, y: pd.Series) -> Tuple[XGBClassifier, Dict[str, Any], float]:
        """
        Perform hyperparameter tuning using RandomizedSearchCV.
        
        Args:
            X: Feature matrix
            y: Target labels
            
        Returns:
            Tuple of (best_model, best_params, best_score)
        """
        print(f"Starting hyperparameter tuning with {self.n_iter} iterations...")
        
        # Calculate scale_pos_weight
        scale_pos_weight = self.calculate_scale_pos_weight(y)
        
        # Base model
        base_model = XGBClassifier(
            objective='binary:logistic',
            eval_metric='aucpr',
            use_label_encoder=False,
            random_state=self.random_state,
            scale_pos_weight=scale_pos_weight
        )
        
        # Parameter space
        param_dist = self.get_hyperparameter_space()
        
        # Randomized search
        search = RandomizedSearchCV(
            base_model,
            param_dist,
            n_iter=self.n_iter,
            cv=StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state),
            scoring='average_precision',  # PR-AUC
            n_jobs=-1,
            verbose=1,
            random_state=self.random_state
        )
        
        # Fit and get results
        search.fit(X, y)
        
        print(f"\nBest parameters: {search.best_params_}")
        print(f"Best CV score (PR-AUC): {search.best_score_:.4f}")
        
        # Store best model and parameters
        self.best_model = search.best_estimator_
        self.best_params = search.best_params_
        
        return self.best_model, self.best_params, search.best_score_
        
    def evaluate_model(self, X_test: np.ndarray, y_test: pd.Series, model: Optional[XGBClassifier] = None) -> Dict[str, Any]:
        """
        Evaluate model on test data.
        
        Args:
            X_test: Test feature matrix
            y_test: Test labels
            model: Model to evaluate (uses best_model if None)
            
        Returns:
            Evaluation metrics dictionary
        """
        if model is None:
            model = self.best_model
            
        if model is None:
            raise ValueError("No trained model available. Train model first.")
            
        # Predictions
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        metrics = {
            'auc': roc_auc_score(y_test, y_pred_proba),
            'f1': f1_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'pr_auc': average_precision_score(y_test, y_pred_proba),
            'f05': fbeta_score(y_test, y_pred, beta=0.5),
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        
        print("\n" + "="*40)
        print("TEST SET EVALUATION")
        print("="*40)
        print(f"AUC: {metrics['auc']:.4f}")
        print(f"F1 Score: {metrics['f1']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"PR-AUC: {metrics['pr_auc']:.4f}")
        print(f"F0.5 Score: {metrics['f05']:.4f}")
        print(f"\nConfusion Matrix:")
        print(metrics['confusion_matrix'])
        
        return metrics
        
    def transform_new_data(self, df: pd.DataFrame, text_columns: List[str]) -> np.ndarray:
        """
        Transform new data using fitted TF-IDF vectorizer.
        
        Args:
            df: Input DataFrame
            text_columns: List of text column names to combine
            
        Returns:
            Transformed feature matrix
        """
        # Combine text columns
        df['combined_text'] = df[text_columns].apply(
            lambda row: ' '.join(row.values.astype(str)), axis=1
        )
        
        # Transform using fitted vectorizer
        X_tfidf = self.tfidf_vectorizer.transform(df['combined_text'])
        print(f"Transformed feature matrix shape: {X_tfidf.shape}")
        
        return X_tfidf
        
    def predict(self, X: np.ndarray, return_proba: bool = False) -> np.ndarray:
        """
        Make predictions on new data.
        
        Args:
            X: Feature matrix
            return_proba: Whether to return probabilities
            
        Returns:
            Predictions or prediction probabilities
        """
        if self.best_model is None:
            raise ValueError("No trained model available. Train model first.")
            
        if return_proba:
            return self.best_model.predict_proba(X)[:, 1]
        else:
            return self.best_model.predict(X)
            
    def plot_results(self, output_dir: str = "plots"):
        """
        Generate visualizations for the results.
        
        Args:
            output_dir: Directory to save plots
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        if not self.cv_results:
            print("No cross-validation results to plot. Train model first.")
            return
            
        # Set style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Plot cross-validation metrics
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # AUC scores
        axes[0, 0].bar(range(1, self.n_splits + 1), self.cv_results['auc_scores'])
        axes[0, 0].set_title('AUC Scores by Fold')
        axes[0, 0].set_xlabel('Fold')
        axes[0, 0].set_ylabel('AUC')
        axes[0, 0].axhline(self.cv_results['avg_auc'], color='red', linestyle='--', label='Average')
        axes[0, 0].legend()
        
        # F1 scores
        axes[0, 1].bar(range(1, self.n_splits + 1), self.cv_results['f1_scores'])
        axes[0, 1].set_title('F1 Scores by Fold')
        axes[0, 1].set_xlabel('Fold')
        axes[0, 1].set_ylabel('F1 Score')
        axes[0, 1].axhline(self.cv_results['avg_f1'], color='red', linestyle='--', label='Average')
        axes[0, 1].legend()
        
        # PR-AUC scores
        axes[1, 0].bar(range(1, self.n_splits + 1), self.cv_results['pr_auc_scores'])
        axes[1, 0].set_title('PR-AUC Scores by Fold')
        axes[1, 0].set_xlabel('Fold')
        axes[1, 0].set_ylabel('PR-AUC')
        axes[1, 0].axhline(self.cv_results['avg_pr_auc'], color='red', linestyle='--', label='Average')
        axes[1, 0].legend()
        
        # Precision vs Recall
        axes[1, 1].scatter(self.cv_results['recall_scores'], self.cv_results['precision_scores'])
        axes[1, 1].set_title('Precision vs Recall by Fold')
        axes[1, 1].set_xlabel('Recall')
        axes[1, 1].set_ylabel('Precision')
        for i, (r, p) in enumerate(zip(self.cv_results['recall_scores'], self.cv_results['precision_scores'])):
            axes[1, 1].annotate(f'F{i+1}', (r, p), xytext=(5, 5), textcoords='offset points')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/xgboost_cv_metrics.png", dpi=300, bbox_inches='tight')
        plt.show()
        
    def save_results(self, output_path: str):
        """
        Save model results and parameters to JSON file.
        
        Args:
            output_path: Path to save results
        """
        results = {
            'cv_results': {
                k: v for k, v in self.cv_results.items() 
                if k not in ['confusion_matrices']  # Exclude non-serializable items
            },
            'best_params': self.best_params,
            'model_config': self.config
        }
        
        # Convert numpy types to Python types for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        
        # Apply conversion recursively
        def clean_dict(d):
            if isinstance(d, dict):
                return {k: clean_dict(v) for k, v in d.items()}
            elif isinstance(d, list):
                return [clean_dict(v) for v in d]
            else:
                return convert_numpy(d)
        
        results = clean_dict(results)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Results saved to {output_path}")


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from JSON file."""
    with open(config_path, 'r') as f:
        return json.load(f)


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='XGBoost K-Fold Cross-Validation for Semantic Overfitting Detection')
    parser.add_argument('--config', type=str, required=True, help='Path to configuration file')
    parser.add_argument('--input', type=str, required=True, help='Path to input CSV file')
    parser.add_argument('--text-columns', type=str, nargs='+', required=True, 
                       help='Names of text columns to combine as features')
    parser.add_argument('--label-column', type=str, required=True, help='Name of label column')
    parser.add_argument('--output-dir', type=str, default='xgboost_results', help='Output directory')
    parser.add_argument('--tune-hyperparameters', action='store_true', help='Perform hyperparameter tuning')
    parser.add_argument('--test-split', type=float, default=0.2, help='Test split ratio')
    
    args = parser.parse_args()
    
    # Create output directory
    import os
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load configuration
    config = load_config(args.config)
    
    # Initialize classifier
    classifier = XGBoostKFoldClassifier(config)
    
    # Load data
    print(f"Loading data from {args.input}")
    df = pd.read_csv(args.input)
    
    # Validate columns
    missing_cols = [col for col in args.text_columns + [args.label_column] if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")
    
    # Prepare features and labels
    print("Preparing features...")
    X = classifier.prepare_features(df, args.text_columns)
    y = df[args.label_column]
    
    # Split data if test split is specified
    if args.test_split > 0:
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=args.test_split, stratify=y, random_state=config.get('random_state', 42)
        )
        print(f"Train set: {X_train.shape[0]} samples, Test set: {X_test.shape[0]} samples")
    else:
        X_train, y_train = X, y
        X_test, y_test = None, None
    
    # Perform cross-validation
    print("\nPerforming cross-validation...")
    cv_results = classifier.train_with_kfold_cv(X_train, y_train)
    
    # Hyperparameter tuning if requested
    if args.tune_hyperparameters:
        print("\nPerforming hyperparameter tuning...")
        best_model, best_params, best_score = classifier.hyperparameter_tuning(X_train, y_train)
        
        # Evaluate tuned model if test set available
        if X_test is not None:
            print("\nEvaluating tuned model on test set...")
            test_metrics = classifier.evaluate_model(X_test, y_test)
    
    # Generate plots
    print("\nGenerating visualizations...")
    classifier.plot_results(args.output_dir)
    
    # Save results
    results_path = os.path.join(args.output_dir, 'xgboost_results.json')
    classifier.save_results(results_path)
    
    print(f"\nAnalysis complete! Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
