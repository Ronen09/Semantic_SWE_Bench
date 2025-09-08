#!/usr/bin/env python3
"""
Semantic Overfitting Detection in Automated Program Repair
=========================================================

This script implements the methodology described in:
"Semantic Overfitting in Automated Program Repair: Detection and Analysis Using Intent Similarity"

The script performs:
1. Intent extraction from problem statements and patches using LLMs
2. Similarity computation using CodeT5 embeddings
3. Semantic overfitting detection using machine learning
4. Statistical validation using Prediction Powered Inference

Authors: Research Paper Implementation
"""

import os
import json
import argparse
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from typing import List, Tuple, Dict, Any, Optional

# ML and NLP libraries
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
from transformers import (
    AutoTokenizer, AutoModel, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, DataCollatorWithPadding
)
from datasets import Dataset as HFDataset
import evaluate

# API client
from openai import OpenAI

# Statistical analysis
from scipy.stats import chi2_contingency
from sklearn.mixture import GaussianMixture


class SemanticOverfittingDetector:
    """
    Main class for detecting semantic overfitting in automated program repair patches.
    
    Implements the intent-based similarity framework described in the research paper.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the detector with configuration parameters.
        
        Args:
            config: Configuration dictionary containing API keys, model names, etc.
        """
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize models
        self._initialize_models()
        
        # Initialize API client
        self._initialize_api_client()
        
        # Initialize preprocessing components
        self.encoder = None
        
    def _initialize_models(self):
        """Initialize CodeT5 model and tokenizer for embeddings."""
        model_name = self.config.get('embedding_model', 'Salesforce/codet5-base')
        print(f"Loading CodeT5 model: {model_name}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.embedding_model = AutoModel.from_pretrained(model_name)
        self.embedding_model.to(self.device)
        self.embedding_model.eval()
        
        print("CodeT5 model loaded successfully")
        
    def _initialize_api_client(self):
        """Initialize DeepSeek API client for intent extraction."""
        api_key = self.config.get('deepseek_api_key')
        if not api_key:
            raise RuntimeError("DeepSeek API key not provided in config")
            
        base_url = self.config.get('deepseek_base_url', 'https://api.deepseek.com')
        self.api_client = OpenAI(api_key=api_key, base_url=base_url)
        
    def clean_patch(self, patch_text: str) -> str:
        """
        Clean patch text by removing non-essential elements like file creation.
        
        Args:
            patch_text: Raw patch content
            
        Returns:
            Cleaned patch content focusing on actual code changes
        """
        if not isinstance(patch_text, str) or not patch_text.strip():
            return ""
            
        lines = patch_text.split('\n')
        cleaned_lines = []
        skip_file = False
        
        for line in lines:
            # Skip new file creation (common in LLM patches but not in human patches)
            if line.startswith('diff --git') and '/dev/null' in line:
                skip_file = True
                continue
            elif line.startswith('diff --git'):
                skip_file = False
                
            if not skip_file:
                cleaned_lines.append(line)
                
        return '\n'.join(cleaned_lines)
        
    def get_single_embedding(self, text: str) -> np.ndarray:
        """
        Generate CodeT5 embeddings for a single text input.
        
        Args:
            text: Input text to embed
            
        Returns:
            Embedding vector as numpy array
        """
        if not isinstance(text, str) or not text.strip():
            # Return zero vector for empty inputs
            return np.zeros(self.embedding_model.config.hidden_size)
            
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.embedding_model(**inputs)
            # Use mean pooling of last hidden states
            embeddings = outputs.last_hidden_state.mean(dim=1).squeeze()
            
        return embeddings.cpu().numpy()
        
    def compute_cosine_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Cosine similarity score
        """
        if embedding1.size == 0 or embedding2.size == 0:
            return 0.0
            
        dot_product = np.dot(embedding1, embedding2)
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
            
        return dot_product / (norm1 * norm2)
        
    def extract_intent_with_llm(self, text: str) -> str:
        """
        Extract behavioral intent from code patch using DeepSeek API.
        
        Args:
            text: Patch text to analyze
            
        Returns:
            Extracted intent description
        """
        if not isinstance(text, str) or not text.strip():
            return "No text provided."
            
        system_prompt = "You are a senior code reviewer. Summarize the behavioral intent of a code patch."
        
        user_template = """Code patch (truncated to {n} chars):
---
{patch}
---
Instructions:
- In 1–2 plain-English sentences, state what the code now does or changes in behavior.
- Avoid file paths and low-level diffs; describe the effect.
- If unclear, say 'uncertain'.
Return strict JSON: {{"patch_intent": "..."}}"""
        
        def strip_to_json(s: str) -> Dict[str, str]:
            s = s.strip()
            if s.startswith("```"):
                lines = s.splitlines()
                if len(lines) >= 3:
                    s = "\n".join(lines[1:-1])
            return json.loads(s)
            
        try:
            max_chars = 4000
            patch = text[:max_chars] if len(text) > max_chars else text
            
            response = self.api_client.chat.completions.create(
                model=self.config.get('deepseek_model', 'deepseek-coder'),
                temperature=0,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_template.format(n=max_chars, patch=patch)}
                ]
            )
            
            raw = response.choices[0].message.content or ""
            result = strip_to_json(raw)
            return result.get("patch_intent", "Error extracting intent")
            
        except Exception as e:
            print(f"Error during LLM intent extraction: {e}")
            return f"Error extracting intent: {e}"
            
    def extract_problem_statement_intent_llm(self, problem_statement: str) -> Tuple[str, str]:
        """
        Extract bug type and intent from problem statement using DeepSeek API.
        
        Args:
            problem_statement: Problem description text
            
        Returns:
            Tuple of (bug_type, intent)
        """
        if not isinstance(problem_statement, str) or not problem_statement.strip():
            return "No problem statement provided.", "No intent extracted."
            
        system_prompt = "You are a software engineering expert analyzing bug reports. Extract the core bug type and intent in a concise format."
        
        user_template = """**Bug Types:**
- ERROR_HANDLING: Crashes, exceptions, unhandled errors
- LOGIC_ERROR: Wrong output, incorrect calculations, faulty conditions
- BOUNDARY_CONDITION: Edge cases, null/empty inputs, overflow/underflow
- PERFORMANCE: Slow execution, memory issues, inefficiency
- FORMAT_PARSING: String formatting, serialization, data conversion
- API_MISUSE: Incorrect parameter handling, missing validation
- CONCURRENCY: Race conditions, thread safety issues
- COMPATIBILITY: Version conflicts, platform differences
- DATA_INTEGRITY: Corruption, inconsistent state, validation failures

**Output Format:**
Bug Type: [SINGLE_TYPE]
Intent: [1-2 sentences describing what needs to be fixed and the expected correct behavior]

Now analyze this problem statement and provide only the bug type and 1-2 sentence intent.:

{problem_statement}
"""
        
        try:
            response = self.api_client.chat.completions.create(
                model=self.config.get('deepseek_model', 'deepseek-coder'),
                temperature=0,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_template.format(problem_statement=problem_statement)}
                ]
            )
            
            raw_output = response.choices[0].message.content or ""
            
            # Parse the output
            bug_type = "Unknown"
            intent = "No intent extracted."
            lines = raw_output.strip().split('\n')
            
            for line in lines:
                if line.startswith("Bug Type:"):
                    bug_type = line.replace("Bug Type:", "").strip()
                elif line.startswith("Intent:"):
                    intent = line.replace("Intent:", "").strip()
                    
            return bug_type, intent
            
        except Exception as e:
            print(f"Error during problem statement intent extraction: {e}")
            return f"Error: {e}", f"Error: {e}"
            
    def find_optimal_threshold(self, similarity_diffs: np.ndarray) -> float:
        """
        Find optimal threshold for semantic overfitting classification using Gaussian Mixture Model.
        
        This method implements the GMM approach described in the research paper to find the
        optimal threshold that separates correct patches from overfitting patches based on
        the distribution of similarity differences.
        
        Args:
            similarity_diffs: Array of similarity differences
            
        Returns:
            Optimal threshold value
        """
        # Only consider positive differences (where human patches are more similar to problem statement)
        positive_diffs = similarity_diffs[similarity_diffs > 0]
        
        if len(positive_diffs) == 0:
            print("Warning: No positive similarity differences found. Using default threshold.")
            return 0.035
        
        if len(positive_diffs) < 10:
            print("Warning: Too few positive differences for reliable GMM fitting. Using default threshold.")
            return 0.035
            
        print(f"Fitting GMM on {len(positive_diffs)} positive similarity differences...")
        
        # Reshape for sklearn (needs 2D array)
        X = positive_diffs.reshape(-1, 1)
        
        # Try different numbers of components and select best using information criteria
        best_aic = np.inf
        best_bic = np.inf
        best_threshold = 0.035
        best_n_components = 2
        
        # Test 1 to 4 components
        for n_components in range(1, 5):
            try:
                gmm = GaussianMixture(
                    n_components=n_components,
                    random_state=42,
                    max_iter=100,
                    tol=1e-3
                )
                gmm.fit(X)
                
                aic = gmm.aic(X)
                bic = gmm.bic(X)
                
                print(f"  {n_components} components: AIC={aic:.2f}, BIC={bic:.2f}")
                
                # Use BIC for model selection (penalizes complexity more)
                if bic < best_bic:
                    best_bic = bic
                    best_aic = aic
                    best_n_components = n_components
                    
                    if n_components >= 2:
                        # Find optimal threshold between components
                        threshold = self._find_gmm_threshold(gmm, positive_diffs)
                        if threshold is not None:
                            best_threshold = threshold
                            
            except Exception as e:
                print(f"  Warning: Failed to fit {n_components} components: {e}")
                continue
        
        print(f"Selected {best_n_components} components (BIC={best_bic:.2f})")
        print(f"Optimal threshold: {best_threshold:.3f}")
        
        return best_threshold
    
    def _find_gmm_threshold(self, gmm: GaussianMixture, positive_diffs: np.ndarray) -> Optional[float]:
        """
        Find the optimal threshold between GMM components.
        
        Args:
            gmm: Fitted Gaussian Mixture Model
            positive_diffs: Array of positive similarity differences
            
        Returns:
            Optimal threshold value or None if can't determine
        """
        try:
            # Get the means and weights of components
            means = gmm.means_.flatten()
            weights = gmm.weights_
            covariances = gmm.covariances_.flatten()
            
            if len(means) < 2:
                return None
                
            # Sort components by mean
            sorted_indices = np.argsort(means)
            sorted_means = means[sorted_indices]
            sorted_weights = weights[sorted_indices]
            sorted_covariances = covariances[sorted_indices]
            
            # Find the optimal separation point between the first two components
            # This represents the boundary between "correct" and "overfitting" patches
            if len(sorted_means) >= 2:
                # Use the point where the two distributions intersect
                # For simplicity, use the midpoint between the two closest means
                mean1, mean2 = sorted_means[0], sorted_means[1]
                std1 = np.sqrt(sorted_covariances[0])
                std2 = np.sqrt(sorted_covariances[1])
                weight1, weight2 = sorted_weights[0], sorted_weights[1]
                
                # Find intersection point of two Gaussians (approximate)
                # Use weighted average biased toward the smaller mean (more conservative threshold)
                threshold = (mean1 + mean2) / 2
                
                # Adjust based on weights - if one component is much larger, shift threshold
                if weight1 > 0.7:  # First component dominates
                    threshold = mean1 + 2 * std1  # More conservative
                elif weight2 > 0.7:  # Second component dominates
                    threshold = mean2 - 2 * std2  # More liberal
                
                # Ensure threshold is within reasonable bounds
                min_val, max_val = positive_diffs.min(), positive_diffs.max()
                threshold = np.clip(threshold, min_val + 0.001, max_val - 0.001)
                
                return float(threshold)
                
        except Exception as e:
            print(f"Warning: Could not determine GMM threshold: {e}")
            
        return None
        
    def process_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Process dataset to extract intents and compute similarities.
        
        Args:
            df: DataFrame with columns ['problem_statement', 'model_patch', 'human_patch']
            
        Returns:
            Processed DataFrame with intent and similarity columns
        """
        print("Processing dataset...")
        
        # Clean model patches
        print("Cleaning model patches...")
        df['model_patch_filtered'] = df['model_patch'].apply(self.clean_patch)
        
        # Extract problem statement intents and bug types
        print("Extracting problem statement intents...")
        tqdm.pandas(desc="Problem statements")
        df[['problem_statement_bug_type', 'problem_statement_intent']] = df['problem_statement'].progress_apply(
            lambda x: pd.Series(self.extract_problem_statement_intent_llm(x))
        )
        
        # Extract model patch intents
        print("Extracting model patch intents...")
        tqdm.pandas(desc="Model patches")
        df['model_patch_intent'] = df['model_patch_filtered'].progress_apply(self.extract_intent_with_llm)
        
        # Extract human patch intents
        print("Extracting human patch intents...")
        tqdm.pandas(desc="Human patches")
        df['human_patch_intent'] = df['human_patch'].progress_apply(self.extract_intent_with_llm)
        
        # Generate embeddings
        print("Generating embeddings...")
        tqdm.pandas(desc="Problem statement embeddings")
        df['problem_statement_intent_embeddings'] = df['problem_statement_intent'].progress_apply(self.get_single_embedding)
        
        tqdm.pandas(desc="Model patch embeddings")
        df['model_patch_intent_embeddings'] = df['model_patch_intent'].progress_apply(self.get_single_embedding)
        
        tqdm.pandas(desc="Human patch embeddings")
        df['human_patch_intent_embeddings'] = df['human_patch_intent'].progress_apply(self.get_single_embedding)
        
        # Compute similarities
        print("Computing similarities...")
        df['model_problem_statement_intent_similarity'] = df.apply(
            lambda row: self.compute_cosine_similarity(
                row['problem_statement_intent_embeddings'], 
                row['model_patch_intent_embeddings']
            ), axis=1
        )
        
        df['human_problem_statement_intent_similarity'] = df.apply(
            lambda row: self.compute_cosine_similarity(
                row['problem_statement_intent_embeddings'], 
                row['human_patch_intent_embeddings']
            ), axis=1
        )
        
        # Calculate similarity difference
        df['human_model_intent_similarity_difference'] = (
            df['human_problem_statement_intent_similarity'] - 
            df['model_problem_statement_intent_similarity']
        )
        
        return df
        
    def generate_labels(self, df: pd.DataFrame, threshold: Optional[float] = None) -> pd.DataFrame:
        """
        Generate semantic overfitting labels based on similarity differences.
        
        Args:
            df: Processed DataFrame with similarity columns
            threshold: Classification threshold (auto-determined if None)
            
        Returns:
            DataFrame with added classification labels
        """
        similarity_diffs = df['human_model_intent_similarity_difference'].values
        
        if threshold is None:
            threshold = self.find_optimal_threshold(similarity_diffs)
            print(f"Auto-determined threshold: {threshold:.3f}")
        else:
            print(f"Using provided threshold: {threshold:.3f}")
            
        # Generate labels
        df['intent_difference_classification'] = df['human_model_intent_similarity_difference'].apply(
            lambda x: 'Correct' if x <= threshold else 'Overfitting'
        )
        
        # Count distribution
        label_counts = df['intent_difference_classification'].value_counts()
        print(f"Label distribution: {dict(label_counts)}")
        
        return df
        
    def train_classification_model(self, df: pd.DataFrame) -> Trainer:
        """
        Train XGBoost model for semantic overfitting detection.
        
        Args:
            df: Labeled DataFrame
            
        Returns:
            Trained model trainer
        """
        print("Training classification model...")
        
        # Prepare features
        features_df = df[['problem_statement_intent', 'problem_statement_bug_type', 'model_patch_intent', 'intent_difference_classification']].copy()
        features_df = features_df.dropna()
        
        # Map labels to numeric
        label_mapping = {'Overfitting': 0, 'Correct': 1}
        features_df['label_numeric'] = features_df['intent_difference_classification'].map(label_mapping)
        
        # Encode categorical features
        self.encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        bug_type_encoded = self.encoder.fit_transform(features_df[['problem_statement_bug_type']])
        
        # Combine text features
        features_df['combined_intent'] = (
            features_df['problem_statement_intent'].astype(str) + 
            " [SEP] " + 
            features_df['model_patch_intent'].astype(str)
        )
        
        # Tokenize text
        tokenized_inputs = self.tokenizer(
            features_df['combined_intent'].tolist(),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )
        
        # Create dataset
        dataset = HFDataset.from_dict({
            'input_ids': tokenized_inputs['input_ids'],
            'attention_mask': tokenized_inputs['attention_mask'],
            'bug_type_features': bug_type_encoded.tolist(),
            'labels': features_df['label_numeric'].tolist()
        })
        
        # Split data
        train_test_split = dataset.train_test_split(test_size=0.2, seed=42)
        train_dataset = train_test_split['train']
        eval_dataset = train_test_split['test']
        
        # Load classification model
        num_labels = 2
        model_classification = AutoModelForSequenceClassification.from_pretrained(
            "microsoft/codebert-base", 
            num_labels=num_labels
        )
        model_classification.to(self.device)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir='./results_semantic_overfitting',
            num_train_epochs=10,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=16,
            warmup_steps=100,
            weight_decay=0.01,
            logging_dir='./logs_semantic_overfitting',
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=50,
            save_steps=50,
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
            greater_is_better=True
        )
        
        # Define metrics
        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            if isinstance(logits, tuple):
                logits = logits[0]
            predictions = np.argmax(logits, axis=-1)
            metric = evaluate.load("accuracy")
            return metric.compute(predictions=predictions, references=labels)
        
        # Data collator
        data_collator = DataCollatorWithPadding(tokenizer=self.tokenizer)
        
        # Initialize trainer
        trainer = Trainer(
            model=model_classification,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
        )
        
        # Train model
        trainer.train()
        
        # Evaluate
        eval_results = trainer.evaluate()
        print(f"Evaluation results: {eval_results}")
        
        return trainer
        
    def analyze_bug_type_relationships(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Analyze relationship between bug types and semantic overfitting patterns.
        
        Args:
            df: Labeled DataFrame
            
        Returns:
            Analysis results including chi-squared test
        """
        print("Analyzing bug type relationships...")
        
        # Create contingency table
        contingency_table = pd.crosstab(
            df['problem_statement_bug_type'], 
            df['intent_difference_classification']
        )
        
        print("Contingency Table:")
        print(contingency_table)
        
        # Perform chi-squared test
        chi2, p_value, dof, expected = chi2_contingency(contingency_table)
        
        results = {
            'contingency_table': contingency_table,
            'chi2_statistic': chi2,
            'p_value': p_value,
            'degrees_of_freedom': dof,
            'significant': p_value < 0.05
        }
        
        print(f"Chi-squared test results:")
        print(f"  Chi2 statistic: {chi2:.4f}")
        print(f"  P-value: {p_value:.4f}")
        print(f"  Significant relationship: {results['significant']}")
        
        return results
        
    def visualize_results(self, df: pd.DataFrame, output_dir: str = "plots"):
        """
        Generate visualizations for the analysis results.
        
        Args:
            df: Processed DataFrame
            output_dir: Directory to save plots
        """
        os.makedirs(output_dir, exist_ok=True)
        sns.set_style("whitegrid")
        
        # Similarity difference distribution
        plt.figure(figsize=(10, 6))
        sns.histplot(df['human_model_intent_similarity_difference'], bins=20, kde=True)
        plt.title('Distribution of Human-Model Intent Similarity Difference')
        plt.xlabel('Similarity Difference')
        plt.ylabel('Frequency')
        plt.savefig(f"{output_dir}/similarity_difference_distribution.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        # Bug type distribution
        plt.figure(figsize=(12, 6))
        bug_type_counts = df['problem_statement_bug_type'].value_counts()
        plt.bar(range(len(bug_type_counts)), bug_type_counts.values)
        plt.xticks(range(len(bug_type_counts)), bug_type_counts.index, rotation=45)
        plt.title('Distribution of Bug Types')
        plt.xlabel('Bug Type')
        plt.ylabel('Count')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/bug_type_distribution.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        # Classification distribution
        plt.figure(figsize=(8, 6))
        class_counts = df['intent_difference_classification'].value_counts()
        plt.pie(class_counts.values, labels=class_counts.index, autopct='%1.1f%%')
        plt.title('Semantic Overfitting Classification Distribution')
        plt.savefig(f"{output_dir}/classification_distribution.png", dpi=300, bbox_inches='tight')
        plt.show()


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from JSON file."""
    with open(config_path, 'r') as f:
        return json.load(f)


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='Semantic Overfitting Detection in Automated Program Repair')
    parser.add_argument('--config', type=str, required=True, help='Path to configuration file')
    parser.add_argument('--input', type=str, required=True, help='Path to input CSV file')
    parser.add_argument('--output', type=str, default='results.csv', help='Path to output CSV file')
    parser.add_argument('--plots-dir', type=str, default='plots', help='Directory for output plots')
    parser.add_argument('--threshold', type=float, help='Classification threshold (auto-determined if not provided)')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Initialize detector
    detector = SemanticOverfittingDetector(config)
    
    # Load data
    print(f"Loading data from {args.input}")
    df = pd.read_csv(args.input)
    
    # Validate required columns
    required_columns = ['problem_statement', 'model_patch', 'human_patch']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    
    # Process dataset
    df_processed = detector.process_dataset(df)
    
    # Generate labels
    df_labeled = detector.generate_labels(df_processed, threshold=args.threshold)
    
    # Analyze bug type relationships
    bug_analysis = detector.analyze_bug_type_relationships(df_labeled)
    
    # Train classification model
    trainer = detector.train_classification_model(df_labeled)
    
    # Generate visualizations
    detector.visualize_results(df_labeled, args.plots_dir)
    
    # Save results
    print(f"Saving results to {args.output}")
    df_labeled.to_csv(args.output, index=False)
    
    # Save analysis summary
    summary = {
        'total_patches': len(df_labeled),
        'overfitting_count': len(df_labeled[df_labeled['intent_difference_classification'] == 'Overfitting']),
        'overfitting_percentage': len(df_labeled[df_labeled['intent_difference_classification'] == 'Overfitting']) / len(df_labeled) * 100,
        'bug_type_analysis': {
            'chi2_statistic': bug_analysis['chi2_statistic'],
            'p_value': bug_analysis['p_value'],
            'significant_relationship': bug_analysis['significant']
        }
    }
    
    with open('analysis_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("Analysis complete!")
    print(f"Summary: {summary}")


if __name__ == "__main__":
    main()
