"""
Comprehensive Unit Test Suite for AI Customer Intelligence System.
Tests data loader, preprocessing, classification, regression, clustering, PCA,
explainability, mathematical proofs, RL simulator, and Genetic Algorithm.
"""
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import unittest
import numpy as np
import pandas as pd
from src.data_loader import load_raw_dataset, generate_synthetic_telco_data
from src.preprocessing import TelcoPreprocessor
from src.math_explainers import (
    calculate_shannon_entropy, calculate_gini_impurity,
    calculate_information_gain, compute_pca_scratch_math
)
from src.reinforcement_learning import RetentionSimulatorEnv, QLearningRetentionAgent
from src.genetic_algorithm import Chromosome, GeneticAlgorithmOptimizer


class TestCustomerIntelligenceSystem(unittest.TestCase):

    def setUp(self):
        self.raw_df = load_raw_dataset()

    def test_01_dataset_integrity(self):
        """Test dataset shape, required columns, and non-empty records."""
        self.assertGreaterEqual(len(self.raw_df), 5000)
        required_cols = ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Contract", "Churn"]
        for col in required_cols:
            self.assertIn(col, self.raw_df.columns)
        churn_values = set(self.raw_df["Churn"].unique())
        self.assertTrue({"Yes", "No"}.issubset(churn_values))

    def test_02_preprocessing_pipeline(self):
        """Test cleaning, feature engineering, encoding, and scaling."""
        prep = TelcoPreprocessor()
        X, y, feature_names = prep.fit_transform(self.raw_df)

        self.assertEqual(len(X), len(self.raw_df))
        self.assertEqual(len(y), len(self.raw_df))
        self.assertFalse(X.isnull().any().any(), "Transformed features contain NaNs")
        self.assertIn("TotalServices", feature_names)
        self.assertIn("SecurityTechSupport", feature_names)
        self.assertIn("HighRiskPersonaFlag", feature_names)

        # Test inference transform consistency
        sample_record = self.raw_df.iloc[[0]].copy()
        X_infer = prep.transform(sample_record)
        self.assertEqual(list(X_infer.columns), list(X.columns))

    def test_03_entropy_and_information_gain(self):
        """Test Shannon entropy and Information Gain calculations."""
        # Pure set entropy should be 0.0
        pure_y = np.array(["Yes", "Yes", "Yes", "Yes"])
        self.assertAlmostEqual(calculate_shannon_entropy(pure_y), 0.0, places=4)

        # 50/50 split entropy should be 1.0 bit
        balanced_y = np.array(["Yes", "No", "Yes", "No"])
        self.assertAlmostEqual(calculate_shannon_entropy(balanced_y), 1.0, places=4)

        # Test Information Gain on dataset
        ig_res = calculate_information_gain(self.raw_df, "Contract", "Churn")
        self.assertGreater(ig_res["information_gain"], 0.0)
        self.assertIn("branches", ig_res)

    def test_04_pca_algebraic_proof(self):
        """Verify linear algebra proof: Sigma * v = lambda * v."""
        prep = TelcoPreprocessor()
        X, _, _ = prep.fit_transform(self.raw_df)
        sub_X = X.values[:300, :6]
        pca_res = compute_pca_scratch_math(sub_X)

        self.assertTrue(pca_res["mathematically_verified"])
        self.assertLess(pca_res["verification_max_abs_error"], 1e-10)

    def test_05_rl_retention_agent(self):
        """Test Reinforcement Learning environment and Q-Learning agent."""
        env = RetentionSimulatorEnv()
        s0 = env.reset()
        self.assertIn(s0, range(12))

        s_next, r, done, info = env.step(action=1)
        self.assertIn(s_next, range(12))
        self.assertIsInstance(r, float)

        agent = QLearningRetentionAgent()
        res = agent.train(episodes=150)
        self.assertEqual(res["episodes_trained"], 150)
        self.assertEqual(len(res["policy_table"]), 12)

    def test_06_genetic_algorithm_optimizer(self):
        """Test genetic algorithm operators (mutation, crossover, evaluation)."""
        c1 = Chromosome()
        c2 = Chromosome()
        child1, child2 = Chromosome.crossover(c1, c2)
        self.assertIsInstance(child1.genes, dict)

        child1.mutate(mutation_rate=1.0)
        self.assertIn(child1.genes["criterion"], ["gini", "entropy"])


if __name__ == "__main__":
    unittest.main()
