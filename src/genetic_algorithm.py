"""
Genetic Algorithm: Evolutionary Hyperparameter Optimizer
Optimizes Random Forest hyperparameters using natural selection, crossover, mutation,
and fitness evaluations over successive generations.
"""
import logging
import random
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# Search space definition
PARAM_SPACE = {
    "n_estimators": [30, 60, 90, 120, 150, 200],
    "max_depth": [3, 5, 7, 9, 12, 15],
    "min_samples_split": [2, 4, 6, 8, 12],
    "min_samples_leaf": [1, 2, 4, 6],
    "criterion": ["gini", "entropy"]
}


class Chromosome:
    """Represents a single hyperparameter configuration."""
    def __init__(self, genes: dict = None):
        if genes is None:
            self.genes = {
                "n_estimators": random.choice(PARAM_SPACE["n_estimators"]),
                "max_depth": random.choice(PARAM_SPACE["max_depth"]),
                "min_samples_split": random.choice(PARAM_SPACE["min_samples_split"]),
                "min_samples_leaf": random.choice(PARAM_SPACE["min_samples_leaf"]),
                "criterion": random.choice(PARAM_SPACE["criterion"])
            }
        else:
            self.genes = genes
        self.fitness = 0.0

    def mutate(self, mutation_rate: float = 0.25):
        """Randomly alters individual genes with probability mutation_rate."""
        for param, values in PARAM_SPACE.items():
            if random.random() < mutation_rate:
                self.genes[param] = random.choice(values)

    @staticmethod
    def crossover(parent1: "Chromosome", parent2: "Chromosome") -> Tuple["Chromosome", "Chromosome"]:
        """Uniform crossover combining parental genes."""
        child1_genes = {}
        child2_genes = {}
        for param in PARAM_SPACE.keys():
            if random.random() < 0.5:
                child1_genes[param] = parent1.genes[param]
                child2_genes[param] = parent2.genes[param]
            else:
                child1_genes[param] = parent2.genes[param]
                child2_genes[param] = parent1.genes[param]
        return Chromosome(child1_genes), Chromosome(child2_genes)


class GeneticAlgorithmOptimizer:
    """
    Executes evolutionary optimization of ML hyperparameters.
    """
    def __init__(
        self,
        population_size: int = 12,
        generations: int = 6,
        mutation_rate: float = 0.25,
        elitism_k: int = 2,
        random_state: int = 42
    ):
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.elitism_k = elitism_k
        self.random_state = random_state
        random.seed(random_state)
        np.random.seed(random_state)
        self.generation_history = []
        self.best_individual = None

    def evaluate_fitness(
        self, individual: Chromosome, X: pd.DataFrame, y: np.ndarray, cv: int = 3
    ) -> float:
        """
        Fitness function: 3-fold Stratified CV ROC-AUC on a representative sample.
        """
        clf = RandomForestClassifier(
            **individual.genes,
            random_state=self.random_state,
            n_jobs=-1
        )
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        scores = cross_val_score(clf, X, y, cv=skf, scoring="roc_auc", n_jobs=-1)
        individual.fitness = float(np.mean(scores))
        return individual.fitness

    def tournament_selection(self, population: List[Chromosome], k: int = 3) -> Chromosome:
        """Selects the fittest individual from k randomly sampled contestants."""
        contestants = random.sample(population, k)
        return max(contestants, key=lambda ind: ind.fitness)

    def optimize(self, X: pd.DataFrame, y: np.ndarray) -> Dict[str, Any]:
        """
        Runs the full genetic algorithm search loop.
        """
        # Downsample for snappy search during interactive execution
        sample_size = min(1500, len(X))
        sample_indices = np.random.choice(len(X), sample_size, replace=False)
        X_sub = X.iloc[sample_indices]
        y_sub = y[sample_indices]

        # Initialize population
        population = [Chromosome() for _ in range(self.population_size)]
        
        # Initial evaluation
        for ind in population:
            self.evaluate_fitness(ind, X_sub, y_sub)

        for gen in range(1, self.generations + 1):
            population.sort(key=lambda ind: ind.fitness, reverse=True)
            gen_best = population[0]
            gen_mean = float(np.mean([ind.fitness for ind in population]))

            if self.best_individual is None or gen_best.fitness > self.best_individual.fitness:
                self.best_individual = Chromosome(genes=gen_best.genes.copy())
                self.best_individual.fitness = gen_best.fitness

            self.generation_history.append({
                "generation": gen,
                "best_fitness": round(gen_best.fitness, 4),
                "mean_fitness": round(gen_mean, 4),
                "best_genes": gen_best.genes.copy()
            })

            logger.info(f"Generation {gen}/{self.generations} - Best ROC-AUC: {gen_best.fitness:.4f}, Mean: {gen_mean:.4f}")

            # Elitism: retain top k
            new_population = [Chromosome(ind.genes.copy()) for ind in population[:self.elitism_k]]
            for ind in new_population:
                ind.fitness = self.evaluate_fitness(ind, X_sub, y_sub)

            # Produce offspring
            while len(new_population) < self.population_size:
                parent1 = self.tournament_selection(population)
                parent2 = self.tournament_selection(population)
                child1, child2 = Chromosome.crossover(parent1, parent2)
                child1.mutate(self.mutation_rate)
                child2.mutate(self.mutation_rate)
                self.evaluate_fitness(child1, X_sub, y_sub)
                new_population.append(child1)
                if len(new_population) < self.population_size:
                    self.evaluate_fitness(child2, X_sub, y_sub)
                    new_population.append(child2)

            population = new_population

        return {
            "best_genes": self.best_individual.genes,
            "best_roc_auc": round(float(self.best_individual.fitness), 4),
            "generation_history": self.generation_history
        }


if __name__ == "__main__":
    from src.preprocessing import prepare_data_splits
    X_train, _, y_train, _, _, _ = prepare_data_splits()
    ga = GeneticAlgorithmOptimizer(population_size=8, generations=4)
    res = ga.optimize(X_train, y_train)
    print("\nGenetic Algorithm Optimization Complete!")
    print("Optimal Hyperparameters:", res["best_genes"])
    print("Achieved ROC-AUC:", res["best_roc_auc"])
