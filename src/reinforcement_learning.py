"""
Reinforcement Learning: Customer Retention Policy Simulator
Uses Q-Learning in a simulated customer retention environment (Markov Decision Process).
Learns the optimal balance between intervention cost and customer lifetime value retention.
"""
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# Action definitions
ACTIONS = {
    0: {"name": "No Incentive (Standard Service)", "cost": 0.0, "retention_boost": 0.0},
    1: {"name": "15% Monthly Bill Discount", "cost": 12.0, "retention_boost": 0.28},
    2: {"name": "Complimentary Premium Streaming Addon", "cost": 7.0, "retention_boost": 0.22},
    3: {"name": "Annual Contract Lock-in with $40 Credit", "cost": 40.0, "retention_boost": 0.60},
    4: {"name": "Dedicated VIP Tech Support Package", "cost": 5.0, "retention_boost": 0.32}
}


class RetentionSimulatorEnv:
    """
    Simulated Markov Decision Process environment for customer retention.
    State representation: (ChurnRisk [0:Low, 1:Med, 2:High], ValueTier [0:Std, 1:High], Contract [0:M2M, 1:Annual])
    """
    def __init__(self, random_state: int = 42):
        self.rng = np.random.RandomState(random_state)
        self.num_states = 3 * 2 * 2  # 12 states
        self.num_actions = len(ACTIONS)
        self.current_state = 0

    def encode_state(self, churn_risk: int, value_tier: int, contract_type: int) -> int:
        return (churn_risk * 4) + (value_tier * 2) + contract_type

    def decode_state(self, state_id: int) -> Tuple[int, int, int]:
        churn_risk = state_id // 4
        rem = state_id % 4
        value_tier = rem // 2
        contract_type = rem % 2
        return churn_risk, value_tier, contract_type

    def reset(self) -> int:
        # Sample realistic initial state distribution
        churn_risk = self.rng.choice([0, 1, 2], p=[0.50, 0.30, 0.20])
        value_tier = self.rng.choice([0, 1], p=[0.60, 0.40])
        contract_type = self.rng.choice([0, 1], p=[0.55, 0.45])
        self.current_state = self.encode_state(churn_risk, value_tier, contract_type)
        return self.current_state

    def step(self, action: int) -> Tuple[int, float, bool, dict]:
        churn_risk, value_tier, contract_type = self.decode_state(self.current_state)
        action_meta = ACTIONS[action]
        action_cost = action_meta["cost"]
        boost = action_meta["retention_boost"]

        # Base churn probabilities per risk tier
        base_churn_p = [0.10, 0.35, 0.70][churn_risk]
        
        # Contract protective effect
        if contract_type == 1:
            base_churn_p *= 0.5

        # Effective churn probability after action intervention
        effective_churn_p = max(0.02, base_churn_p * (1.0 - boost))

        # Value of customer (LTV equivalent)
        monthly_val = 45.0 if value_tier == 0 else 95.0
        ltv_saved = monthly_val * 12.0  # 1-year retention value

        did_churn = self.rng.rand() < effective_churn_p

        if did_churn:
            reward = -100.0 - action_cost  # Churn penalty + wasted cost
            done = True
            next_state = self.current_state
        else:
            # Customer retained!
            reward = (monthly_val * 2.0) - action_cost
            done = self.rng.rand() < 0.2  # Episode continues with 80% prob
            
            # State transition dynamics: annual offer upgrades contract
            next_contract = 1 if action == 3 else contract_type
            # Good offers reduce future churn risk
            next_risk = max(0, churn_risk - 1) if action in [1, 3, 4] and self.rng.rand() < 0.4 else churn_risk
            next_state = self.encode_state(next_risk, value_tier, next_contract)
            self.current_state = next_state

        return next_state, float(reward), done, {"did_churn": did_churn}


class QLearningRetentionAgent:
    """
    Q-Learning agent that learns optimal retention policy through trial and error.
    """
    def __init__(
        self,
        alpha: float = 0.1,        # Learning rate
        gamma: float = 0.90,       # Discount factor
        epsilon: float = 1.0,      # Exploration rate
        epsilon_decay: float = 0.999,
        min_epsilon: float = 0.05,
        random_state: int = 42
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.rng = np.random.RandomState(random_state)
        self.q_table = np.zeros((12, len(ACTIONS)))
        self.training_rewards = []

    def choose_action(self, state: int, greedy: bool = False) -> int:
        if not greedy and (self.rng.rand() < self.epsilon):
            return self.rng.randint(len(ACTIONS))
        return int(np.argmax(self.q_table[state]))

    def train(self, episodes: int = 5000) -> Dict[str, Any]:
        env = RetentionSimulatorEnv()
        episode_rewards = []
        batch_reward = 0.0

        for ep in range(1, episodes + 1):
            state = env.reset()
            done = False
            total_ep_reward = 0.0

            while not done:
                action = self.choose_action(state)
                next_state, reward, done, _ = env.step(action)

                # Bellman Equation update
                best_next_q = np.max(self.q_table[next_state])
                current_q = self.q_table[state, action]
                td_target = reward + (self.gamma * best_next_q * (0 if done else 1))
                self.q_table[state, action] = current_q + self.alpha * (td_target - current_q)

                state = next_state
                total_ep_reward += reward

            # Decay exploration
            self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
            episode_rewards.append(total_ep_reward)

        # Compute rolling average rewards
        window = 100
        rolling_rewards = pd.Series(episode_rewards).rolling(window=window).mean().dropna().tolist()

        return {
            "episodes_trained": episodes,
            "final_epsilon": round(float(self.epsilon), 4),
            "rolling_rewards": [round(float(r), 2) for r in rolling_rewards[::20]],
            "policy_table": self.get_optimal_policy_table(env)
        }

    def get_optimal_policy_table(self, env: RetentionSimulatorEnv) -> List[Dict[str, Any]]:
        """
        Translates learned Q-Table into a human-interpretable business policy.
        """
        risk_labels = ["Low Risk", "Medium Risk", "High Risk"]
        value_labels = ["Standard Value (<$65)", "High Value ($65+)"]
        contract_labels = ["Month-to-Month", "Annual / 2-Year"]

        policy = []
        for state_id in range(12):
            risk_idx, val_idx, cont_idx = env.decode_state(state_id)
            best_action_idx = int(np.argmax(self.q_table[state_id]))
            best_q = float(self.q_table[state_id, best_action_idx])
            action_info = ACTIONS[best_action_idx]

            policy.append({
                "state_id": state_id,
                "churn_risk": risk_labels[risk_idx],
                "customer_value": value_labels[val_idx],
                "contract_type": contract_labels[cont_idx],
                "optimal_action": action_info["name"],
                "action_cost": f"${action_info['cost']}",
                "expected_q_value": round(best_q, 2)
            })

        return policy


if __name__ == "__main__":
    agent = QLearningRetentionAgent()
    results = agent.train(episodes=3000)
    print("RL Agent Trained Successfully!")
    print("\nLearned Optimal Policy (Sample):")
    for row in results["policy_table"][:6]:
        print(f"[{row['churn_risk']} | {row['customer_value']} | {row['contract_type']}] -> {row['optimal_action']} (Q: {row['expected_q_value']})")
