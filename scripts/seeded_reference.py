"""Reference population for the seed-corrected Liar's Dice experiments."""
from pathlib import Path
import random

import numpy as np

from liars_dice.agents.ppo_agent import PPOAgent
from liars_dice.agents.adaptive_agent_utils.config import TRAINING_CONFIG
from scripts.train_ppo_seeded import OpponentPool

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GENERALIST = PROJECT_ROOT / 'liars_dice/agents/weights/ppo_seeded_generalist_v2.zip'
LIBRARY = PROJECT_ROOT / 'liars_dice/agents/weights/adaptive_seeded_v2'
RESULTS = PROJECT_ROOT / 'results/seeded_reviewer_v2'


class ReferencePool(OpponentPool):
    """The 27 non-meta reference policies plus the new generalist PPO."""

    def __init__(self, include_original=False):
        super().__init__()
        if not include_original:
            self.classes.pop('OriginalPPO')
        self.classes['GeneralistPPO'] = PPOAgent
        self.names = sorted(self.classes)
        excluded = set(TRAINING_CONFIG['excluded_agent_patterns']) | {'OriginalPPO'}
        self.specialist_names = [name for name in self.names if name not in excluded]

    def agent(self, name, rng, cache):
        if name == 'GeneralistPPO':
            if name not in cache:
                cache[name] = PPOAgent(model_path=GENERALIST)
            agent = cache[name]
            agent.reset()
            return agent
        return super().agent(name, rng, cache)


def match_seed(seed_base, game):
    """Evaluation seeds occupy a range disjoint from PPO episode seeds."""
    return 2**63 + seed_base * 100_000 + game


def seed_match(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))


def role_rng(seed, position):
    return np.random.default_rng([seed % (2**32), seed // (2**32), position])
