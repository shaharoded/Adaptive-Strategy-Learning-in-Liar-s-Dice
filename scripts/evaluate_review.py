"""Shared match evaluation, specialist-selection ablations, and unseen opponents."""
import random
import time
from types import SimpleNamespace

import numpy as np
import torch

from liars_dice.agents.adaptive_agent import AdaptiveAgent
from liars_dice.agents.adaptive_agent_utils.action_tracker import ActionTrackerWrapper
from liars_dice.agents.bayesian_agent import BayesianAgent
from liars_dice.agents.llm_agent import LLMAdversaryAgent, LLMResponseError
from liars_dice.agents.ppo_agent import PPOAgent
from liars_dice.core.actions import BidAction, CallLiarAction
from liars_dice.core.config import GameConfig
from liars_dice.core.engine import GameEngine



class TruthMaximizingAgent(BayesianAgent):
    """New opponent: choose by immediate probability of a successful challenge."""

    def choose_action(self, view):
        last = view['public'].last_bid
        bids = self._iter_higher_bids(last, view['config'], self._total_dice(view))
        best = max(bids, key=lambda bid: self._truth_prob_for_bid(view, bid), default=None)
        if best is None:
            return CallLiarAction()
        if last is not None:
            challenge_win = 1 - self._truth_prob_for_bid(view, last)
            if challenge_win >= self._truth_prob_for_bid(view, best):
                return CallLiarAction()
        return BidAction(best)


class RiskSensitiveBayesianAgent(BayesianAgent):
    """New opponent: alter challenge threshold with relative remaining dice."""

    def _call_threshold(self, view):
        mine = len(view['my_dice'])
        other = self._total_dice(view) - mine
        return 0.45 if mine > other else 0.10 if mine < other else 0.25


class RoundSwitchingAgent:
    """New opponent: alternate Bayesian and PPO policies in successive rounds."""

    def __init__(self, ppo_path=None):
        self.bayesian = BayesianAgent()
        self.ppo = PPOAgent(model_path=ppo_path)

    def reset(self):
        self.ppo.reset()

    def choose_action(self, view):
        agent = self.bayesian if view['public'].round_index % 2 == 0 else self.ppo
        return agent.choose_action(view)


class ScoreSwitchingAgent(RoundSwitchingAgent):
    """New opponent: switch between Bayesian and PPO according to score."""

    def choose_action(self, view):
        my_count = len(view['my_dice'])
        other_count = sum(view['public'].dice_counts) - my_count
        agent = self.bayesian if my_count <= other_count else self.ppo
        return agent.choose_action(view)


UNSEEN_OPPONENTS = {cls.__name__: cls for cls in (TruthMaximizingAgent,
                    RiskSensitiveBayesianAgent, RoundSwitchingAgent, ScoreSwitchingAgent)}


def seed_match(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


class PortfolioEvaluationAgent(AdaptiveAgent):
    """Use identical history synchronization and warmup in selection ablations."""

    def __init__(self, **paths):
        super().__init__(device='cpu', **paths)
        self.trained_tracker = self.belief_tracker
        self.no_inference = SimpleNamespace(reset=lambda: None,
                                            update_belief=lambda *args, **kwargs: None)
        self.fixed_expert = None
        self.condition = 'adaptive'
        self.full_experts = self.experts.copy()

    def reset(self):
        super().reset()
        self.tracking_actions = 0
        self.tracking_latency_sum_ms = 0.0
        self.tracking_latency_sq_sum_ms = 0.0

    def record_opponent_action(self, action, game_state, revealed_dice=None):
        started = time.perf_counter_ns()
        super().record_opponent_action(action, game_state, revealed_dice)
        elapsed = (time.perf_counter_ns() - started) / 1e6
        self.tracking_actions += 1
        self.tracking_latency_sum_ms += elapsed
        self.tracking_latency_sq_sum_ms += elapsed**2

    def configure(self, condition, seed, expert=None):
        self.condition = condition
        self.belief_tracker = self.trained_tracker
        if condition == 'adaptive':
            self.experts = {name: self.full_experts[name]
                            for name in self.belief_tracker.opponent_types}
        else:
            self.belief_tracker = self.no_inference
            self.experts = self.full_experts
        self.fixed_expert = expert
        if condition == 'random_specialist':
            self.fixed_expert = random.Random(seed + 1618033).choice(sorted(self.experts))
        self.reset()

    def _select_agent(self):
        if self.condition == 'adaptive':
            return super()._select_agent()
        if self.observations_count < self.min_observations or self.fixed_expert is None:
            self.current_expert = None
            return self.generalist
        self.current_expert = self.fixed_expert
        return self.experts[self.fixed_expert]


def play_match(policy, opponent, seed, position, collect_trajectory=False,
               true_type=None, collect_behavior=False):
    """Play one full match; count invalid LLM responses as round forfeits."""
    for agent in (policy, opponent):
        if hasattr(agent, 'reset'):
            agent.reset()
    adaptive = isinstance(policy, AdaptiveAgent)
    wrapped = ActionTrackerWrapper(opponent, policy) if adaptive else opponent
    agents = [policy, wrapped] if position == 0 else [wrapped, policy]
    opponent_position = 1 - position
    engine = GameEngine(GameConfig(rng_seed=seed))
    dice_counts = [5, 5]
    rounds = invalid = decisions = specialists = 0
    selected_counts = {}
    trajectory = []
    steps = bids = calls = bluffs = 0
    action_counts = [0, 0]
    latency_sum = [0.0, 0.0]
    latency_sq_sum = [0.0, 0.0]
    first_correct_step = None
    first_specialist_step = None
    while min(dice_counts) > 0:
        for player, count in zip(engine.state.players, dice_counts):
            player.num_dice = count
        engine.start_new_round()
        engine.pop_events()
        rounds += 1
        was_true = None
        while not engine.is_terminal():
            current = engine.state.public.current_player
            view = engine.get_view(current)
            started = time.perf_counter_ns() if collect_behavior else 0
            try:
                action = agents[current].choose_action(view)
            except LLMResponseError:
                if current != opponent_position or not isinstance(opponent, LLMAdversaryAgent):
                    raise
                invalid += 1
                loser = current
                was_true = False
                break
            if collect_behavior:
                elapsed = (time.perf_counter_ns() - started) / 1e6
                action_counts[current] += 1
                latency_sum[current] += elapsed
                latency_sq_sum[current] += elapsed**2
                steps += 1
                bids += isinstance(action, BidAction)
                calls += isinstance(action, CallLiarAction)
            if collect_trajectory and current == opponent_position:
                public = view['public']
                trajectory.append((action, 1, {
                    'last_bid': public.last_bid, 'total_dice': sum(public.dice_counts),
                    'my_dice_count': len(view['my_dice']),
                    'opp_dice_count': dice_counts[position], 'round_index': public.round_index,
                }, None))
            if adaptive and current == position:
                decisions += 1
                selected = policy.current_expert or 'generalist'
                selected_counts[selected] = selected_counts.get(selected, 0) + 1
                specialists += selected != 'generalist'
                if selected != 'generalist' and first_specialist_step is None:
                    first_specialist_step = decisions
                if selected == true_type and first_correct_step is None:
                    first_correct_step = decisions
            engine.apply_action(current, action)
            events = engine.pop_events()
            if engine.is_terminal():
                loser = engine.state.public.loser
                was_true = next((event['was_true'] for event in events
                                 if event['type'] == 'RoundEnded'), None)
                if collect_behavior:
                    bluffs += was_true is False
        if isinstance(opponent, LLMAdversaryAgent):
            opponent.record_round(list(engine.state.public.bid_history),
                                  dice_counts[opponent_position], dice_counts[position],
                                  loser != opponent_position, was_true)
        dice_counts[loser] -= 1
    final_type = ''
    if adaptive and policy.condition == 'adaptive':
        beliefs = policy.belief_tracker.get_belief_distribution()
        final_type = max(beliefs, key=beliefs.get)
    return {'won': int(dice_counts[position] > 0), 'rounds': rounds,
            'invalid_llm_rounds': invalid, 'decisions': decisions,
            'specialist_decisions': specialists, 'final_prediction': final_type,
            'selected_counts': ';'.join(f'{label}:{n}' for label, n in sorted(selected_counts.items())),
            'first_correct_step': first_correct_step, 'first_specialist_step': first_specialist_step,
            'correct_specialist_decisions': selected_counts.get(true_type, 0),
            'steps': steps, 'bids': bids, 'calls': calls, 'bluffs': bluffs,
            'policy_actions': action_counts[position], 'opponent_actions': action_counts[1-position],
            'policy_latency_sum_ms': latency_sum[position], 'opponent_latency_sum_ms': latency_sum[1-position],
            'policy_latency_sq_sum_ms': latency_sq_sum[position], 'opponent_latency_sq_sum_ms': latency_sq_sum[1-position],
            'tracking_actions': getattr(policy, 'tracking_actions', 0),
            'tracking_latency_sum_ms': getattr(policy, 'tracking_latency_sum_ms', 0.0),
            'tracking_latency_sq_sum_ms': getattr(policy, 'tracking_latency_sq_sum_ms', 0.0),
            'trajectory': trajectory}
