"""Train a generalist PPO policy with independently seeded full matches.

The original checkpoints are immutable inputs. Each run saves its own policy
checkpoints, validation matches, learning curve, and untouched test-seed results.

Run: python -m scripts.train_ppo_seeded --output results/seeded_ppo_v1
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from liars_dice.agents import AGENT_MAP
from liars_dice.agents.nash_agent import NashCFRAgent
from liars_dice.agents.ppo_agent import PPOAgent
from liars_dice.agents.reinforcement_agent_utils.env import LiarsDiceGymEnv
from liars_dice.core.config import GameConfig
from liars_dice.core.engine import GameEngine

ORIGINAL_PPO = Path(__file__).resolve().parents[1] / 'liars_dice/agents/weights/ppo_model.zip'


class OpponentPool:
    """Share immutable MCCFR weights and reuse the frozen PPO model per sampler."""

    def __init__(self):
        self.classes = {cls.__name__: cls for key, cls in AGENT_MAP.items()
                        if key not in ('rl_ppo', 'adaptive', 'hat_adapter_agent')}
        self.classes['OriginalPPO'] = PPOAgent
        self.names = sorted(self.classes)
        self.nash_policy = NashCFRAgent().policy_dict if 'NashCFRAgent' in self.classes else None

    def agent(self, name, rng, cache):
        if name == 'NashCFRAgent':
            agent = NashCFRAgent(policy_dict=self.nash_policy)
        elif name == 'OriginalPPO':
            if name not in cache:
                cache[name] = PPOAgent(model_path=ORIGINAL_PPO)
            agent = cache[name]
            agent.reset()
        else:
            agent = self.classes[name]()
        if isinstance(getattr(agent, 'rng', None), random.Random):
            agent.rng.seed(int(rng.integers(0, 2**63 - 1)))
        return agent


class LeagueOpponent:
    """Sample a single policy per match, with validation-driven weights."""

    def __init__(self, pool, weights, seed):
        self.pool = pool
        self.weights = weights
        self.rng = np.random.default_rng(seed)
        self.cache = {}
        self.current = None

    def reset_for_new_episode(self):
        name = self.rng.choice(self.pool.names, p=self.weights)
        self.current = self.pool.agent(name, self.rng, self.cache)

    def choose_action(self, view):
        return self.current.choose_action(view)


def make_env(pool, weights, seed, bid_probabilities=False):
    def factory():
        sampler = LeagueOpponent(pool, weights, seed + 100_000)
        env = LiarsDiceGymEnv(GameConfig(rng_seed=seed), lambda: sampler,
                              bid_probabilities=bid_probabilities)
        return Monitor(ActionMasker(env, lambda inner: inner.get_action_mask()))
    return factory


def full_match(policy, opponent, seed, position):
    policy.reset()
    if hasattr(opponent, 'reset'):
        opponent.reset()
    engine = GameEngine(GameConfig(rng_seed=seed))
    agents = [policy, opponent] if position == 0 else [opponent, policy]
    dice_counts = [5, 5]
    rounds = 0
    while min(dice_counts) > 0:
        for player, count in zip(engine.state.players, dice_counts):
            player.num_dice = count
        engine.start_new_round()
        engine.pop_events()
        rounds += 1
        while not engine.is_terminal():
            current = engine.state.public.current_player
            action = agents[current].choose_action(engine.get_view(current))
            engine.apply_action(current, action)
            engine.pop_events()
        dice_counts[engine.state.public.loser] -= 1
    return int(dice_counts[position] > 0), rounds


def evaluate(path, pool, games, seed, output_path):
    """Use balanced roles and a deterministic set of independent test dice seeds."""
    old_random_state = random.getstate()
    old_numpy_state = np.random.get_state()
    old_torch_state = torch.random.get_rng_state()
    threads = torch.get_num_threads()
    rows = []
    try:
        torch.set_num_threads(1)
        policy = PPOAgent(model_path=path)
        cache = {}
        # High-bit seed ranges cannot intersect the training environment's
        # [0, 2**63) episode-seed stream.
        seeds = [2**63 + seed * 100_000 + game for game in range(games)]
        for name in pool.names:
            for game, match_seed in enumerate(seeds):
                random.seed(match_seed)
                np.random.seed(match_seed % (2**32))
                opponent = pool.agent(name, np.random.default_rng(match_seed), cache)
                won, rounds = full_match(policy, opponent, match_seed, game % 2)
                rows.append({'opponent': name, 'game': game, 'seed': match_seed,
                             'position': game % 2, 'won': won, 'rounds': rounds})
    finally:
        torch.set_num_threads(threads)
        random.setstate(old_random_state)
        np.random.set_state(old_numpy_state)
        torch.random.set_rng_state(old_torch_state)
    matches = pd.DataFrame(rows)
    matches.to_csv(output_path, index=False)
    rates = matches.groupby('opponent').won.mean()
    summary = matches.groupby('opponent').won.agg(games='size', wins='sum', win_rate='mean')
    summary['p0_win_rate'] = matches[matches.position == 0].groupby('opponent').won.mean()
    summary['p1_win_rate'] = matches[matches.position == 1].groupby('opponent').won.mean()
    summary.to_csv(output_path.with_name(output_path.stem + '_summary.csv'))
    return rates


def print_rates(rates, label):
    print(f'{label}: mean={rates.mean():.1%}, minimum={rates.min():.1%}', flush=True)
    print(rates.sort_values().to_string(float_format=lambda value: f'{value:.1%}'), flush=True)


def set_weights(weights, names, rates, floor=0.15):
    # Preserve exposure to the entire population, while prioritizing opponents
    # for which the policy has the most room to improve.
    losses = 1 - np.asarray([rates.get(name, 0.5) for name in names])
    values = floor + 5 * losses**2
    weights[:] = values / values.sum()


class ProgressCallback(BaseCallback):
    def __init__(self, interval=50_000):
        super().__init__()
        self.interval = interval
        self.next_report = 0
        self.matches = []
        self.started = time.perf_counter()

    def _on_training_start(self):
        self.next_report = ((self.num_timesteps // self.interval) + 1) * self.interval

    def _on_step(self):
        for done, info in zip(self.locals['dones'], self.locals['infos']):
            if done:
                self.matches.append(int(info.get('match_winner') == 0))
        if self.num_timesteps >= self.next_report:
            recent = self.matches[-1000:]
            win_rate = np.mean(recent) if recent else float('nan')
            print(f'{self.num_timesteps:,} steps | recent training wins {win_rate:.1%} | '
                  f'elapsed {time.perf_counter()-self.started:.0f}s', flush=True)
            self.next_report += self.interval
        return True


def initialize_policy(model, checkpoint):
    """Transfer a policy to an expanded observation space without changing its initial output."""
    original = MaskablePPO.load(checkpoint, device='cpu')
    source = original.policy.state_dict()
    target = model.policy.state_dict()
    input_weights = ('mlp_extractor.policy_net.0.weight', 'mlp_extractor.value_net.0.weight')
    for name, array in target.items():
        old = source[name]
        if old.shape == array.shape:
            target[name] = old
        elif name in input_weights and array.shape[0] == old.shape[0] and array.shape[1] > old.shape[1]:
            array.zero_()
            array[:, :old.shape[1]] = old
        else:
            raise ValueError(f'Incompatible parameter {name}: {old.shape} -> {array.shape}')
    model.policy.load_state_dict(target)


def evaluate_final(pool, output, games, seed):
    best_path = output / 'best_model.zip'
    if not best_path.exists():
        raise FileNotFoundError('No evaluated trained checkpoint available')
    baseline_test = evaluate(ORIGINAL_PPO, pool, games, seed, output / 'baseline_test.csv')
    candidate_test = evaluate(best_path, pool, games, seed, output / 'best_test.csv')
    comparison = pd.DataFrame({'original_ppo': baseline_test, 'seeded_ppo': candidate_test})
    comparison['difference'] = comparison.seeded_ppo - comparison.original_ppo
    comparison.to_csv(output / 'test_comparison.csv')
    print_rates(baseline_test, 'Original PPO on independent test seeds')
    print_rates(candidate_test, 'Best seeded PPO on independent test seeds')
    print('Best model:', best_path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--validation-seed', type=int, default=27001)
    parser.add_argument('--test-seed', type=int, default=91001)
    parser.add_argument('--envs', type=int, default=12)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--bid-probabilities', action='store_true')
    parser.add_argument('--warm-start', type=Path, help='Initialize from a separate existing checkpoint')
    parser.add_argument('--chunk-steps', type=int, default=200_000)
    parser.add_argument('--max-steps', type=int, default=2_000_000)
    parser.add_argument('--validation-games', type=int, default=60)
    parser.add_argument('--test-games', type=int, default=200)
    parser.add_argument('--target-mean', type=float, default=0.90)
    parser.add_argument('--target-min', type=float, default=0.60)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--evaluate-only', action='store_true',
                        help='Evaluate the selected checkpoint on the independent test seeds')
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--entropy', type=float, default=0.015)
    parser.add_argument('--weight-floor', type=float, default=0.15)
    args = parser.parse_args()
    if args.validation_seed == args.test_seed or args.validation_games <= 0 or args.test_games <= 0:
        parser.error('Use distinct validation/test seeds and positive match counts')
    if args.weight_floor <= 0:
        parser.error('Weight floor must be positive')
    if args.validation_games % 2 or args.test_games % 2:
        parser.error('Use even match counts for balanced positions')
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.output / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    pool = OpponentPool()
    weights = np.full(len(pool.names), 1 / len(pool.names))
    print(f'Population ({len(pool.names)}): {", ".join(pool.names)}', flush=True)
    if args.evaluate_only:
        evaluate_final(pool, args.output, args.test_games, args.test_seed)
        return
    manifest = args.output / 'config.json'
    settings = vars(args).copy()
    settings['output'] = str(args.output)
    settings['warm_start'] = str(args.warm_start.resolve()) if args.warm_start else None
    if manifest.exists():
        if not args.resume:
            raise FileExistsError('Existing run; use --resume or a new output directory')
        previous = json.loads(manifest.read_text())
        for key in ('seed', 'validation_seed', 'validation_games', 'hidden', 'envs', 'bid_probabilities'):
            if previous.get(key, False) != settings[key]:
                raise ValueError(f'Resume must retain {key}; start a separate run to change it')
        with (args.output / 'resume_configs.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(settings) + '\n')
    else:
        manifest.write_text(json.dumps(settings, indent=2))
    baseline_path = args.output / 'baseline_validation.csv'
    if baseline_path.exists():
        baseline = pd.read_csv(baseline_path).groupby('opponent').won.mean()
    else:
        baseline = evaluate(ORIGINAL_PPO, pool, args.validation_games, args.validation_seed, baseline_path)
    print_rates(baseline, 'Original PPO on validation seeds')
    initial_rates = baseline
    if args.warm_start and not args.resume:
        initial_rates = evaluate(args.warm_start.resolve(), pool, args.validation_games, args.validation_seed,
                                 args.output / 'warm_start_validation.csv')
        print_rates(initial_rates, 'Warm-start PPO on validation seeds')
    set_weights(weights, pool.names, initial_rates, args.weight_floor)
    vec_env = DummyVecEnv([make_env(pool, weights, args.seed + i, args.bid_probabilities)
                           for i in range(args.envs)])
    curve_path = args.output / 'validation_curve.csv'
    history = []
    best_score = -1.
    best_path = args.output / 'best_model.zip'
    latest = sorted(checkpoint_dir.glob('step_*.zip'))
    if args.resume:
        if not latest:
            raise FileNotFoundError('No checkpoint to resume')
        model = MaskablePPO.load(latest[-1], env=vec_env, device='cpu',
                                 custom_objects={'learning_rate': args.learning_rate, 'ent_coef': args.entropy})
        if curve_path.exists():
            history = pd.read_csv(curve_path).to_dict('records')
            best_score = max(row['selection_score'] for row in history)
            last_validation = args.output / f"validation_{int(history[-1]['timesteps']):09d}.csv"
            rates = pd.read_csv(last_validation).groupby('opponent').won.mean()
            set_weights(weights, pool.names, rates, args.weight_floor)
        # A run may have been interrupted between checkpoint save and validation.
        if not history or history[-1]['timesteps'] < model.num_timesteps:
            rates = evaluate(latest[-1], pool, args.validation_games, args.validation_seed,
                             args.output / f'validation_{model.num_timesteps:09d}.csv')
            score = float(rates.mean() + 0.25 * min(rates.min(), args.target_min))
            history.append({'timesteps': model.num_timesteps, 'mean': rates.mean(), 'minimum': rates.min(),
                            'bayesian': rates['BayesianAgent'], 'alternator': rates['AlternatorAgent'],
                            'original_ppo': rates['OriginalPPO'], 'selection_score': score})
            if score > best_score:
                best_score = score
                model.save(best_path)
            pd.DataFrame(history).to_csv(curve_path, index=False)
            set_weights(weights, pool.names, rates, args.weight_floor)
    else:
        if latest or best_path.exists():
            raise FileExistsError('Existing checkpoints; select a new output or use --resume')
        model = MaskablePPO('MlpPolicy', vec_env, seed=args.seed, device='cpu', verbose=0,
                            tensorboard_log=str(args.output / 'tensorboard'), n_steps=256,
                            batch_size=256, n_epochs=5, learning_rate=args.learning_rate,
                            gamma=0.99, gae_lambda=0.95, ent_coef=args.entropy,
                            policy_kwargs={'net_arch': [args.hidden, args.hidden]})
        if args.warm_start:
            initialize_policy(model, args.warm_start)
            print(f'Initialized from {args.warm_start}', flush=True)
    callback = ProgressCallback()
    try:
        while model.num_timesteps < args.max_steps:
            steps = min(args.chunk_steps, args.max_steps - model.num_timesteps)
            model.learn(total_timesteps=steps, reset_num_timesteps=False, callback=callback)
            checkpoint = checkpoint_dir / f'step_{model.num_timesteps:09d}.zip'
            model.save(checkpoint)
            rates = evaluate(checkpoint, pool, args.validation_games, args.validation_seed,
                             args.output / f'validation_{model.num_timesteps:09d}.csv')
            print_rates(rates, f'Validation after {model.num_timesteps:,} steps')
            # Prefer population-wide performance and penalize weak matchups.
            score = float(rates.mean() + 0.25 * min(rates.min(), args.target_min))
            history.append({'timesteps': model.num_timesteps, 'mean': rates.mean(), 'minimum': rates.min(),
                            'bayesian': rates['BayesianAgent'], 'alternator': rates['AlternatorAgent'],
                            'original_ppo': rates['OriginalPPO'], 'selection_score': score})
            target_reached = rates.mean() >= args.target_mean and rates.min() >= args.target_min
            if score > best_score or target_reached:
                best_score = score
                model.save(best_path)
                print('Saved best validation checkpoint.', flush=True)
            pd.DataFrame(history).to_csv(curve_path, index=False)
            if target_reached:
                print('Validation targets reached.', flush=True)
                break
            set_weights(weights, pool.names, rates, args.weight_floor)
    finally:
        vec_env.close()
    evaluate_final(pool, args.output, args.test_games, args.test_seed)


if __name__ == '__main__':
    main()
