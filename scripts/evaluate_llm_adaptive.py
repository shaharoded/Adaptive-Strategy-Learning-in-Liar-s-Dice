"""LLM adversaries with legal-action guidance and within-match adaptation."""
import json
import math
import re
from pathlib import Path

import pandas as pd

from liars_dice.agents.llm_agent import LLMAdversaryAgent, LLMResponseError
from liars_dice.core.actions import BidAction, CallLiarAction
from liars_dice.core.bid import Bid
from scripts.seeded_reference import RESULTS


POLICIES = ('adaptive', 'generalist', 'bayesian')
FLEXIBLE_STRATEGY = (
    "Infer the opponent's bidding and challenging tendencies from observed play. "
    'Adjust your own raises, bluffs and calls to exploit those tendencies while maximizing match win probability.'
)


def prior_probability(bid, dice, opponent_count):
    """Probability the bid is true given own dice and a fair-dice prior."""
    needed = max(0, bid.quantity - dice.count(bid.face))
    return sum(math.comb(opponent_count, k) * (1 / 6)**k * (5 / 6)**(opponent_count - k)
               for k in range(needed, opponent_count + 1))



class _GuidedLLMAgent(LLMAdversaryAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reset()

    def reset(self):
        super().reset()
        self.invalid_attempts = 0
        self.retry_successes = 0
        self._correction = ''
        self._round_starter = None
        self._own_dice = []
        self._last_action = None
        self._round_invalid = False
        self.behavior = {period: dict(actions=0, bids=0, calls=0, bid_quantity_fraction=0.0,
                                      bid_prior_sum=0.0, own_supported_bids=0)
                         for period in ('early', 'late')}

    def _format_bid_history(self, view):
        bids = view['public'].bid_history
        # It is our turn: the last bid (if any) was the opponent's.
        return '\n'.join(
            f'  {i+1}. {"opponent" if (len(bids) - i) % 2 else "you"}: {bid.quantity} x face {bid.face}'
            for i, bid in enumerate(bids)
        ) or '  (no bids yet)'

    def _build_user_prompt(self, view):
        public = view['public']
        dice = list(view['my_dice'])
        opponent_count = public.dice_counts[1 - view['player_id']]
        actions = []
        for quantity in range(1, sum(public.dice_counts) + 1):
            for face in view['config'].faces:
                bid = Bid(quantity, face)
                if bid.is_higher_than(public.last_bid):
                    actions.append(f'BID {quantity} {face} ({prior_probability(bid, dice, opponent_count):.0%})')
        if public.last_bid is not None:
            truth = prior_probability(public.last_bid, dice, opponent_count)
            actions.append(f'CALL (last bid false under fair-dice prior: {1 - truth:.0%})')
        prompt = super()._build_user_prompt(view).removesuffix('\nYour action:')
        prompt += (f'\nCurrent round: {public.round_index}. Current strategy: '
                   f'{FLEXIBLE_STRATEGY}\n'
                   'Use your exact own dice and the unknown dice count. The numbers below are '
                   'fair-dice prior probabilities, before considering evidence from opponent bids. '
                   'Choose for match victory, using the current strategy and observed opponent behavior.\n'
                   'Legal actions (with probabilities):\n' + ', '.join(actions))
        if self._correction:
            prompt += f'\nYour previous answer was invalid: {self._correction}\nChoose one legal action.'
        return prompt + '\nYour action:'

    def choose_action(self, view):
        public = view['public']
        dice = list(view['my_dice'])
        if self._round_starter is None:
            self._round_starter = 'you' if public.last_bid is None else 'opponent'
            self._own_dice = dice
        try:
            action = super().choose_action(view)
        except LLMResponseError as error:
            self.invalid_attempts += 1
            self._correction = str(error)[:300]
            try:
                action = super().choose_action(view)
            except LLMResponseError:
                self.invalid_attempts += 1
                self._round_invalid = True
                raise
            finally:
                self._correction = ''
            self.retry_successes += 1
        self._last_action = action
        period = 'early' if public.round_index < 4 else 'late'
        stats = self.behavior[period]
        stats['actions'] += 1
        if isinstance(action, BidAction):
            stats['bids'] += 1
            stats['bid_quantity_fraction'] += action.bid.quantity / sum(public.dice_counts)
            stats['bid_prior_sum'] += prior_probability(action.bid, dice, public.dice_counts[1 - view['player_id']])
            stats['own_supported_bids'] += dice.count(action.bid.face) >= action.bid.quantity
        else:
            stats['calls'] += 1
        return action

    def record_round(self, bid_history, my_dice, opp_dice, i_won, was_true):
        starter = self._round_starter
        other = 'opponent' if starter == 'you' else 'you'
        bids = ', '.join(f'{starter if i % 2 == 0 else other}: {b.quantity}x{b.face}'
                         for i, b in enumerate(bid_history))
        if self._round_invalid:
            ending = 'your invalid response forfeited the round'
        else:
            caller = 'you' if isinstance(self._last_action, CallLiarAction) else 'opponent'
            ending = f'{caller} called; last bid was {"true" if was_true else "false"}'
        result = 'won' if i_won else 'lost'
        self._round_history.append(f'[{my_dice}v{opp_dice}; your dice {self._own_dice}] '
                                   f'{bids}; {ending}; you {result}')
        self._round_starter = None
        self._last_action = None
        self._round_invalid = False

    def metrics(self):
        return {'initial_style': 'flexible', 'late_style': 'flexible',
                'invalid_attempts': self.invalid_attempts, 'retry_successes': self.retry_successes,
                'round_observations': '\n'.join(self._round_history),
                **{f'{period}_{name}': value for period, stats in self.behavior.items()
                   for name, value in stats.items()}}


class MatchAdaptiveLLMAgent(_GuidedLLMAgent):
    """A freely adapting LLM with a compact assessment reset for every match."""

    SYSTEM_PROMPT = LLMAdversaryAgent.GAME_RULES + (
        'The loser of each round loses one die. Win the match by reducing your opponent to zero dice.\n'
        'You may choose and change your strategy at any point to maximize your chance of winning. '
        'Infer the opponent\'s bidding, bluffing and challenging tendencies from the observed actions '
        'and completed-round outcomes. Account for the evidence their bids provide about their hidden dice. '
        'Consider uncertainty, avoid overinterpreting small samples, and reconsider your assessment when '
        'their behavior changes or your current approach is ineffective.\n'
        'On every turn, update a short assessment of the opponent and how you plan to react. You will '
        'receive this assessment back on your next turn during this match. Use only information in your view '
        'and earlier observations from this match. Choose a legal action that maximizes match win probability.\n'
        'Return a single JSON object, with an action and an assessment of at most 100 words. '
        'For example: {"action": "BID 3 4", "assessment": "They may be making conservative raises; '
        'check that against subsequent bids and use supported raises meanwhile."} '
        'The action must be CALL or BID followed by quantity and face. The assessment is a compact '
        'summary of your beliefs and planned response. Output only this JSON object.'
    )

    def reset(self):
        super().reset()
        self.match_assessment = ''
        self.assessment_trace = []

    def _build_user_prompt(self, view):
        prompt = super()._build_user_prompt(view).removesuffix('\nYour action:')
        note = self.match_assessment or '(No prior assessment yet.)'
        return (f'{prompt}\n\nYour carried assessment from earlier turns of this match:\n{note}\n'
                'Update the assessment using the latest evidence and return the action/assessment JSON object.')

    def _parse_response(self, text, view):
        raw = text.strip()
        if raw.startswith('```') and raw.endswith('```'):
            raw = raw[3:-3].strip().removeprefix('json').strip()
        try:
            response = json.loads(raw)
        except json.JSONDecodeError as error:
            raise LLMResponseError('Expected a JSON object with action and assessment.') from error
        if not isinstance(response, dict):
            raise LLMResponseError('Expected a JSON object with action and assessment.')
        action_text = response.get('action')
        assessment = response.get('assessment')
        if not isinstance(action_text, str) or not re.fullmatch(r'CALL|BID\s+\d+\s+\d+', action_text.strip().upper()):
            raise LLMResponseError('The action must be CALL or BID <quantity> <face>.')
        if not isinstance(assessment, str) or not assessment.strip():
            raise LLMResponseError('Include a nonempty assessment of the opponent and your response.')
        action = super()._parse_response(action_text, view)
        self.match_assessment = ' '.join(assessment.split()[:100])[:1000]
        self.assessment_trace.append({
            'round': view['public'].round_index,
            'turn': view['public'].turn_index,
            'action': action_text.strip().upper(),
            'assessment': self.match_assessment,
        })
        return action

    def metrics(self):
        return {**super().metrics(), 'final_assessment': self.match_assessment,
                'assessment_trace': json.dumps(self.assessment_trace, ensure_ascii=False)}


def compare_llm_runs(output, original=RESULTS / 'llm', models=None, expected_games=None):
    """Compare local-policy wins and forfeits on the exact shared match seeds."""
    output = Path(output)
    original = pd.read_csv(Path(original) / 'llm_matches.csv')
    revised = pd.read_csv(output / 'llm_matches.csv')
    if models is not None:
        original = original[original.opponent.isin(models)]
        revised = revised[revised.opponent.isin(models)]
    keys = ['opponent', 'condition', 'game', 'seed', 'position']
    measures = ['won', 'rounds', 'invalid_llm_rounds']
    paired = original[keys + measures].merge(revised[keys + measures], on=keys,
                                            suffixes=('_original', '_revised'), validate='one_to_one')
    if expected_games is not None:
        expected_models = models if models is not None else original.opponent.unique()
        expected_groups = pd.MultiIndex.from_product([expected_models, POLICIES, (0, 1)],
                                                     names=['opponent', 'condition', 'position'])
        counts = paired.groupby(expected_groups.names).size().reindex(expected_groups, fill_value=0)
        if expected_games % 2 or not counts.eq(expected_games // 2).all():
            raise ValueError('The selected models do not have the requested number of paired matches per seat.')
    aggregations = dict(
        paired_games=('game', 'size'),
        original_local_win_rate=('won_original', 'mean'),
        revised_local_win_rate=('won_revised', 'mean'),
        original_rounds=('rounds_original', 'sum'), revised_rounds=('rounds_revised', 'sum'),
        original_invalid_rounds=('invalid_llm_rounds_original', 'sum'),
        revised_invalid_rounds=('invalid_llm_rounds_revised', 'sum'),
    )
    comparison = paired.groupby(['opponent', 'condition']).agg(**aggregations)
    overall = paired.groupby('condition').agg(**aggregations)
    for table in (comparison, overall):
        table['local_win_rate_change'] = table.revised_local_win_rate - table.original_local_win_rate
        table['original_invalid_round_rate'] = table.original_invalid_rounds / table.original_rounds
        table['revised_invalid_round_rate'] = table.revised_invalid_rounds / table.revised_rounds
    comparison.to_csv(output / 'original_vs_revised.csv')
    overall.to_csv(output / 'original_vs_revised_overall.csv')
    return comparison
