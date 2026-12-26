from math import comb

import numpy as np


class HistoryObservationEncoder:
    """
    Shared Logic for converting game data into a flat vector for the Neural Network.
    Used by both the Training Env (God View) and the Inference Agent (Player View).
    Encodes the Game State + The Trajectory (History) of the current round as a single vecctor.
    This architecture choice—a Flattened Sliding Window (or "Time-Delay Embedding")-is a standard method to
    enable simple Feed-Forward Networks (MLPs) to process temporal data 
    without the complexity of Recurrent Neural Networks (RNNs).
    
    The observation vector is composed of:
    1. Static Features: My Hand, Total Dice, Opponent Dice Count.
    2. Sequence History: The last N actions taken in the round (by anyone).
    
    Each action in history is encoded as a vector of 4 values:
    [Is_My_Action, Action_Type, Bid_Quantity, Bid_Face]
    
    If History Length is 10, and each action is 4 floats, the history part is 40 floats.
    """
    def __init__(self, game_config=None, total_dice=None, history_len=10, bid_probabilities=False):
        # Support both game_config object and direct total_dice parameter
        if game_config is not None:
            self.max_dice = game_config.total_dice if hasattr(game_config, 'total_dice') else 5
            self.num_players = game_config.num_players if hasattr(game_config, 'num_players') else 2
        elif total_dice is not None:
            self.max_dice = total_dice
            self.num_players = 2  # Default fallback
        else:
            self.max_dice = 5  # Default fallback
            self.num_players = 2  # Default fallback
            
        self.history_len = history_len
        
        # --- Normalization Constants ---
        # Max bid = total dice in game (num_players * dice_per_player)
        self.max_bid_qty = self.max_dice * self.num_players  # Must match env.py action space 
        
        # --- Dimensions ---
        # 1. My Hand: 6 faces
        # 2. Game Context: 3 floats
        # 3. History: history_len * 4 features
        self.obs_dim = 6 + 3 + (self.history_len * 4)
        self.bid_probabilities = bid_probabilities
        if self.bid_probabilities:
            self.obs_dim += self.max_bid_qty * 6 + 1
            self._quantities = np.arange(1, self.max_bid_qty + 1)[:, None]
            self._tails = {
                probability: np.array([
                    [sum(comb(n, k) * probability**k * (1 - probability)**(n - k)
                         for k in range(required, n + 1))
                     for required in range(self.max_bid_qty + 1)]
                    for n in range(self.max_bid_qty + 1)
                ], dtype=np.float32)
                for probability in (1 / 6, 1 / 3)
            }
        
        # Buffer to store the raw history of the current round
        self.history_buffer = []

    def reset(self):
        """Clears the history buffer for a new round."""
        self.history_buffer = []

    def add_event(self, player_id, action, agent_id):
        """Adds an action to the history buffer.
        
        Args:
            player_id: ID of the player who took the action
            action: The action object (BidAction or CallLiarAction)
            agent_id: ID of the RL agent (to determine if this is "my" action)
        """
        is_me = 1.0 if player_id == agent_id else 0.0
        
        action_type = type(action).__name__
        if action_type == "BidAction":
            is_bid = 1.0
            qty = action.bid.quantity / self.max_bid_qty
            face = action.bid.face / 6.0
        else: # CallLiarAction
            is_bid = 0.0
            qty = 0.0
            face = 0.0
            
        features = [is_me, is_bid, qty, face]
        self.history_buffer.append(features)

    def encode(self, hand_dict, my_dice_count, opp_dice_count, ones_wild=False):
        """
        Generates the full numpy observation vector.
        Accepts generic counts to support both Training (God view) and Inference (Player view).
        
        Args:
            hand_dict: Dictionary mapping face (1-6) -> count
            my_dice_count: Number of dice I have
            opp_dice_count: Number of dice opponent has
        """
        # 1. My Hand (6 floats)
        hand_vec = np.zeros(6, dtype=np.float32)
        for f, count in hand_dict.items():
            if 1 <= f <= 6:
                hand_vec[f-1] = count / self.max_dice
        
        # 2. Context (3 floats)
        total_dice = (my_dice_count + opp_dice_count)
        context_vec = np.array([
            my_dice_count / self.max_dice,
            opp_dice_count / self.max_dice, 
            total_dice / self.max_dice
        ], dtype=np.float32)
        
        # 3. History (history_len * 4 floats)
        hist_vec = np.zeros((self.history_len, 4), dtype=np.float32)
        
        if self.history_buffer:
            recent = self.history_buffer[-self.history_len:]
            start_idx = self.history_len - len(recent)
            hist_vec[start_idx:, :] = np.array(recent, dtype=np.float32)
            
        hist_flat = hist_vec.flatten()
        
        parts = [hand_vec, context_vec, hist_flat]
        if self.bid_probabilities:
            # Prior probability that each potential bid is true, using only
            # private dice and the public count of unknown fair dice.
            known = np.array([hand_dict.get(face, 0) for face in range(1, 7)])
            if ones_wild:
                known[1:] += known[0]
            required = np.clip(self._quantities - known, 0, self.max_bid_qty)
            unknown = min(opp_dice_count, self.max_bid_qty)
            probs = self._tails[1 / 6][unknown, required]
            if ones_wild:
                probs[:, 1:] = self._tails[1 / 3][unknown, required[:, 1:]]
            last_probability = 0.0
            if self.history_buffer and self.history_buffer[-1][1] == 1.0:
                _, _, quantity, face = self.history_buffer[-1]
                q = int(round(quantity * self.max_bid_qty))
                f = int(round(face * 6))
                if 1 <= q <= self.max_bid_qty and 1 <= f <= 6:
                    last_probability = probs[q - 1, f - 1]
            parts.extend([probs.ravel(), np.array([last_probability], dtype=np.float32)])
        return np.concatenate(parts).astype(np.float32)

    @property
    def shape(self):
        return (self.obs_dim,)