import gymnasium as gym
import numpy as np
from gymnasium import spaces
from typing import Any, Dict, Tuple

class MaskAction(gym.ActionWrapper):
    def __init__(self, env):
        super().__init__(env)

        self._action_const = self.env._action_const
        n_state = len(self.env.main_states)

        self._action_const["last_trans"] =  len(self._action_const["trans_to_idx"])
        self._action_const["grouped_trans"] = [[i for i, p in enumerate(self._action_const["trans_to_idx"]) if p[0] == idx] for idx in range(n_state)]
        self._action_const["max_changeable"] = self.env.scale_max - self.env.scale_min+1
        self._action_const["action_space_size"] = self._action_const["max_changeable"] * len(self._action_const["trans_to_idx"]) + 1 # +1 action do nothing
        self._action_mask = np.ones(self._action_const["action_space_size"], dtype=bool).tolist()
            
        nvec = self._action_const["action_space_size"]
            
        self._action_mask = np.array(self._action_mask)
        self.action_space = spaces.MultiDiscrete(nvec)

    def _decode_action_idx(self, action_idx) -> Tuple[int, Tuple[int, int]]:
        action_idx = int(action_idx)
        _action_const = self._action_const
        num_container = action_idx % _action_const["max_changeable"] + 1
        trans_idx = action_idx // _action_const["max_changeable"]

        if trans_idx == _action_const["last_trans"]:
            return (0, (0, 0))
        return (num_container, _action_const["trans_to_idx"][trans_idx])
        
    def action_masks(self) -> np.ndarray:
        self._action_mask[:] = True

        _action_const = self._action_const
        for state in range(len(self.env.main_states)):
            trans_idxs = _action_const["grouped_trans"][state]
            running_cnt = self.env._container_state[-1, state]
            for trans_idx in trans_idxs:
                start_idx = trans_idx*_action_const["max_changeable"] + running_cnt
                end_idx = (trans_idx+1)*_action_const["max_changeable"]
                self._action_mask[start_idx:end_idx] = False
                
        return self._action_mask
