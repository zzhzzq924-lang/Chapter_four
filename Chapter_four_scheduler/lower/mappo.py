"""Parameter-sharing MAPPO using the inherited U1/RP1 PPO.update verbatim.

One sequential team trajectory, with workstation IDs and actual event times.
Each local decision receives its conditional old log-prob and the contemporaneous
global state. gamma=1 gives identical terminal team return to every microstep;
no per-agent duplicated terminal rewards or per-round time discount.
"""

from dataclasses import dataclass, field
from upper.ppo import PPO, Memory
from .policy import StationPolicy, pack_observation


class MAPPO(PPO):
    def __init__(self, model_paras, train_paras):
        if train_paras.get('advantage_mode') != 'fixed_active_normalized':
            raise ValueError('L1 uses detached active-decision advantages')
        super().__init__(model_paras, train_paras, policy_class=StationPolicy)


@dataclass
class MultiAgentMemory(Memory):
    agent_ids: list = field(default_factory=list)
    times: list = field(default_factory=list)
    next_times: list = field(default_factory=list)
    episode_ids: list = field(default_factory=list)

    def add_transition(self, local, central, mask, action, logprob, info, episode_id):
        self.add(pack_observation(local, central), mask, action, logprob, info['reward'], info['terminal'])
        self.agent_ids.append(info['agent_id'])
        self.times.append(info['time'])
        self.next_times.append(info['next_time'])
        self.episode_ids.append(episode_id)
