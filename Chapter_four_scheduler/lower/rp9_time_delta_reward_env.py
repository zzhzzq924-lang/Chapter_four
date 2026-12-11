"""Only the temporal allocation of the original terminal reward changes."""
from .quality import QualityStationEnv

class TimeDeltaRewardEnv(QualityStationEnv):
    feature_version = QualityStationEnv.feature_version
    def step(self, action):
        reward, done, info = super().step(action)
        # EventEnv time advances only on a real completion/release event.
        delta = float(info['next_time'] - info['time'])
        info['terminal_reward'] = reward
        info['reward_mode'] = 'time_delta'
        info['reward'] = -delta / self.reward_scale
        return info['reward'], done, info
