"""F7 upper prefix-Cmax potential difference, including negative increments."""
import math
from .f3_trial_env import F3TrialEnv

def prefix_reward(old_C,new_C,scale):return -(new_C-old_C)/scale

class F7TrialEnv(F3TrialEnv):
    def reset(self):
        self.reward_log=[];self.reward_total=0.
        return super().reset()
    def step(self,action):
        old_C=max((v['Cmax'] for v in self.partial.values()),default=0)
        obs,original,done,feedback=super().step(action)
        new_C=max((v['Cmax'] for v in self.partial.values()),default=0)
        reward=prefix_reward(old_C,new_C,self.reward_scale)
        self.reward_log.append(dict(old_C=old_C,new_C=new_C,delta_C=new_C-old_C,reward=reward,
                                    reward_original=original,terminal=done))
        self.reward_total+=reward
        if done and (new_C!=feedback.Cmax or not math.isclose(self.reward_total,-feedback.Cmax/self.reward_scale,abs_tol=1e-6)):
            raise AssertionError('Upper reward telescope mismatch')
        return obs,reward,done,feedback
