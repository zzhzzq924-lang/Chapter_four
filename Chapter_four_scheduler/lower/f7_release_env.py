"""F7 physical-clock rewards only; unchanged ReleaseStationEnv transitions."""
import math
from .f3_release_env import ReleaseStationEnv

class F7ReleaseStationEnv(ReleaseStationEnv):
    def reset(self):
        self.reward_total=0.;self._f7_observation_cache=None
        return super().reset()
    def observe(self):
        key=(self.event_env.state_version,self.cursor,self.round_started)
        cached=getattr(self,'_f7_observation_cache',None)
        if cached is None or cached[0]!=key:
            cached=(key,super().observe());self._f7_observation_cache=cached
        return cached[1]
    def step(self,action):
        original,done,info=super().step(action)
        dt=info['next_time']-info['time']
        if dt<0:raise AssertionError('Clock regressed')
        reward=-dt/self.reward_scale
        info.update(reward_original=original,reward=reward,reward_f7=reward,physical_step=bool(action or dt>0))
        # Parent decisions contains this same mutable info object.
        self.decisions[-1].update(info);self.reward_total+=reward
        if done and not math.isclose(self.reward_total,-self.event_env.now/self.reward_scale,abs_tol=1e-6):
            raise AssertionError('Lower rewards do not telescope to negative Cmax')
        return reward,done,info
