"""Count real RP4 executions at the only nonempty factory dispatch boundary."""
from copy import deepcopy
from dataclasses import replace
from formal_benchmark.common import execute_assignment, export_feedback
from formal_benchmark.f4_adapters import lower_frozen
from formal_benchmark.unified import check_result
from lower.f3_release_policy import FEATURE_VERSION


class Exhausted(Exception):
    """Only this exception may stop a rollout without admitting its result."""


def pairs(result):
    return tuple(map(tuple, result['schedule']['assignments']['order_to_factory']))


class Search:
    def __init__(self, instance, lower, sha, limits, *, reuse=False):
        self.instance, self.lower, self.sha = instance, lower, sha
        self.max_plans, self.max_calls = limits
        self.cache = {} if reuse else None
        self.calls = []
        self.plans = []
        self.steps = []
        self.hits = 0
        self.stop = 'complete'

    def key(self, p):
        return (p.digest, p.factories[0].id, tuple(o.id for o in p.orders),
                p.time_upper_bound, self.sha, 'f4.lower_frozen/v1', FEATURE_VERSION)

    def guard(self):
        if len(self.calls) >= self.max_calls or len(self.plans) >= self.max_plans:
            self.stop = 'calls' if len(self.calls) >= self.max_calls else 'plans'
            raise Exhausted(self.stop)

    def local(self, p):
        self.guard()
        k = self.key(p)
        if self.cache is not None and k in self.cache:
            self.hits += 1
            return deepcopy(self.cache[k])
        self.calls.append(k)
        result = lower_frozen(self.lower, p)
        if self.cache is not None:
            self.cache[k] = deepcopy(result)
        return result

    def evaluate(self, partial, assignment):
        self.guard()
        feedback = execute_assignment(partial, assignment, self.local)
        if len(partial.orders) == len(self.instance.orders):
            # Match F3TrialEnv.step final digest conversion, including the
            # recomputed subset bound during MAPPO execution.
            full = replace(feedback, schedule=replace(
                feedback.schedule, instance_digest=self.instance.digest))
            result = export_feedback(full)
            check_result(self.instance, result)
            self.plans.append(result)
        return feedback

    def stats(self):
        n = len(self.calls)
        return dict(plans=len(self.plans), calls=n, hits=self.hits,
                    hit_rate=self.hits / max(1, self.hits+n), stop=self.stop)
