# F1 source audit

- GA: `formal_benchmark/algorithms/ga.py`, genuine uniform crossover, mutation, elitism, common RandomKeyDecoder/EventEnv.
- DE: `formal_benchmark/algorithms/de.py`, vendored SciPy differential_evolution snapshot.
- DQN: `formal_benchmark/algorithms/dqn.py`, ordinary Tianshou DQN (`is_double=False`), non-dueling CandidateQ.
- D3QN: `formal_benchmark/algorithms/d3qn.py`, Tianshou Double DQN plus CandidateDuelingQ.
- PPO-IPPO: `formal_benchmark/algorithms/ippo.py`, local candidate pooled critic; no GlobalEntities/central critic.
- Discrete SAC: `formal_benchmark/algorithms/discrete_sac.py`, masked categorical actor, twin critics, target critics and learned alpha.
- PPO-MAPPO: approved B0 QualityMAPPO lower checkpoint plus H2 FeedbackPolicy upper; lower SHA recorded per seed.

All adapters use real EventEnv and `validation.consistency.check_schedule`; no historical test scores are reused.
