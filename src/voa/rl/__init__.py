"""Stage 2: learned screening policies (recurrent PPO) on the batched simulator.

- ``features``: what the agent sees (operational records only; no roster counts, no latent state);
- ``agent``: recurrent actor-critics for the cadence and allocation tasks, and the policy that runs
  one inside ``fastsim.simulate``;
- ``ppo``: training, validation checkpoints and evaluation;
- ``settings``: the Stage 2 settings, prices, oracle points and seeds;
- ``tasks``: the settings' scenario banks and the worker used by ``scripts/rl_map.py``;
- ``compare``: the comparison at equal spend with Stage 1's classes (``scripts/rl_compare.py``).

``features``, ``agent``, ``ppo`` and ``tasks`` need PyTorch (the ``rl`` extra); ``settings`` and
``compare`` need only NumPy. The rest of ``voa`` does not import this package.
"""

TORCH_VERSION = "2.15.0"  # the release the Stage 2 runs used (CPU build)
