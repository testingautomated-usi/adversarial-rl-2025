import highway_env
from gymnasium.envs.registration import register

register(
    id='highwayMA-v0',
    entry_point = 'highway_env.envs:HighwayEnvMA',
)

# merge_env.py
register(
    id='merge-v0',
    entry_point='highway_env.envs:MergeEnv',
)


# roundabout_env.py
register(
    id='roundabout-v0',
    entry_point='highway_env.envs:RoundaboutEnv',
)

