import gymnasium as gym
import highway_env
from gymnasium.envs.registration import register
from matplotlib import pyplot as plt
import pprint

config_11 = {
  "controlled_vehicles" : 1,
  "observation": {
      "type": "Kinematics",
      "features": ["id", "x", "y", "vx", "vy"],
      "absolute": True,
      "normalize" : True,
  },
	  "lanes_count" : 2,
	  "vehicles_count": 1,
}

config_ma_2 = {
    "controlled_vehicles" : 2,
    "action": {
        "type": "MultiAgentAction",
        "action_config": {
            "type": "DiscreteMetaAction",
        },
    },
  "observation": {
        "type": 'MultiAgentObservation',
        "observation_config": {
            "type": "Kinematics",
            "features": ["id", "x", "y", "vx", "vy"],
            "absolute": True,
            "normalize" : True,
        }  
  },
  	"lanes_count" : 2,
	"vehicles_count": 0,
	"ego_spacing": 0.2,
}

register(
    id='highwayMA-v0',
    entry_point = 'highway_env.envs:HighwayEnvMA',
)

env = gym.make('highwayMA-v0', render_mode='rgb_array')
env.configure(config_ma_2)
pprint.pprint(env.config)
#env.config['lanes_count'] = 2
#env.config['vehicles_count'] = 1

env.reset()
for _ in range(100):
    #action = env.action_type.actions_indexes["IDLE"]
    obs, reward, done, truncated, info = env.step((1,1))
    print(obs)
    env.render()

    plt.imshow(env.render())
    plt.show()