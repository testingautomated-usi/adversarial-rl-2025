## Parameters

number_of_episodes = 2000
e = 'highwayMA-v0'
model = '../models/dqn.json'
factor = 0.5
folder = None
record_all = False
maxlen_queue = 100
display = True
option = 'zero'
repetitions = 10
budget = 50


config_11 = {
  "controlled_vehicles" : 1,
  "observation": {
      "type": "Kinematics",
      "features": ["presence", "x", "y", "vx", "vy"],
      "features_range": {
            "x": [-1200, 1200],
      },
      "absolute": True,
      "normalize" : True,
      "see_behind": True,
  },
      "lanes_count" : 3,
      "vehicles_count": 3,
      "duration": 30,
      "normalize_reward": True,
      "collision_reward": -1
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
            "features": ["presence", "x", "y", "vx", "vy"],
            "features_range": {
            "x": [-1200, 1200],
            },
            "absolute": True,
            "normalize" : True,
            "see_behind": True,
        }  
  },
  "lanes_count" : 3,
  "vehicles_count": 2,
  "reward_vehicle" : 'adversarial',
  "duration": 30,
  "collision_reward": 0,
"normalize_reward": True,
"ego_spacing" : [0.5,2.0],
"simulation_frequency" : 15,
"delta" : 0.0025,
}


config_rt = {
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
            "features": ["presence", "x", "y", "vx", "vy"],
            "features_range": {
            "x": [-1200, 1200],
            },
            "absolute": True,
            "normalize" : True,
            "see_behind": True,
        }  
  },
  "lanes_count" : 3,
  "vehicles_count": 2,
  "reward_vehicle" : 'ego',
  "duration": 30,
  "collision_reward": -1,
"normalize_reward": True,
"ego_spacing" : [0.5,2.0],
"simulation_frequency" : 15,
"delta" : 0.0025,
}

ego_list =[ "./out/HighwayEnvMA/DQNAgent/run_20250716-222145_2466157/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250716-222839_2466157/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250716-223535_2466157/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250716-224229_2466157/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250716-224927_2466157/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250716-225624_2466157/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250716-230323_2466157/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250716-231019_2466157/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250716-231716_2466157/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250716-232425_2466157/checkpoint-best.tar",]


best_ego = ["./out/HighwayEnvMA/DQNAgent/run_20250716-223535_2466157/checkpoint-best.tar",]
"""
adv_list = [  
"./out/HighwayEnvMA/DQNAgent/run_20250702-181024_377453/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250702-181419_377453/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250702-181821_377453/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250702-182210_377453/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250702-182602_377453/checkpoint-best.tar",
]
"""
adv_list = [
#"./out/HighwayEnvMA/DQNAgent/run_20250717-110109_2592764/checkpoint-best.tar",
#"./out/HighwayEnvMA/DQNAgent/run_20250717-110533_2592764/checkpoint-best.tar",
#./out/HighwayEnvMA/DQNAgent/run_20250717-110957_2592764/checkpoint-best.tar",
#"./out/HighwayEnvMA/DQNAgent/run_20250717-111417_2592764/checkpoint-best.tar",
#"./out/HighwayEnvMA/DQNAgent/run_20250717-111841_2592764/checkpoint-best.tar",
#"./out/HighwayEnvMA/DQNAgent/run_20250717-112252_2592764/checkpoint-best.tar",
#"./out/HighwayEnvMA/DQNAgent/run_20250717-112706_2592764/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250717-113114_2592764/checkpoint-best.tar",
#"./out/HighwayEnvMA/DQNAgent/run_20250717-113525_2592764/checkpoint-best.tar",
#"./out/HighwayEnvMA/DQNAgent/run_20250717-113952_2592764/checkpoint-best.tar",
]


best_adv = ["./out/HighwayEnvMA/DQNAgent/run_20250717-113114_2592764/checkpoint-best.tar"]


retrained_ego_list = [ 
"./out/HighwayEnvMA/DQNAgent/run_20250718-194436_54600/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250718-195803_54600/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250718-201126_54600/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250718-202538_54600/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250718-203853_54600/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250718-205241_54600/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250718-210631_54600/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250718-212030_54600/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250718-213355_54600/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250718-214630_54600/checkpoint-best.tar",
]

best_retrained_ego = ["./out/HighwayEnvMA/DQNAgent/run_20250718-205241_54600/checkpoint-best.tar"]

second_best_adv = ["./out/HighwayEnvMA/DQNAgent/run_20250717-110957_2592764/checkpoint-best.tar"]

random_retrained_ego_list = ["./out/HighwayEnvMA/DQNAgent/run_20250720-170000_367346/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250720-170731_367346/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250720-171442_367346/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250720-172220_367346/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250720-172923_367346/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250720-173657_367346/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250720-174419_367346/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250720-175121_367346/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250720-175901_367346/checkpoint-best.tar",
"./out/HighwayEnvMA/DQNAgent/run_20250720-180640_367346/checkpoint-best.tar",]

best_random_retrained_ego = ["./out/HighwayEnvMA/DQNAgent/run_20250720-172923_367346/checkpoint-best.tar"]