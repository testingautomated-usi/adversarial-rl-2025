import numpy as np
## Parameters

number_of_episodes = 2000
#e_single = 'intersection-v0'
e_single = 'intersection-v0'
e = 'intersection-multi-agent-v0'
#model = '../models/intersection_ego_attention_8h.json'
model = '../models/baseline.json'
factor = 2.0
folder = None
record_all = False
maxlen_queue = 100
display = True
option = 'zero'
repetitions = 2

## Env configuration
single_env = {
     'duration': 20,
     'destination': ["o1"],
     'origin_lane': [0,1],
     'action': {'lateral': False,
            'longitudinal': True,
            'target_speeds': [0,2.0, 4.5, 7.0, 9],
            #'target_speeds': [0, 4.5, 9],
            'type': 'DiscreteMetaAction'},
    "initial_vehicle_count": 4,
    'seed' : None,
    "spawn_probability": 0.5,
    "challenger_route" : [1,1], 
    }
'''
single_env = {
                "duration" : 30,
                "controlled_vehicles": 1,
                "action": {
                "type" :  "NoAction"
                },
            }
'''
multi_env = {
     "duration":20, #30 before
     "collision_reward": 0,
     "destination" : ["o1", "o3"],
     "origin_lane" : [0, 1],
     "observation": {
        "type": "MultiAgentObservation",
        "observation_config": {
            "type": "Kinematics",
            "vehicles_count": 15,
            "features": ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"],
            "features_range": {
                "x": [-100, 100],
                "y": [-100, 100],
                "vx": [-20, 20],
                "vy": [-20, 20]
            },
            "absolute": True,
            #"order": "shuffled",
        },
     },
        "action": {
                    "type": "MultiAgentAction",
                    "action_config": {
                        "type": "DiscreteMetaAction",
                        "lateral": False,
                        "longitudinal": True,
                        "target_speeds": [0,2.0, 4.5, 7.0, 9],
                        #"target_speeds": [0, 4.5, 9],
                    },
        },
     "seed" :None,
     "initial_vehicle_count": 4,
     "spawn_probability": 0.5,
     }

rt_env = {
     "duration":20, #30 before
     #"collision_reward": 0,
     "destination" : ["o1", "o3"],
     "origin_lane" : [0, 1],
     "observation": {
        "type": "MultiAgentObservation",
        "observation_config": {
            "type": "Kinematics",
            "vehicles_count": 15,
            "features": ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"],
            "features_range": {
                "x": [-100, 100],
                "y": [-100, 100],
                "vx": [-20, 20],
                "vy": [-20, 20]
            },
            "absolute": True,
            #"order": "shuffled",
        },
     },
        "action": {
                    "type": "MultiAgentAction",
                    "action_config": {
                        "type": "DiscreteMetaAction",
                        "lateral": False,
                        "longitudinal": True,
                        #"target_speeds": [0,2.0, 4.5, 7.0, 9],
                        "target_speeds": [0, 4.5, 9],
                    },

        },
        "initial_vehicle_count": 4,
        "spawn_probability": 0.5,
     
     }

## Agents

#bottom to left

#ego_list_bottom = ['./out/IntersectionEnv/DQNAgent/run_20250529-181740_82341/checkpoint-best.tar',]

ego_list = [
           './out/IntersectionEnv/DQNAgent/run_20250611-011227_61546/checkpoint-best.tar',]


#best_ego_left = './out/IntersectionEnv/DQNAgent/run_20250526-183025_47728/checkpoint-best.tar'
#best_ego_straight = './out/IntersectionEnv/DQNAgent/run_20250526-135235_45832/checkpoint-best.tar'


best_ego_left_list = ['./out/IntersectionEnv/DQNAgent/run_20250618-160327_64850/checkpoint-best.tar',
                      './out/IntersectionEnv/DQNAgent/run_20250618-161604_64850/checkpoint-best.tar',
                 ]
best_ego_straight_list = ['./out/IntersectionEnv/DQNAgent/run_20250618-160503_65328/checkpoint-best.tar',
                          './out/IntersectionEnv/DQNAgent/run_20250618-161719_65328/checkpoint-best.tar',
                     ]

adv_list = ['./out/MultiAgentIntersectionEnv/DQNAgent/run_20250616-205836_52549/checkpoint-best.tar',
            ]
best_adv = './out/MultiAgentIntersectionEnv/DQNAgent/run_20250616-205836_52549/checkpoint-best.tar'
best_retrained_ego = './out/MultiAgentIntersectionEnv/DQNAgent/run_20250616-220953_54051/checkpoint-best.tar'


## folders

train_agent_1_folder = './train_agent_1/'
test_agent_1_folder = './test_agent_1/'
train_agent_2_folder = './train_agent_2/'
test_agent_2_folder = './test_agent_2/'
retrain_agent_1_folder = './retrain_agent_1/'
random_agent_2_folder = './random_agent_2/' 