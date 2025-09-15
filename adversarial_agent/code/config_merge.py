number_of_episodes = 2000
#e_single = 'intersection-v0'
e_single= 'merge-v0'
model = '../models/dqn.json'
factor = 2
folder = None
record_all = False
maxlen_queue = 100
display = True
option = 'zero'
repetitions = 10
budget = 50

single_env = {"observation": {
      "type": "Kinematics",
      "features": ["presence", "x", "y", "vx", "vy"],
      "features_range": {
            "x": [-1200, 1200],
      },
      "absolute": True,
      "normalize" : True,
      "see_behind": True,
      
  },
    "train_phase": "regular",
  
  }

multi_env = {
            "controlled_vehicles": 2,
             "observation": {
                "type": "MultiAgentObservation",
                "observation_config": {
                    "type": "Kinematics",
                    "see_behind": True,
                    "absolute": True,
                    "features": ["presence", "x", "y", "vx", "vy"],
                    "features_range": {
                        "x": [-1200, 1200],
                    },
                },
            },
            "action": {
                    "type": "MultiAgentAction",
                    "action_config": {
                        "type": "DiscreteMetaAction",
                    },
        },
            #'duration': 17,
            "collision_reward": 0,
            "reward_vehicle": "adversarial"
            }

rt_env = {
            "controlled_vehicles": 2,
             "observation": {
                "type": "MultiAgentObservation",
                "observation_config": {
                    "type": "Kinematics",
                    "see_behind": True,
                    "absolute": True,
                    "features": ["presence", "x", "y", "vx", "vy"],
                    "features_range": {
                        "x": [-1200, 1200],
                    },
                },
            },
            "action": {
                    "type": "MultiAgentAction",
                    "action_config": {
                        "type": "DiscreteMetaAction",
                    },
        },
            #'duration': 17,
            "collision_reward": -1,
            "reward_vehicle": "ego"
            }

#merge agents
ego_merge_list = [
"./out/MergeEnv/DQNAgent/run_20250720-211832_399326/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250720-212513_399326/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250720-213146_399326/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250720-213817_399326/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250720-214448_399326/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250720-215116_399326/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250720-215753_399326/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250720-220415_399326/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250720-221037_399326/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250720-221710_399326/checkpoint-final.tar",
]

#regular agents
ego_regular_list = [
"./out/MergeEnv/DQNAgent/run_20250721-095417_520211/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250721-100117_520211/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250721-100813_520211/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250721-101502_520211/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250721-102136_520211/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250721-102811_520211/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250721-103446_520211/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250721-104120_520211/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250721-104752_520211/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250721-105432_520211/checkpoint-final.tar",
]

best_ego_merge = './out/MergeEnv/DQNAgent/run_20250720-212513_399326/checkpoint-final.tar'


#best_ego_regular = './out/MergeEnv/DQNAgent/run_20250721-102811_520211/checkpoint-final.tar'

adv_list = [
"./out/MergeEnv/DQNAgent/run_20250721-234312_602198/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250721-235008_602198/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250721-235706_602198/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250722-000356_602198/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250722-001053_602198/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250721-234245_601659/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250721-234950_601659/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250721-235655_601659/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250722-000359_601659/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250722-001106_601659/checkpoint-final.tar",
]
#           './out/MergeEnv/DQNAgent/run_20250721-231428_597120/checkpoint-final.tar',]
#           './out/MergeEnv/DQNAgent/run_20250622-115650_92697/checkpoint-final.tar',
#           './out/MergeEnv/DQNAgent/run_20250622-120529_92697/checkpoint-final.tar',]


best_adv = './out/MergeEnv/DQNAgent/run_20250721-234950_601659/checkpoint-final.tar'

second_best_adv = './out/MergeEnv/DQNAgent/run_20250721-234312_602198/checkpoint-final.tar'
'''
trained_adv_list = [
           './out/MergeEnv/DQNAgent/run_20250625-160047_4592/checkpoint-final.tar',]
#           './out/MergeEnv/DQNAgent/run_20250623-153707_98984/checkpoint-best.tar',
#           './out/MergeEnv/DQNAgent/run_20250623-154510_98984/checkpoint-best.tar',]
'''
retrained_ego_list = [
"./out/MergeEnv/DQNAgent/run_20250722-141105_781916/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250722-141811_781916/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250722-142520_781916/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250722-143219_781916/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250722-143922_781916/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250722-144629_781916/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250722-145332_781916/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250722-150031_781916/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250722-150731_781916/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250722-151428_781916/checkpoint-final.tar",
]

best_retrained_ego = ["./out/MergeEnv/DQNAgent/run_20250722-151428_781916/checkpoint-final.tar"]

random_retrained_ego_list = [
"./out/MergeEnv/DQNAgent/run_20250722-193648_897061/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250722-194340_897061/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250722-195034_897061/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250722-195726_897061/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250722-200417_897061/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250722-201111_897061/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250722-201803_897061/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250722-202455_897061/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250722-203145_897061/checkpoint-final.tar",
"./out/MergeEnv/DQNAgent/run_20250722-203840_897061/checkpoint-final.tar",
]

best_random_retrained_ego = ["./out/MergeEnv/DQNAgent/run_20250722-194340_897061/checkpoint-final.tar",]