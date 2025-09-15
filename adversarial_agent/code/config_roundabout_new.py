## Parameters

number_of_episodes = 20
e_single = 'roundabout-v0'
model = '../models/dqn.json'
factor = 2.0
folder = None
record_all = False
maxlen_queue = 100
display = True
option = 'zero'
repetitions = 1
budget = 50

single_env = {"incoming_vehicle_destination": 2,
"observation": {
                    "type": "Kinematics",
                    "absolute": True,
                    "features_range": {
                        "x": [-100, 100],
                        "y": [-100, 100],
                        "vx": [-15, 15],
                        "vy": [-15, 15],
                    },              
              "include_obstacles": False,
              "see_behind" : True,
              },
"action": {
                "type": "DiscreteMetaAction",
                "target_speeds": [2, 8, 16]
            },
"high_speed_reward": 1.0,
}

multi_env = {
            "controlled_vehicles":2,
             "observation": {
                "type": "MultiAgentObservation",
                "observation_config": {
                    "type": "Kinematics",
                    "absolute": True,
                    "features_range": {"x": [-100, 100], "y": [-100, 100], "vx": [-15, 15], "vy": [-15, 15]},
                    "include_obstacles": False,
                    "see_behind" : True,
                },
            },
            "action": {
                    "type": "MultiAgentAction",
                    "action_config": {
                        "type": "DiscreteMetaAction",
                        "target_speeds": [2, 8, 16],
                    },
        },
            "collision_reward": 0,
            "reward_vehicle" : "adversarial",
            "high_speed_reward": 1.0,
            "screen_width": 1000,  # [px] width of the pygame window
        "screen_height": 1000,  # [px] height of the pygame window
        "show_trajectory": False,
            }


rt_env = {
            "controlled_vehicles":2,
             "observation": {
                "type": "MultiAgentObservation",
                "observation_config": {
                    "type": "Kinematics",
                    "absolute": True,
                    "features_range": {"x": [-100, 100], "y": [-100, 100], "vx": [-15, 15], "vy": [-15, 15]},
                    "include_obstacles": False,
                    "see_behind" : True,
                },
            },
            "action": {
                    "type": "MultiAgentAction",
                    "action_config": {
                        "type": "DiscreteMetaAction",
                        "target_speeds": [2, 8, 16],
                    },
        },
            "collision_reward": -1,
            "high_speed_reward": 1.0,
            }

'''
ego_list = [
'./out/RoundaboutEnv/DQNAgent/run_20250807-223938_1386473/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250807-225310_1386473/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250807-230653_1386473/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250807-232120_1386473/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250807-233550_1386473/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250807-224434_1390372/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250807-225829_1390372/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250807-231255_1390372/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250807-232722_1390372/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250807-234159_1390372/checkpoint-best.tar',

]
'''

ego_list = [
    #'./out/RoundaboutEnv/DQNAgent/run_20250807-224434_1390372/checkpoint-best.tar',
    #'./out/RoundaboutEnv/DQNAgent/run_20250807-232120_1386473/checkpoint-best.tar',
    #'./out/RoundaboutEnv/DQNAgent/run_20250807-233550_1386473/checkpoint-best.tar',
    './out/RoundaboutEnv/DQNAgent/run_20250807-223938_1386473/checkpoint-best.tar',
    './out/RoundaboutEnv/DQNAgent/run_20250807-225310_1386473/checkpoint-best.tar',
    './out/RoundaboutEnv/DQNAgent/run_20250807-230653_1386473/checkpoint-best.tar',
    './out/RoundaboutEnv/DQNAgent/run_20250807-225829_1390372/checkpoint-best.tar',
    './out/RoundaboutEnv/DQNAgent/run_20250807-231255_1390372/checkpoint-best.tar',
    './out/RoundaboutEnv/DQNAgent/run_20250807-232722_1390372/checkpoint-best.tar',
    './out/RoundaboutEnv/DQNAgent/run_20250807-234159_1390372/checkpoint-best.tar',
]

best_ego = './out/RoundaboutEnv/DQNAgent/run_20250807-224434_1390372/checkpoint-best.tar'

adv_list = [
'./out/RoundaboutEnv/DQNAgent/run_20250810-002406_1623489/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250810-003659_1623489/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250810-005119_1623489/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250810-010500_1623489/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250810-011912_1623489/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250810-013204_1623489/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250810-014622_1623489/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250810-020002_1623489/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250810-021356_1623489/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250810-022701_1623489/checkpoint-best.tar',
]


new_adv_list = [
'./out/RoundaboutEnv/DQNAgent/run_20250817-230901_2455749/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250817-232222_2455749/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250817-233537_2455749/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250817-234841_2455749/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250818-000151_2455749/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250818-001457_2455749/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250818-002828_2455749/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250818-004123_2455749/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250818-005423_2455749/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250818-010807_2455749/checkpoint-best.tar',
]

best_adv = './out/RoundaboutEnv/DQNAgent/run_20250810-003659_1623489/checkpoint-best.tar'


new_best_adv = './out/RoundaboutEnv/DQNAgent/run_20250826-235133_3663552/checkpoint-best.tar'
'''
new_ego_list = [
'./out/RoundaboutEnv/DQNAgent/run_20250812-113551_1804773/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250812-115055_1804773/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250812-120604_1804773/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250812-122103_1804773/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250812-123602_1804773/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250812-113537_1804351/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250812-115108_1804351/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250812-120624_1804351/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250812-122140_1804351/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250812-123658_1804351/checkpoint-best.tar',

]
'''

new_random_ego_list = [
'./out/RoundaboutEnv/DQNAgent/run_20250813-124823_1935536/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250813-130111_1935536/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250813-131413_1935536/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250813-132644_1935536/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250813-133929_1935536/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250813-135207_1935536/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250813-140448_1935536/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250813-141734_1935536/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250813-143043_1935536/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250813-144320_1935536/checkpoint-best.tar',
]

best_retrained_agent = ['./out/RoundaboutEnv/DQNAgent/run_20250812-123658_1804351/checkpoint-best.tar']

best_random_retrained_agent = ['./out/RoundaboutEnv/DQNAgent/run_20250813-140448_1935536/checkpoint-best.tar']

second_best_adv = ['./out/RoundaboutEnv/DQNAgent/run_20250810-005119_1623489/checkpoint-best.tar']
#adv_list = [
#'./out/RoundaboutEnv/DQNAgent/run_20250808-003814_1437263/checkpoint-final.tar',
#'./out/RoundaboutEnv/DQNAgent/run_20250808-005024_1437263/checkpoint-final.tar',
#'./out/RoundaboutEnv/DQNAgent/run_20250808-010351_1437263/checkpoint-final.tar', 
  
#'./out/RoundaboutEnv/DQNAgent/run_20250807-152546_1272107/checkpoint-best.tar',
#'./out/RoundaboutEnv/DQNAgent/run_20250806-004803_906358/checkpoint-final.tar',
#'./out/RoundaboutEnv/DQNAgent/run_20250806-093827_936484/checkpoint-best.tar',
#'./out/RoundaboutEnv/DQNAgent/run_20250806-095221_936484/checkpoint-best.tar',
#'./out/RoundaboutEnv/DQNAgent/run_20250806-100618_936484/checkpoint-best.tar',
#]




            #'./out/RoundaboutEnv/DQNAgent/run_20250706-132901_26454/checkpoint-final.tar']
'''
new_ego_list = [
           './out/RoundaboutEnv/DQNAgent/run_20250706-151531_27901/checkpoint-best.tar',
           './out/RoundaboutEnv/DQNAgent/run_20250706-153011_27901/checkpoint-best.tar',
           './out/RoundaboutEnv/DQNAgent/run_20250706-154531_27901/checkpoint-best.tar']
'''

new_retrained_list = [
'./out/RoundaboutEnv/DQNAgent/run_20250818-221351_2602325/checkpoint-final.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250818-221407_2602325/checkpoint-final.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250818-221423_2602325/checkpoint-final.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250818-221433_2602325/checkpoint-final.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250818-221448_2602325/checkpoint-final.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250818-221500_2602325/checkpoint-final.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250818-221514_2602325/checkpoint-final.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250818-221527_2602325/checkpoint-final.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250818-221541_2602325/checkpoint-final.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250818-221557_2602325/checkpoint-final.tar',
]


MA_retrained_agent_list = [
'./out/RoundaboutEnv/DQNAgent/run_20250826-153425_3522947/checkpoint-final.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250826-154939_3522947/checkpoint-final.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250826-160425_3522947/checkpoint-final.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250826-161857_3522947/checkpoint-final.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250826-163324_3522947/checkpoint-final.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250826-144301_3516865/checkpoint-final.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250826-145704_3516865/checkpoint-final.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250826-151118_3516865/checkpoint-final.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250826-152532_3516865/checkpoint-final.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250826-154004_3516865/checkpoint-final.tar',]

new_retrained_list = [
'./out/RoundaboutEnv/DQNAgent/run_20250827-001511_3672598/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250827-001526_3672873/checkpoint-best.tar',
]

new_random_retrained_list = [
'./out/RoundaboutEnv/DQNAgent/run_20250827-004127_3681485/checkpoint-final.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250827-005317_3681485/checkpoint-final.tar',
]

new_new_adv_list = [
'./out/RoundaboutEnv/DQNAgent/run_20250826-232931_3663552/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250826-233648_3663552/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250826-234417_3663552/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250826-235133_3663552/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250826-235852_3663552/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250826-232951_3663973/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250826-233719_3663973/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250826-234423_3663973/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250826-235121_3663973/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250826-235837_3663973/checkpoint-best.tar',
]

new_new_best_adv = './out/RoundaboutEnv/DQNAgent/run_20250826-233719_3663973/checkpoint-best.tar'


new_new_retrained_agent = [
'./out/RoundaboutEnv/DQNAgent/run_20250827-111210_3773245/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250827-112651_3773245/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250827-114135_3773245/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250827-115624_3773245/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250827-121122_3773245/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250827-122623_3773245/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250827-124129_3773245/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250827-125614_3773245/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250827-131105_3773245/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250827-132609_3773245/checkpoint-best.tar',


]

new_new_best_retrained_ego = ['./out/RoundaboutEnv/DQNAgent/run_20250827-111210_3773245/checkpoint-best.tar']


new_new_random_retrained_ego = [

'./out/RoundaboutEnv/DQNAgent/run_20250827-172202_3801178/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250827-173427_3801178/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250827-174616_3801178/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250827-175746_3801178/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250827-180936_3801178/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250828-115646_3905099/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250828-120833_3905099/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250828-122029_3905099/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250828-123244_3905099/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250828-124422_3905099/checkpoint-best.tar',

]

new_new_best_random_retrained_ego = ['./out/RoundaboutEnv/DQNAgent/run_20250827-174616_3801178/checkpoint-best.tar']

new_new_second_best_adv = './out/RoundaboutEnv/DQNAgent/run_20250826-232931_3663552/checkpoint-best.tar'


new_new_MA_retraining_list = [
'./out/RoundaboutEnv/DQNAgent/run_20250831-130123_4132410/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250831-131520_4132410/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250831-132920_4132410/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250831-134308_4132410/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250831-135708_4132410/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250831-154014_4141352/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250831-155326_4141352/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250831-160636_4141352/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250831-161943_4141352/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250831-163249_4141352/checkpoint-best.tar',]

new_new_MA_second_best_adv = './out/RoundaboutEnv/DQNAgent/run_20250826-234423_3663973/checkpoint-best.tar'

new_new_MA_best_retrained_agent = ['./out/RoundaboutEnv/DQNAgent/run_20250831-160636_4141352/checkpoint-best.tar']