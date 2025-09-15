from exec_functions.test_agent_1 import test_agent_1
from utils.my_utils import callback_function_single, save_info_executions_2, callback_function_multi

import utils.register
from config_roundabout_new import single_env, e_single, model, maxlen_queue, option, repetitions, new_new_MA_best_retrained_agent, number_of_episodes

import datetime
import re
import os



folder_name = './output/roundabout'
file_name = 'ra_test_ma_retrained_agent_1_NPC_checkpoint_best' + datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '.csv'
file_name = os.path.join(folder_name, file_name)



'''
new_MA_retrained_list = [
'./out/RoundaboutEnv/DQNAgent/run_20250827-111431_3774200/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250827-112822_3774200/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250827-114215_3774200/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250827-115604_3774200/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250827-120947_3774200/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250827-122325_3774200/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250827-123715_3774200/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250827-125101_3774200/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250827-130451_3774200/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250827-131845_3774200/checkpoint-best.tar',

]


new_retrained_list = [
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
'''
for agent_file in new_new_MA_best_retrained_agent:
    for j in range(repetitions):
        print('ego: ', agent_file)
        
        ego_crashes, episode, directory, final_success_rate, mean_success_rate = test_agent_1(agent_file,  env = e_single, agent_config= single_env, model_json_file = model, callback_fn=callback_function_single, number_of_episodes=number_of_episodes, maxlen_queue = maxlen_queue, option = option)
        save_info_executions_2(file_name, agent_file, j, directory, ego_crashes, episode, final_success_rate, mean_success_rate)
    
   