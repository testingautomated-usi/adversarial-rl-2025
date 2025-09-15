from exec_functions.test_agent_1 import test_agent_1
from utils.my_utils import callback_function_single, save_info_executions_2, callback_function_multi

import utils.register
from config_merge import single_env, e_single, number_of_episodes, model, maxlen_queue, option, repetitions, best_random_retrained_ego

import datetime
import re
import os

folder_name = '/home/andrea/adversarial_agent/code/output/merge'

file_name = 'mg_test_best_random_retrained_agent_1_NPC' + datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '.csv'

file_name = os.path.join(folder_name, file_name)
for agent_file in best_random_retrained_ego:
    
    for j in range(repetitions):
        print("ego: ", agent_file)
        
        ego_crashes, episode, directory, final_success_rate, mean_success_rate = test_agent_1(agent_file,  env = e_single, agent_config= single_env, model_json_file = model, callback_fn=callback_function_single, number_of_episodes=number_of_episodes, maxlen_queue = maxlen_queue, option = option)
        save_info_executions_2(file_name, agent_file, j, directory, ego_crashes, episode, final_success_rate, mean_success_rate)
    