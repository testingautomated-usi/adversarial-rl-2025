from exec_functions.test_agent_1 import test_agent_1
from utils.my_utils import callback_function_single, save_info_executions_2

import utils.register
from config_highway import config_11, number_of_episodes, e, model, maxlen_queue, repetitions, option, best_random_retrained_ego

import datetime
import os

folder_name = '/home/andrea/adversarial_agent/code/output/highway_sc3'

file_name = 'hw_sc3_test_random_retrained_agent_1_NPC_' + datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '.csv'
file_name = os.path.join(folder_name, file_name)

for agent_file in best_random_retrained_ego:
    for j in range(repetitions):
        #agent_file = './out/HighwayEnvMA/DQNAgent/'+ i + '/checkpoint-best.tar'
        
        print("ego: ", agent_file)
        ego_crashes, episode, directory, final_success_rate, mean_success_rate = test_agent_1(agent_file,  env = e, agent_config= config_11, model_json_file =model, callback_fn=callback_function_single, number_of_episodes=number_of_episodes, maxlen_queue = maxlen_queue, option = option)

        save_info_executions_2(file_name, agent_file, j, directory, ego_crashes, episode, final_success_rate, mean_success_rate)
