import highway_env
from gymnasium.envs.registration import register

from utils.my_utils import callback_function_multi, save_info_executions_2
from exec_functions.test_agent_2 import test_agent_2

import utils.register
from config_highway import config_11, config_ma_2, number_of_episodes, e, model, maxlen_queue, repetitions, option, best_ego, adv_list, factor

import datetime
import os

folder_name = '/home/andrea/adversarial_agent/code/output/highway_sc3'
file_name = 'hw_sc3_test_agent_2_' + datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '.csv'
file_name = os.path.join(folder_name, file_name)

for i in range(len(adv_list)):
    for j in range(repetitions):
        adv_file = adv_list[i]
        ego_file = best_ego[0]
        print('ego_file: ', ego_file)
        print('adv_file: ', adv_file)
        ego_adv_crashes, ego_crashes, adv_crashes, episode, directory, final_success_rate, mean_success_rate = test_agent_2(ego_file, adv_file,env=e, agent_1_config=config_11, agent_2_config=config_ma_2, model_json_file=model, number_of_episodes=number_of_episodes, callback_fn=callback_function_multi,maxlen_queue=maxlen_queue, option=option, display=True, factor=factor)

        save_info_executions_2(file_name, ego_file, j, directory, ego_adv_crashes, ego_crashes, adv_crashes,episode, final_success_rate, mean_success_rate ,adv_file)



