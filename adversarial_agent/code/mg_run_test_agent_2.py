import highway_env
from gymnasium.envs.registration import register

#from exec_functions.retrain_agent_1 import retrain_agent_1
from utils.my_utils import callback_function_multi, save_info_executions_2
from exec_functions.test_agent_2 import test_agent_2
#from read_failures import read_failures

import utils.register
from config_merge import single_env, multi_env, number_of_episodes, e_single, model, factor, folder, record_all, maxlen_queue, display, option, best_ego_merge, adv_list, repetitions

import datetime
import re
import os

folder_name = '/home/andrea/adversarial_agent/code/output/merge'
file_name = 'mg_test_agent_2_' + datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '.csv'
file_name = os.path.join(folder_name, file_name)


for i in range(len(adv_list)):
    for j in range(repetitions):

        adv_file = adv_list[i]
        ego = best_ego_merge

        print('ego: ', ego)
        print('adv: ', adv_file)
        ego_adv_crashes, ego_crashes, adv_crashes, episode, directory, final_success_rate, mean_success_rate = test_agent_2(ego, adv_file,env= e_single, env_two=e_single, agent_1_config=single_env, agent_2_config=multi_env, model_json_file=model, number_of_episodes=number_of_episodes, callback_fn=callback_function_multi,maxlen_queue=maxlen_queue, option=option, display=display, factor=factor)
        #print(file_name)
        save_info_executions_2(file_name, ego, j, directory, ego_adv_crashes, ego_crashes, adv_crashes,episode, final_success_rate, mean_success_rate, adv_file)
        


