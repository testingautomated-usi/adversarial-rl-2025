import highway_env
from gymnasium.envs.registration import register

#from exec_functions.retrain_agent_1 import retrain_agent_1
from utils.my_utils import callback_function_multi, save_info_executions_2
from exec_functions.test_agent_2 import test_agent_2
#from read_failures import read_failures

import utils.register
from config_intersection import single_env, multi_env, number_of_episodes, e_single, e, model, factor, folder, record_all, maxlen_queue, display, option, best_ego_left_list, adv_list, repetitions, test_agent_1_folder

import datetime
import re
import os

pattern = r'run_(\d{8}-\d{6}_\d+)'
file_name = 'is_test_agent_2_' + datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '.csv'

for i in range(len(adv_list)):
    for j in range(repetitions):

        adv_file = adv_list[i]
        best_ego_left = best_ego_left_list[i]
        #match = re.search(pattern, adv_file) 
        #if match:
        #    folder_name = os.path.join('v_analysis/test_agent_2_v2', match.group(0))
        #    print(folder_name)        
        #else:
        #    folder_name = None
        print('ego: ', best_ego_left)
        print('adv: ', adv_file)
        ego_adv_crashes, ego_crashes, adv_crashes, episode, directory, final_success_rate, mean_success_rate = test_agent_2(best_ego_left, adv_file,env= e_single, env_two=e, agent_1_config=single_env, agent_2_config=multi_env, model_json_file=model, number_of_episodes=number_of_episodes, callback_fn=callback_function_multi,maxlen_queue=maxlen_queue, option=option, display=display, factor=factor)
        #print(file_name)
        #save_info_executions_2(file_name, best_ego_left, j, directory, ego_adv_crashes, ego_crashes, adv_crashes,episode, final_success_rate, mean_success_rate, adv_file)
        


