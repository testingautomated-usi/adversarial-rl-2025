from exec_functions.test_agent_1 import test_agent_1
from utils.my_utils import callback_function_single, save_info_executions_2, callback_function_multi

import utils.register
from config_intersection import e_single, number_of_episodes, test_agent_1_folder, model, maxlen_queue, option, repetitions, ego_list_bottom, folder

import datetime
import re
import os

single_env = {
     'duration': 30,
     'destination': ["o1"],
     'origin_lane': [0],
     'action': {'lateral': False,
            'longitudinal': True,
            #'target_speeds': [0,2.0, 4.5, 7.0, 9],
            'target_speeds': [0, 4.5, 9],
            'type': 'DiscreteMetaAction'},
    'seed' : None,

    }

pattern = r'run_(\d{8}-\d{6}_\d+)'

file_name = 'is_test_agent_1_' + datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '.csv'

for agent_file in ego_list_bottom:
    
    for j in range(repetitions):
        #match = re.search(pattern, agent_file) 
        #if match:
        #    folder_name = os.path.join('v_analysis/test_agent_1', match.group(0))
        #    print(folder_name)        
        #else:
        #    folder_name = None
       
            
        print(agent_file)
        ego_crashes, episode, directory, final_success_rate, mean_success_rate = test_agent_1(agent_file,  env = e_single, agent_config= single_env, model_json_file = model, callback_fn=callback_function_single, number_of_episodes=number_of_episodes, maxlen_queue = maxlen_queue, option = option)
        save_info_executions_2(file_name, agent_file, j, directory, ego_crashes, episode, final_success_rate, mean_success_rate)
    