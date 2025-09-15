import highway_env
from exec_functions.retrain_agent_1 import retrain_agent_1
from utils.my_utils import callback_function_multi, save_info_executions_2
import utils.register

from config_roundabout_new import rt_env, multi_env, number_of_episodes, e_single, model, factor, maxlen_queue, option, best_ego, new_new_best_adv, repetitions

import datetime
import os

folder_name = './output/roundabout'
file_name = 'ra_retrain_agent_1_' + datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '.csv'
save_file_name = os.path.join(folder_name, file_name)


for j in range(repetitions):
        
        adv_file = new_new_best_adv
        ego = best_ego
        print('ego: ', ego)
        print('adv: ', adv_file)
        
        ego_adv_crashes, ego_crashes, adv_crashes, episode, directory, file_name, final_success_rate, mean_success_rate, success, final_episode = retrain_agent_1(ego, adv_file, env=e_single, ego_config=rt_env, adversaril_config= multi_env, model_json_file=model, number_of_episodes=number_of_episodes, callback_fn=callback_function_multi, maxlen_queue=maxlen_queue,option=option, factor = factor)
        
        save_info_executions_2(save_file_name, ego, j, directory, ego_adv_crashes, ego_crashes, adv_crashes,episode, final_success_rate, mean_success_rate, adv_file)