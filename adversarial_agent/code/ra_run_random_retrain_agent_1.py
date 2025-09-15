import highway_env
from exec_functions.random_retrain_agent_1 import random_retrain_agent_1
from utils.my_utils import callback_function_multi, save_info_executions_2
import utils.register

from config_roundabout_new import rt_env, multi_env, number_of_episodes, e_single, model, factor, folder, record_all, maxlen_queue, display, option, best_ego, repetitions

import datetime
import os

folder_name = './output/roundabout'
file_name = 'ra_random_retrain_agent_1_' + datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '.csv'
save_file_name = os.path.join(folder_name, file_name)
model_adv = '../models/random.json'

for i in range(repetitions):

    ego_file = best_ego
    print('best_ego: ', ego_file)
    
    
    ego_adv_crashes, ego_crashes, adv_crashes, episode, directory, file_name, final_success_rate, mean_success_rate, success, final_episode  = random_retrain_agent_1(ego_file, e_single, ego_config=rt_env, adversaril_config= multi_env, model_json_ego=model, model_json_adv=model_adv, number_of_episodes=number_of_episodes, callback_fn=callback_function_multi, maxlen_queue=maxlen_queue,option=option, factor = factor)
    save_info_executions_2(save_file_name, ego_file, i, directory, ego_adv_crashes, ego_crashes, adv_crashes, episode, final_success_rate, mean_success_rate)