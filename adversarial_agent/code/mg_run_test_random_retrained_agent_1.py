import highway_env
from exec_functions.test_retrained import test_retrained_agent
from utils.my_utils import callback_function_multi, save_info_executions_2
import utils.register

from config_merge import rt_env, multi_env, number_of_episodes, e_single, model, factor, folder, record_all, maxlen_queue, display, option, best_adv, random_retrained_ego_list, repetitions

import datetime
import os

folder_name = './output/merge'
file_name = 'mg_test_random_retrained_agent_1_' + datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '.csv'
save_file_name = os.path.join(folder_name, file_name)

for j in range(len(random_retrained_ego_list)):
    for i in range(repetitions):

        random_retrained_ego = random_retrained_ego_list[j]
        adv = best_adv

        print('adv: ', adv)
        print('ego: ', random_retrained_ego)

        ego_adv_crashes, ego_crashes, adv_crashes, episode, directory, final_success_rate, mean_success_rate = test_retrained_agent(random_retrained_ego, adv, env = e_single, ego_config=rt_env, adversaril_config=multi_env, model_json_ego=model, model_json_adv=model, number_of_episodes=number_of_episodes, callback_fn=callback_function_multi, maxlen_queue=maxlen_queue, option=option, factor=factor)
       
        save_info_executions_2(save_file_name, random_retrained_ego, j, directory, ego_adv_crashes, ego_crashes, adv_crashes,episode, final_success_rate, mean_success_rate, adv)

print('save_file_name: ', save_file_name)