import highway_env
from exec_functions.random_retrain_agent_1 import random_retrain_agent_1
from utils.my_utils import callback_function_multi, save_info_executions
import utils.register

from config_intersection import rt_env, multi_env, number_of_episodes, e, model, factor, folder, record_all, maxlen_queue, display, option, best_ego_left, adv_list, repetitions, retrain_agent_1_folder

import datetime
import os

#file_name = 'retrain_agent_1_' + datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '.csv'

#ego_file = './out/exp_1/run_20230914-170338_43658/checkpoint-best.tar'

#run = ['out/exp_4/run_20231006-153212_36081/checkpoint-best.tar']

model_adv = '../models/random.json'

for adv_file in adv_list:
    for i in range(repetitions):

        number_of_crashes, episode, directory, file_name, final_success_rate, _ = random_retrain_agent_1(best_ego_left, env=e, ego_config=rt_env, adversaril_config= multi_env, model_json_ego=model, model_json_adv =model_adv, number_of_episodes=number_of_episodes, callback_fn=callback_function_multi, maxlen_queue=maxlen_queue,option=option, factor = factor)
        file_name = os.path.join(retrain_agent_1_folder, str(file_name)+".csv")
        save_info_executions(file_name, best_ego_left, i, directory, number_of_crashes,episode, adv_file, final_success_rate)