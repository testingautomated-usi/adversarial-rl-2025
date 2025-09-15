import highway_env
from gymnasium.envs.registration import register
from exec_functions.randomize_agent_2 import random_agent_2
from utils.my_utils import callback_function_multi, save_info_executions
import utils.register
from config_intersection import single_env, multi_env, number_of_episodes, e_single, e, model, factor, folder, record_all, maxlen_queue, display, option, best_ego_left_list, adv_list, repetitions, random_agent_2_folder
import datetime
import re
import os

pattern = r'run_(\d{8}-\d{6}_\d+)'

model_adv = '../models/random.json'

#file_name = 'randomize_agent_2_' + datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '.csv'


for j in range(len(best_ego_left_list)):
    for i in range(repetitions):
        best_ego_left = best_ego_left_list[j]
        
        folder_name = os.path.join('rq_2_v2/random_2_v2', str(j))
        print(folder_name)        
        
        number_of_crashes, episode, directory, file_name, final_success_rate = random_agent_2(best_ego_left, env=e_single, env_two=e, agent_1_config=single_env, agent_2_config=multi_env, model_json_ego=model, model_json_adv= model_adv, number_of_episodes=number_of_episodes, callback_fn=callback_function_multi, maxlen_queue=maxlen_queue, option=option, factor=factor)
        file_name = os.path.join(random_agent_2_folder, str(file_name)+".csv")
        save_info_executions(file_name, best_ego_left, i, directory, number_of_crashes, episode, final_success_rate)