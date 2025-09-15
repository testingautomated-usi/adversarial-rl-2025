import highway_env
from gymnasium.envs.registration import register
import os
from exec_functions.train_agent_2 import train_agent_2

from utils.my_utils import callback_function_multi, save_info_executions_2
import utils.register
import datetime

from config_intersection import single_env, multi_env, number_of_episodes,e_single, e, model, factor, folder, record_all, maxlen_queue, display, option, best_ego_left_list, best_ego_straight_list, repetitions, train_agent_2_folder


file_name = 'is_traing_agent_2_' + datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '.csv'







for j in range(len(best_ego_left_list)): 
    for i in range(repetitions):
    
        best_ego_left = best_ego_left_list[j]
        best_ego_straight = best_ego_straight_list[j]
        print('ego: ', best_ego_left)
        print('adv: ', best_ego_straight)
        #seed = 123
        seed = None    
        ego_adv_crashes, ego_crashes, adv_crashes, episode, directory, final_success_rate, mean_success_rate = train_agent_2(best_ego_left,best_ego_straight, env=e_single, env_two=e, agent_1_config = single_env, agent_2_config = multi_env, model_json_file=model, number_of_episodes=number_of_episodes, maxlen_queue=maxlen_queue, option=option, callback_fn=callback_function_multi, factor=factor)
       # save_info_executions_2(file_name, best_ego_left, i, directory, ego_adv_crashes, ego_crashes, adv_crashes,episode, final_success_rate, mean_success_rate, best_ego_straight)


