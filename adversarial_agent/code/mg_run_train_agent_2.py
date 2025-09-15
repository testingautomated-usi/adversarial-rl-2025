import highway_env
from gymnasium.envs.registration import register
import os
from exec_functions.train_agent_2 import train_agent_2

from utils.my_utils import callback_function_multi, save_info_executions_2
import utils.register
import datetime

from config_merge import single_env, multi_env, number_of_episodes,e_single, model, factor, folder, record_all, maxlen_queue, display, option, best_ego_merge, repetitions, best_ego_regular

folder_name = '/home/andrea/adversarial_agent/code/output/merge'
file_name = 'mg_traing_agent_2_' + datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '.csv'
file_name = os.path.join(folder_name, file_name)

for i in range(repetitions):
    ego_agent = best_ego_merge
    adv_agent = best_ego_regular
    print('ego: ', ego_agent)
    print('adv: ', adv_agent) 
    ego_adv_crashes, ego_crashes, adv_crashes, episode, directory, final_success_rate, mean_success_rate = train_agent_2(ego_agent,adv_agent, env=e_single, env_two=e_single, agent_1_config = single_env, agent_2_config = multi_env, model_json_file=model, number_of_episodes=number_of_episodes, maxlen_queue=maxlen_queue, option=option, callback_fn=callback_function_multi, factor=factor)
    save_info_executions_2(file_name, ego_agent, i, directory, ego_adv_crashes, ego_crashes, adv_crashes,episode, final_success_rate, mean_success_rate, adv_agent)


