import highway_env
from gymnasium.envs.registration import register

from exec_functions.train_agent_2 import train_agent_2

from utils.my_utils import callback_function_multi, save_info_executions_2
import utils.register

from config_highway import config_11, config_ma_2, number_of_episodes, e, model, maxlen_queue, repetitions, option, best_ego, factor

import datetime, os

folder_name = '/home/andrea/adversarial_agent/code/output/highway_sc3'
file_name = 'hw_sc3_traing_agent_2_' + datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '.csv'

file_name = os.path.join(folder_name, file_name)


for agent_file in best_ego:
    for i in range(repetitions):
        print('agent: ', agent_file)
        ego_adv_crashes, ego_crashes, adv_crashes, episode, directory, final_success_rate, mean_success_rate = train_agent_2(agent_file, env=e, agent_1_config = config_11, agent_2_config = config_ma_2, model_json_file=model, number_of_episodes=number_of_episodes, maxlen_queue=maxlen_queue, option=option, callback_fn=callback_function_multi, factor=factor)
        save_info_executions_2(file_name, agent_file, i, directory, ego_adv_crashes, ego_crashes, adv_crashes,episode, final_success_rate, mean_success_rate)

