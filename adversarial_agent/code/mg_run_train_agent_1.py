from exec_functions.train_agent_1 import train_agent_1
from utils.my_utils import callback_function_single, save_info_executions_2

import utils.register
from config_merge import single_env, number_of_episodes, e_single, model, factor, maxlen_queue, option, repetitions
import datetime
import os

folder_name = '/home/andrea/adversarial_agent/code/output/merge'

file_name = 'mg_traing_agent_1_' + datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '.csv'

file_name = os.path.join(folder_name, file_name)

agent_file = None

for i in range(repetitions):
    ego_crashes, episode, directory, final_success_rate, mean_success_rate = train_agent_1(env = e_single, agent_config= single_env, model_json_file =model, callback_fn=callback_function_single, number_of_episodes=number_of_episodes, maxlen_queue = maxlen_queue, option = option)
    save_info_executions_2(file_name, agent_file, i, directory, ego_crashes, episode, final_success_rate, mean_success_rate)