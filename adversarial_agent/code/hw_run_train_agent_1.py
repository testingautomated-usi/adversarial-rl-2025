from exec_functions.train_agent_1 import train_agent_1
from utils.my_utils import callback_function_single, save_info_executions_2

import utils.register
from config_highway import config_11, number_of_episodes, e, model, maxlen_queue, repetitions, option
import datetime
import os

folder_name = '/home/andrea/adversarial_agent/code/output/highway_sc3'

file_name = 'hw_sc3_traing_agent_1_' + datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '.csv'

file_name = os.path.join(folder_name, file_name)

print(file_name)
agent_file = 'None'

for i in range(repetitions):
    ego_crashes, episode, directory, final_success_rate, mean_success_rate = train_agent_1(env = e, agent_config= config_11, model_json_file =model, callback_fn=callback_function_single, number_of_episodes=number_of_episodes, maxlen_queue = maxlen_queue, option = option)
    save_info_executions_2(file_name, agent_file, i, directory, ego_crashes, episode, final_success_rate, mean_success_rate)