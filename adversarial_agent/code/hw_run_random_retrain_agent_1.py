import highway_env
import datetime
from exec_functions.random_retrain_agent_1 import random_retrain_agent_1
from utils.my_utils import callback_function_multi, save_info_executions_2
import utils.register

from config_highway import config_11, config_rt, config_ma_2, number_of_episodes, e, model, maxlen_queue, repetitions, option, best_ego, best_adv, factor
import datetime, os

save_file_name = 'hw_sc3_random_retrain_agent_1_' + datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '.csv'
folder_name = '/home/andrea/adversarial_agent/code/output/highway_sc3'
save_file_name = os.path.join(folder_name, save_file_name)

model_adv = '../models/random.json'


for i in range(repetitions):
    ego_file = best_ego[0]
    print('ego: ', ego_file)
    ego_adv_crashes, ego_crashes, adv_crashes, episode, directory, file_name, final_success_rate, mean_success_rate, success, final_episode  = random_retrain_agent_1(ego_file, e, ego_config=config_rt, adversaril_config= config_ma_2, model_json_ego=model, model_json_adv=model_adv, number_of_episodes=number_of_episodes, callback_fn=callback_function_multi, maxlen_queue=maxlen_queue,option=option, factor = factor)
    save_info_executions_2(save_file_name, ego_file, i, directory, ego_adv_crashes, ego_crashes, adv_crashes,episode, final_success_rate, mean_success_rate)