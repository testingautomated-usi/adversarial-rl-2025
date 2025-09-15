import highway_env
from exec_functions.test_retrained import test_retrained_agent
from utils.my_utils import callback_function_multi, save_info_executions_2
import utils.register

from config_highway import config_ma_2, config_rt, number_of_episodes, e, model, maxlen_queue, repetitions, option, random_retrained_ego_list, best_adv, factor

import datetime, os 

folder_name = '/home/andrea/adversarial_agent/code/output/highway_sc3'
save_file_name = 'hw_sc3_test_random_retrained_agent_1' + datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '.csv'
file_name = os.path.join(folder_name, save_file_name)


for i in range(len(random_retrained_ego_list)):
    for j in range(repetitions):
        print('i: ', i)
        ego_file = random_retrained_ego_list[i]
        adv_file = best_adv[0]
        print('ego: ', ego_file)
        print('adv: ', adv_file)
        ego_adv_crashes, ego_crashes, adv_crashes, episode, directory, final_success_rate, mean_success_rate = test_retrained_agent(ego_file, adv_file, e, ego_config=config_rt, adversaril_config= config_ma_2, model_json_ego = model, model_json_adv=model, number_of_episodes=number_of_episodes, callback_fn=callback_function_multi, maxlen_queue=maxlen_queue,option=option, factor = factor)

        save_info_executions_2(file_name, ego_file, j, directory, ego_adv_crashes, ego_crashes, adv_crashes,episode, final_success_rate, mean_success_rate, adv_file)

print(file_name)