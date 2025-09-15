import highway_env
from exec_functions.ma_retrain_agent_1 import ma_retrain_agent_1
from utils.my_utils import callback_function_multi, save_info_executions_2
import utils.register

from config_roundabout_new import rt_env, multi_env, e_single, model, factor, maxlen_queue, option, best_ego, new_new_adv_list, repetitions, number_of_episodes
import datetime
import os, random

folder_name = './output/roundabout'
file_name = 'ra_ma_retrain_agent_1_' + datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '.csv'
save_file_name = os.path.join(folder_name, file_name)

#n = 5
#used_advs = random.sample(new_new_adv_list, n)
#print(used_advs)

used_advs = ['./out/RoundaboutEnv/DQNAgent/run_20250826-233719_3663973/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250826-234417_3663552/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250826-232931_3663552/checkpoint-best.tar', 
'./out/RoundaboutEnv/DQNAgent/run_20250826-233648_3663552/checkpoint-best.tar',
'./out/RoundaboutEnv/DQNAgent/run_20250826-235852_3663552/checkpoint-best.tar']


for j in range(repetitions):
        
        ego = best_ego
        print('ego: ', ego)
        
        ego_adv_crashes, ego_crashes, adv_crashes, episode, directory, file_name, final_success_rate, mean_success_rate, success, final_episode = ma_retrain_agent_1(ego, used_advs, env=e_single, ego_config=rt_env, adversaril_config= multi_env, model_json_file=model, number_of_episodes=number_of_episodes, callback_fn=callback_function_multi, maxlen_queue=maxlen_queue,option=option, factor = factor)
        
        save_info_executions_2(save_file_name, ego, j, directory, ego_adv_crashes, ego_crashes, adv_crashes,episode, final_success_rate, mean_success_rate, used_advs)
        