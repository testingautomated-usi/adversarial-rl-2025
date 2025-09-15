import highway_env
from gymnasium.envs.registration import register
from exec_functions.randomize_agent_2 import random_agent_2
from utils.my_utils import callback_function_multi, save_info_executions_2
from config_roundabout_new import single_env, multi_env, number_of_episodes, e_single, model, factor, folder, record_all, maxlen_queue, display, option, best_ego, repetitions
import utils.register
import datetime, os



folder_name = './output/roundabout'
file_name = 'ra_randomize_agent_2_' + datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '.csv'
file_name = os.path.join(folder_name, file_name)

model_adv = '../models/random.json'
rep = 100
for i in range(rep):
    agent_file = best_ego
    print('ego: ', agent_file)
    
    ego_adv_crashes, ego_crashes, adv_crashes, episode, directory, final_success_rate, mean_success_rate  = random_agent_2(agent_file, env=e_single, agent_1_config=single_env, agent_2_config=multi_env, model_json_ego=model, model_json_adv= model_adv, number_of_episodes=number_of_episodes, maxlen_queue=maxlen_queue, option=option, callback_fn=callback_function_multi, factor=factor)
    save_info_executions_2(file_name, agent_file, i, directory, ego_adv_crashes, ego_crashes, adv_crashes,episode, final_success_rate, mean_success_rate)