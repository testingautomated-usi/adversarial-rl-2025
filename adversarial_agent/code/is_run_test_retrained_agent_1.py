import highway_env
from exec_functions.test_retrained import test_retrained_agent
from utils.my_utils import callback_function_multi, save_info_executions
import utils.register

from config_intersection import rt_env, multi_env, number_of_episodes, e, model, factor, folder, record_all, maxlen_queue, display, option, best_retrained_ego, best_adv, repetitions, retrain_agent_1_folder

import datetime
import os

for i in range(repetitions):

    test_retrained_agent(best_retrained_ego, best_adv, env = e, ego_config=rt_env, adversaril_config=multi_env, model_json_ego=model, model_json_adv=model, number_of_episodes=number_of_episodes, callback_fn=callback_function_multi, maxlen_queue=maxlen_queue, option=option, factor=factor)