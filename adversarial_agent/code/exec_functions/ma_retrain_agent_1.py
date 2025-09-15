import copy 
import time
import pprint
import gymnasium as gym
import highway_env
from rl_agents.agents.common.factory import agent_factory, load_agent_config, load_agent
from utils.our_evaluation import OurEvaluation
from pathlib import Path
import datetime, os


def ma_retrain_agent_1(ego_file, adv_file_list,  env='highway-v0', env_two = None, ego_config = None, adversaril_config =None, model_json_file = 'models/dueling_ddqn.json', number_of_episodes=2000, callback_fn=None, maxlen_queue = 5, save_model = None, option = 'zero', factor= 1.0, seed = None, focus_train=False, replay_episode=None, budget=None, run_folder=None):

	if env_two == None:
		env_two = env

	#make env for the ego
	env_1 = gym.make(env, render_mode="rgb_array")
	env_1.configure(ego_config)

	if seed != None:
		env_1.config.update({"seed" : int(seed)})
	else:
		env_1.config.update({"seed" : None})

	env_1.reset()

	#make env for the adversarial
	env_2 = gym.make(env_two, render_mode="rgb_array")
	env_2.configure(adversaril_config)
	#env_2 = record_videos(env_2)
	env_2.reset()

	#make agents

	##ego
	a_c_1 = load_agent_config(model_json_file)
	agent_1 = agent_factory(env_1, a_c_1)
	agent_1.load(ego_file)
	#agent_1.config['exploration']['temperature'] = 0.1
	#print(agent_1.config['exploration']['temperature'])
	#exit(1)

	##adversarials
	agent_2_list = []
	for adv_file in adv_file_list:
		print('adv_file')
		print(adv_file)
		a_c_2 = load_agent_config(model_json_file)
		agent_2 = agent_factory(env_2, a_c_2)
		agent_2.load(adv_file)
		agent_2_list.append(agent_2)

	
	print("env_name: ", env_1.unwrapped.__class__.__name__)
	
	evaluation = OurEvaluation(env_1, agent_1, agent_0 = None, run_directory=run_folder, num_episodes=number_of_episodes, display_env=True, display_agent=True, step_callback_fn=callback_fn, max_len=maxlen_queue, option=option, factor=factor, budget=budget)
	#evaluation = OurEvaluation(env_2, agent_2, agent_0 = agent_1, num_episodes=number_of_episodes, display_env=False, display_agent=False, step_callback_fn=callback_fn, max_len=100, factor=1)
	
	evaluation.multi_adversarial_retraining_mode(agent_2_list, adv_file_list)
	
	directory = evaluation.run_directory
	episode = evaluation.episode
	ego_adv_crashes = evaluation.ego_adv_crashes
	ego_crashes = evaluation.ego_crashes
	adv_crashes = evaluation.adv_crashes
	directory = evaluation.run_directory
	episode = evaluation.episode
	final_success_rate = evaluation.final_success_rate
	mean_success_rate = evaluation.mean_success_rate
	file_name = evaluation.file_name
	success = evaluation.ego_success
	final_episode = evaluation.episode
	print('directory: ', evaluation.run_directory)
	print("number of crashes: ", ego_adv_crashes)
	print('episode: ', episode)
	print(success)
  
	return ego_adv_crashes, ego_crashes, adv_crashes, episode, directory, file_name, final_success_rate, mean_success_rate, success, final_episode
	