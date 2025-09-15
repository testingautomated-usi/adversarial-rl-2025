import copy 
import time
import pprint
import gymnasium as gym
import highway_env
from rl_agents.agents.common.factory import agent_factory, load_agent_config, load_agent
from utils.our_evaluation import OurEvaluation

def test_retrained_agent(ego_file,adv_file, env='highway-v0', ego_config = None, adversaril_config =None, model_json_ego = 'models/dqn.json', model_json_adv = 'models/random.json',number_of_episodes=2000, callback_fn=None, maxlen_queue = 5, save_model = None, option = 'zero', factor= 1.0):
    
    #make env for the ego
	env_1 = gym.make(env, render_mode="rgb_array")
	env_1.configure(ego_config)
	env_1.reset()
	
    #make env for the adversarial
	env_2 = gym.make(env, render_mode="rgb_array")
	env_2.configure(adversaril_config)
	#env_2 = record_videos(env_2)
	env_2.reset()
	
    #make agents

	##ego
	a_c_1 = load_agent_config(model_json_ego)
	agent_1 = agent_factory(env_1, a_c_1)
	agent_1.load(ego_file)
	
    ##adversarial
	if model_json_adv == None:
		model_json_adv = model_json_ego
	a_c_2 = load_agent_config(model_json_adv)
	agent_2 = agent_factory(env_2, a_c_2)
	agent_2.load(adv_file)
		
	evaluation = OurEvaluation(env_1, agent_1, agent_0 = agent_2, num_episodes=number_of_episodes, display_env=True, display_agent=True, step_callback_fn=callback_fn, max_len=maxlen_queue, option=option, factor=factor)

	evaluation.test_retrained_agent()
	directory = evaluation.run_directory
	episode = evaluation.episode
	ego_adv_crashes = evaluation.ego_adv_crashes
	ego_crashes = evaluation.ego_crashes
	adv_crashes = evaluation.adv_crashes
	directory = evaluation.run_directory
	episode = evaluation.episode
	final_success_rate = evaluation.final_success_rate
	mean_success_rate = evaluation.mean_success_rate
	print('directory: ', evaluation.run_directory)
	print("number of crashes: ", ego_adv_crashes)
	print('episode: ', episode)
  
	return ego_adv_crashes, ego_crashes, adv_crashes, episode, directory, final_success_rate, mean_success_rate