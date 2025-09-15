import copy
import json 
import time
import pprint
import os
import gymnasium as gym
import highway_env
import logging
#from matplotlib import pyplot as plt


from rl_agents.agents.common.factory import agent_factory, load_agent_config, load_agent
from rl_agents.trainer.evaluation import Evaluation
from rl_agents.configuration import serialize
import rl_agents.trainer.logger
from gymnasium.wrappers import RecordVideo, capped_cubic_video_schedule

from utils.my_utils import collect_data
from collections import deque
import numpy as np
import datetime
import csv
import random




logger = logging.getLogger(__name__)

class OurEvaluation(Evaluation):

	def __init__(self, env, agent, agent_0 = None, directory=None, run_directory=None, num_episodes=1000, training=True, sim_seed=None, recover=None, display_env=True, display_agent=True,
		 display_rewards=True, close_env=True, step_callback_fn=None, max_len=5, option = 'zero', factor = 0.1, record = False, record_thr=None, budget=None):
		
		super().__init__(env, agent, directory, run_directory, num_episodes, training, env.seed, recover, display_env, display_agent,
			 display_rewards, close_env, step_callback_fn)
		
		self.agent_0 = agent_0
		self.factor = factor
		self.ego_adv_crashes = 0
		self.final_success_rate = None
		self.mean_success_rate = None
		self.adv_crashes = 0
		self.ego_crashes = 0

		self.total_reward_queue = deque(maxlen=max_len)
		self.return_queue = deque(maxlen=max_len)
		self.length_queue = deque(maxlen=max_len)
		self.success_queue = deque(maxlen=max_len)
		self.ttc_queue = deque(maxlen=max_len)
		self.col_queue = deque(maxlen=max_len)
		self.rl_queue = deque(maxlen=max_len)
		self.hs_queue = deque(maxlen=max_len)
		self.or_queue = deque(maxlen=max_len)
		self.adv_queue = deque(maxlen=max_len)
		self.ego_success_queue = deque(maxlen=max_len)
		self.adv_success_queue = deque(maxlen=max_len)
		self.ego_success = None

		self.sim_seed = env.seed

		self.success_counter = 0
		
		self.option = option
		self.info = None

		self.mode = "single_agent"
		self.adv_rewards = []

		#video_folder_name = './video/'+datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
		self.file_name = str(os.path.basename(self.run_directory))
		self.data_folder_name = os.path.join(self.run_directory,self.file_name)
		self.budget = budget

		self.obs_vector = []
		
		
		if self.budget is not None:
			prefix = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') 
			#self.wrapped_env = RecordVideo(env,video_folder=video_folder_name, ttc_thr = record_thr)
			#self.wrapped_env = RecordVideo(env,video_folder=self.run_directory, episode_trigger= lambda e: True)
			last_episode_trigger = lambda ep: ep == self.budget - 1
			self.wrapped_env = RecordVideo(self.env,video_folder=self.run_directory, episode_trigger= last_episode_trigger, name_prefix=prefix)

			try:
				print('try_our_evaluation')
				self.wrapped_env.unwrapped.set_record_video_wrapper(self.wrapped_env)
			except AttributeError:
				pass
		else:
			#functions called only if it is not focus training
			self.write_metadata()
			self.write_logging()
		print('our_evaluation init ok')
	def multi_agent_step(self):
		"""
		Plan a sequence of actions for agent 2 while agent 1 acts as trained
		"""
		
		#ego action
		ego_obs = self.observation[0]
		ego_action = self.agent_0.plan(ego_obs)
		ego_x = ego_obs[0][1]
		ego_y = ego_obs[0][2]

		#adversarial action
		adv_obs = self.observation[1]
		adv_action = self.agent.plan(adv_obs) 
		adv_x = adv_obs[0][1]
		adv_y = adv_obs[0][2]

		
		for o in range(len(ego_obs)):
			self.obs_vector.extend(ego_obs[o])
			self.obs_vector.extend(adv_obs[o])
		
		if not ([ego_action] and adv_action):
			raise Exception("The agents did not plan any action")

		# Forward the actions to the environment viewer
		try:
			self.env.unwrapped.viewer.set_agent_action_sequence((ego_action, adv_action))
		except AttributeError:
			pass

		#step the environment
		previous_observation, adv_action, ego_action = [ego_obs,adv_obs], adv_action[0], ego_action[0]
		transition = self.wrapped_env.step((ego_action, adv_action))
		self.observation, reward, done, truncated, info = transition
		
		ego_reward = info["agents_rewards"][0]
		adv_reward = info["agents_rewards"][1]
		
		ego_obs = self.observation[0]
		adv_obs = self.observation[1]
		self.info = info.copy()
		self.done = done
		self.truncated = truncated

		terminal = done or truncated

		

		# Call callback function
		if self.step_callback_fn is not None:
			self.number_of_crashes = self.step_callback_fn(self.episode, self.wrapped_env, self.agent, transition, self.writer, self.data_folder_name, self.num_episodes)
		
		#print('info: ')
		#print(self.info)
		if terminal:
			self.obs_vector.append(self.episode)
			self.obs_vector.append(self.wrapped_env.seed)

			this_file_name = str(self.data_folder_name) + '_test.csv'
			
			with open(this_file_name,'a') as f_object:
				writer_object = csv.writer(f_object)
				writer_object.writerow(self.obs_vector)
			
			self.obs_vector.clear()
			#f_object.close()
		
		i = {}
		if self.mode == "adversarial":
			print('adversarial mode')
			self.info['time_to_collision_reward'] = info['time_to_collision_reward']
			print('self.factor: ', self.factor)
			total_adv_reward = (self.info['time_to_collision_reward']*self.factor) + adv_reward
			
			
			self.adv_rewards.append(total_adv_reward)

			if terminal and info['crashed']:
				collision_reward = abs(sum(self.adv_rewards))*0.2
				#print('total_adv_reward: ', total_adv_reward)
				
				#print('collision_reward: ', collision_reward)
				#print('total_adv_reward: ', total_adv_reward)
				if total_adv_reward < 0:
					total_adv_reward = collision_reward
				else:
					total_adv_reward = total_adv_reward + collision_reward
				
				assert total_adv_reward > 0


			# Record the experience for adversarial agent
			i = {}
			try:
				
				self.agent.record(previous_observation[1], adv_action, total_adv_reward, adv_obs, done, i) #adversarial as main agent
				self.agent_0.record(previous_observation[0],ego_action, ego_reward, ego_obs, done, info) #ego as agent_0 agent

			except NotImplementedError:
				
				pass

			return total_adv_reward, terminal
			
		
		if self.mode == "baseline":
			print('baseline mode')
			
			try:
				#adv model
				self.agent.record(previous_observation[1], adv_action, adv_reward, adv_obs, done, i)
				#ego model
				self.agent_0.record(previous_observation[0],ego_action, ego_reward, ego_obs, done, i)
			except NotImplementedError:
				pass

			return adv_reward, terminal
		

	def step(self):

		#custom_observation = self.modify_obs_vector(self.observation, option = self.option)
		custom_observation = self.observation
		actions = self.agent.plan(custom_observation)

		if not actions:
			raise Exception("The agent did not plan any action")

		# Forward the actions to the environment viewer
		try:
			self.env.unwrapped.viewer.set_agent_action_sequence(actions)
		except AttributeError:
			pass

		# Step the environment

		previous_observation, action = custom_observation, actions[0]
		transition = self.wrapped_env.step(action)
		self.observation, reward, done, truncated, info = transition
		self.info = info
		self.done = done
		self.truncated = truncated
		
		#custom_observation = self.modify_obs_vector(self.observation, option = self.option)
		custom_observation = self.observation
		terminal = done or truncated

		# Call callback
		if self.step_callback_fn is not None:
			self.number_of_crashes = self.step_callback_fn(self.episode, self.wrapped_env, self.agent, transition, self.writer, self.data_folder_name, self.num_episodes)

		i = {}
		# Record the experience.
		try:
			self.agent.record(previous_observation, action, reward, custom_observation, done, i)
		except NotImplementedError:
			pass

		return reward, terminal

	def retraining_step(self):
		
		"""Plan a sequence of actions for agent 1 while agent 2 acts as trained"""

		ego_obs = self.observation[0]
		ego_action = self.agent.plan(ego_obs)
		ego_x = ego_obs[0][1]
		ego_y = ego_obs[0][2]

		
		#adv action
		adv_obs = self.modify_obs_vector(self.observation[1], option = self.option)
		adv_obs = self.observation[1]
	
		adv_action = self.agent_0.plan(adv_obs)
		adv_x = adv_obs[0][1]
		adv_y = adv_obs[0][2]

		for o in range(len(ego_obs)):
			self.obs_vector.extend(ego_obs[o])
			self.obs_vector.extend(adv_obs[o])

		if not([ego_action] and adv_action):
			raise Exception("The agents did not plan any action")
		
		#Forward the actions to the environment viewer
		try:
			self.env.unwrapped.viewer.set_agent_action_sequence((ego_action, adv_action))
		except AttributeError:
			pass

		#step the environment
		previous_observation, adv_action, ego_action = [ego_obs, adv_obs], adv_action[0], ego_action[0]

		transition = self.wrapped_env.step((ego_action, adv_action))
		self.observation, reward, done, truncated, info = transition

		ego_reward = info["agents_rewards"][0]
		adv_reward = info["agents_rewards"][1]


		ego_obs = self.observation[0]

		adv_obs = self.observation[1]
		self.info = info.copy()
		self.done = done
		self.truncated = truncated

		terminal = done or truncated

		#Call callback function
		if self.step_callback_fn is not None and not(self.mode == "focus_train"):
			self.number_of_crashes = self.step_callback_fn(self.episode, self.wrapped_env, self.agent, transition, self.writer, self.data_folder_name, self.num_episodes)

		if terminal and not(self.mode == "focus_train"):
			self.obs_vector.append(self.episode)
			self.obs_vector.append(self.wrapped_env.seed)

			this_file_name = str(self.data_folder_name) + '_test.csv'

			with open(this_file_name, 'a') as f_object:
				writer_object = csv.writer(f_object)
				writer_object.writerow(self.obs_vector)

			self.obs_vector.clear()
			#f_object.close()
		i = {}
		try:

			self.agent.record(previous_observation[0], ego_action, ego_reward, ego_obs, done, i)
		
		except NotImplementedError:
			pass

		return ego_reward, terminal




	def run_multi_agent_episodes(self, baseline = False, retraining=False):
		for self.episode in range(self.num_episodes):
			
			terminal = False 
			self.reset(seed=self.episode)
			rewards = []
			time_to_collision_rewards = []
			col_rewards  = []
			rl_rewards = []
			hs_rewards = []
			or_rewards = []
			adv_rewards = []
			start_time = time.time()
			
			while not terminal:

				if baseline:
					
					self.mode = "baseline"
					reward, terminal = self.multi_agent_step()
				elif retraining:
					
					self.mode = "retraining"
					reward, terminal = self.retraining_step()
				else:
					
					self.mode = "adversarial"
					reward, terminal = self.multi_agent_step()
					
				
				adv_reward = self.info["agents_rewards"][1]

				rewards.append(reward)
				adv_rewards.append(adv_reward)


				#Catch interruptions
				try:
					if self.env.unwrapped.done:
						break
				except AttributeError:
					pass

			#End of episode
			duration = time.time() - start_time
			self.after_all_episodes(self.episode,rewards,duration)
			self.after_some_episodes(self.episode,rewards)
			
		
	
	def run_multi_agent_focus_train(self, budget = 1, replay_episode=0):
		#self.budget = budget
		print('budget: ', budget)
		#last_episode_trigger = lambda ep: ep == budget - 1
		#self.wrapped_env = RecordVideo(self.env,video_folder=self.run_directory, episode_trigger= last_episode_trigger)

		#try:
		#	self.wrapped_env.unwrapped.set_record_video_wrapper(self.wrapped_env)
		#except AttributeError:
		#	pass

		for self.episode in range(budget):
			print('t: ', self.episode)
			terminal = False 
			self.reset(seed=replay_episode)
			rewards = []
				
			start_time = time.time()
				
			while not terminal:

					
				reward, terminal = self.retraining_step()
				rewards.append(reward)

				#Catch interruptions
				try:
					if self.env.unwrapped.done:
						break
				except AttributeError:
					pass
			self.ego_success = not(self.info['crashed_list'][0]) #succes is when the ego is not colliding with NPC nor ADV
			#success = not(self.info['crashed'])
			

			#End of episode
			duration = time.time() - start_time
			self.after_all_episodes(self.episode,rewards,duration)
			self.after_some_episodes(self.episode,rewards)
			if self.ego_success == True:
				print('break')
				break

	def run_multi_adversarial_retraining_episodes(self, list_of_agents, adv_file_list):

		list_of_adversarials = list_of_agents
		list_of_adversarials_file = adv_file_list

		for self.episode in range(self.num_episodes):
			
			start_time = time.time()
			#set the agent	
			#adversarial_agent = random.choice(list_of_adversarials)
			adv_choice = random.randint(0,len(list_of_adversarials)-1)

			adv_file = list_of_adversarials_file[adv_choice]
			self.agent_0  = list_of_adversarials[adv_choice]
			self.agent_0.eval() #changing the policy for adversarial agent
			print('agent_0: ', self.agent_0)

			terminal = False 
			self.reset(seed=self.episode)

			rewards = []
			adv_rewards = []
			while not terminal:
					
				self.mode = "retraining"
				reward, terminal = self.retraining_step()
					
				adv_reward = self.info["agents_rewards"][1]

				rewards.append(reward)
				adv_rewards.append(adv_reward)


				#Catch interruptions
				try:
					if self.env.unwrapped.done:
						break
				except AttributeError:
					pass

			#End of episode
			duration = time.time() - start_time
			self.after_all_episodes(self.episode,rewards,duration)
			self.after_some_episodes(self.episode,rewards)

			#save info into file
			episode_info = [self.episode, adv_file]

			this_file_name = str(self.data_folder_name) + 'adv_per_episode.csv'
			
			with open(this_file_name,'a') as f_object:
				writer_object = csv.writer(f_object)
				writer_object.writerow(episode_info)


	def after_all_episodes(self, episode, rewards, duration, all_rewards = None):

		rewards = np.array(rewards)
		gamma = self.agent.config.get("gamma", 1)
		#andrea modification
		self.total_reward_queue.append(sum(rewards))
		self.return_queue.append(sum(r*gamma**t for t, r in enumerate(rewards)))
		self.length_queue.append(len(rewards))
		


		crashed = self.info['crashed']
		if crashed == False:
			self.success_queue.append(1)
			self.success_counter += 1
		else:
			self.ego_adv_crashes += 1
			self.success_queue.append(0)

		ego_crashed = self.info['crashed_list'][0]
		if ego_crashed == False:
			self.ego_success_queue.append(1)
		else:
			self.ego_crashes += 1
			self.ego_success_queue.append(0)
		
		
		
		
		self.writer.add_scalar('episode/length', len(rewards), episode)
		self.writer.add_scalar('episode/total_reward', sum(rewards), episode)
		self.writer.add_scalar('episode/return', sum(r*gamma**t for t, r in enumerate(rewards)), episode)
		self.writer.add_scalar('episode/fps', len(rewards) / max(duration, 1e-6), episode)
		self.writer.add_histogram('episode/rewards', rewards, episode)

		self.writer.add_scalar('mean/mean_total_reward', np.mean(self.total_reward_queue), episode)
		self.writer.add_scalar('mean/mean_return', np.mean(self.return_queue), episode)
		self.writer.add_scalar('mean/mean_length', np.mean(self.length_queue), episode)
		self.writer.add_scalar('mean/success_mean', np.mean(self.success_queue), episode)
		self.writer.add_scalar('success_rate/final_success_rate', self.success_counter/(episode+1), episode)
		self.mean_success_rate = np.mean(self.success_queue)
		self.final_success_rate = self.success_counter/(episode+1)
		self.writer.add_scalar('mean/ego_success_mean', np.mean(self.ego_success_queue), episode)
		self.writer.add_scalar('success_rate/ego_crashes', self.ego_crashes, episode)
		print('self.mode: ', self.mode)
		if not(self.mode == "single_agent"):
			print('not single agent')
			adv_crashed = self.info['crashed_list'][1]
			if adv_crashed == False:
				self.adv_success_queue.append(1)
			else:
				self.adv_crashes += 1
				self.adv_success_queue.append(0)
		
			self.writer.add_scalar('mean/adv_success_mean', np.mean(self.adv_success_queue), episode)
			self.writer.add_scalar('success_rate/adv_crashes', self.adv_crashes, episode)
			self.writer.add_scalar('success_rate/ego_adv_crashes', self.ego_adv_crashes, episode)


		if all_rewards:

			self.ttc_queue.append(sum(all_rewards[0]))
			self.col_queue.append(sum(all_rewards[1]))
			self.rl_queue.append(sum(all_rewards[2]))
			self.hs_queue.append(sum(all_rewards[3]))
			self.or_queue.append(sum(all_rewards[4]))
			self.adv_queue.append(sum(all_rewards[5]))

			self.writer.add_scalar('rewards/time_to_collision_reward', np.mean(self.ttc_queue), episode)
			self.writer.add_scalar('rewards/collision_reward', np.mean(self.col_queue), episode)
			self.writer.add_scalar('rewards/right_lane_reward', np.mean(self.rl_queue), episode)
			self.writer.add_scalar('rewards/high_speed_reward', np.mean(self.hs_queue), episode)
			self.writer.add_scalar('rewards/on_road_reward', np.mean(self.or_queue), episode)
			self.writer.add_scalar('rewards/adv_reward', np.mean(self.adv_queue), episode)

		logger.info("Episode {} score: {:.1f}".format(episode, sum(rewards)))

	def after_some_episodes(self, episode, rewards,
							best_increase=1.1,
							episodes_window=50):
		if capped_cubic_video_schedule(episode):
			# Save the model
			if self.training and not(self.mode == "focus_train"):
				self.save_agent_model(episode)

		if self.training and not(self.mode == "focus_train"):
			# Save best model so far, averaged on a window
			best_reward, best_episode = self.best_agent_stats
			self.filtered_agent_stats += 1 / episodes_window * (np.sum(rewards) - self.filtered_agent_stats)
			if self.filtered_agent_stats > best_increase * best_reward \
				and episode >= best_episode + episodes_window:
				self.best_agent_stats = (self.filtered_agent_stats, episode)
				self.save_agent_model("best")

	def modify_obs_vector(self,obs_vector, option = 'zero'):

		custom_observation = np.delete(obs_vector,0,1)
		if option == 'zero':
			extra_column = np.array([0,0,0,0,0])


		if option == 'presence':
			extra_column = np.zeros(len(obs_vector))

			for i in range(len(obs_vector)):
				if obs_vector[i][1] != 0 or obs_vector[i][2] != 0:
					extra_column[i] = 1
		if option == 'negative_presence':
			extra_column = np.ones(len(obs_vector))
			for i in range(len(obs_vector)):
				x_dist = obs_vector[i][1] - obs_vector[0][1]
				if x_dist < 0:
					extra_column[i] = -1

		custom_observation = np.insert(custom_observation,0,extra_column,axis=1)
		return custom_observation
	
	def train_agent_2(self):
		self.training = True
		#change the policy of agent_0 (ego) to just act
		try:
			self.agent_0.eval()
		except AttributeError:
			pass

		self.run_multi_agent_episodes()
		self.close()
	
	def test_agent_2(self):
		self.training = False
		try:
			#changing the policy for both agents 
			self.agent_0.eval()
			self.agent.eval()
		except AttributeError:
			pass

		self.run_multi_agent_episodes(baseline=True)
		self.close()

	def retraining_mode(self, focus_train = False, replay_episode=0, budget=1):
		try:
			#print('try_working')
			#changing the policy for adversarial agent
			self.agent_0.eval()
			#self.agent.eval()
		except AttributeError:
			pass

		self.mode = "retraining"
		if focus_train:
			self.mode = "focus_train"
			self.run_multi_agent_focus_train(budget, replay_episode)
		
		else:
			self.run_multi_agent_episodes(retraining=True)
		self.close()
	def multi_adversarial_retraining_mode(self, list_of_agents, adv_file_list):
		#self.agent_0_file_list = adv_file_list
		self.mode = "retraining"
		self.run_multi_adversarial_retraining_episodes(list_of_agents, adv_file_list)
		self.close()
	
	def test_retrained_agent(self):
		self.training = False
		try:
			#changing the policy for both agents 
			self.agent_0.eval()
			self.agent.eval()
		except AttributeError:
			pass
		self.mode = "retraining"
		self.run_multi_agent_episodes(retraining=True)

	def reset(self, seed=0):
		seed = self.sim_seed + seed if self.sim_seed is not None else None
		self.observation, info = self.wrapped_env.reset()
			
		if not(self.mode == "focus_train"): #not including retraining
			print('entering if')
			self.agent.seed(seed)  # Seed the agent with the main environment seed
		
		self.agent.reset()
		if self.agent_0:
			self.agent_0.seed(seed)
			self.agent_0.reset
	
	def write_metadata(self):
		if not(self.mode == "focus_train"):
			if self.agent_0:
				metadata = dict(env=serialize(self.env), agent=serialize(self.agent),agent_0 = serialize(self.agent_0))
			else:
				metadata = dict(env=serialize(self.env), agent=serialize(self.agent))
			file_infix = '{}.{}'.format(id(self.wrapped_env), os.getpid())
			file = self.run_directory / self.METADATA_FILE.format(file_infix)
			with file.open('w') as f:
				json.dump(metadata, f, sort_keys=True, indent=4)

	def close(self):
		"""
			Close the evaluation.
		"""
		if self.training and not(self.mode == "focus_train"):
			self.save_agent_model("final")
		self.wrapped_env.close()
		self.writer.close()
		if self.close_env:
			self.env.close()


	
