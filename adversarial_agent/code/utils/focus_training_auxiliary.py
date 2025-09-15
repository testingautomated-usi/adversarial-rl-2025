import pandas as pd
import numpy as np
import random
import datetime, os
from exec_functions.retrain_agent_1 import retrain_agent_1
from exec_functions.random_retrain_agent_1 import random_retrain_agent_1


def read_failures(df):
    
    filtered_df = df[df['success'] == False]
    filtered_df = filtered_df[['success', 'episode','seed']]
    #print(filtered_df)
    list_of_failures = filtered_df.to_dict('index')
    print('list of failures: ', list_of_failures)

    return list_of_failures

def focus_train_agent_1(list_of_failures, budget, ego_file,adv_file,  env='highway-v0', ego_config = None, adversaril_config =None, model_json_ego = 'models/ddqn.json', model_json_adv = 'models/ddqn.json', number_of_episodes=2000, callback_fn=None, maxlen_queue = 5, save_model = None, option = 'zero', factor= 1.0, seed = None):
    print('b: ', budget)
    
    run_folder = 'run_{}_{}'.format(datetime.datetime.now().strftime('%Y%m%d-%H%M%S'), os.getpid())
    print('run_folder: ', run_folder)
    counter = 0
    success_counter = 0 
    dificulty_level = None
    for failure_id in list_of_failures:
        print('c: ', counter)
        failure = list_of_failures[failure_id]
        seed = failure['seed']
        replay_episode = failure['episode']

        print(failure)
        print('ep: ', replay_episode)
        success = False
        
        if model_json_adv == '../models/random.json':
            print('random')
            ego_adv_crashes, ego_crashes, adv_crashes, episode, directory, file_name, final_success_rate, mean_success_rate, success, final_episode = random_retrain_agent_1(ego_file, env, ego_config, adversaril_config, model_json_ego, model_json_adv, number_of_episodes, callback_fn, maxlen_queue, save_model, option, factor, seed, focus_train = True, replay_episode=replay_episode, budget=budget)
        else:
            print('not-random')
            ego_adv_crashes, ego_crashes, adv_crashes, episode, directory, file_name, final_success_rate, mean_success_rate, success, final_episode =retrain_agent_1(ego_file,adv_file, env=env, ego_config = ego_config, adversaril_config =adversaril_config, model_json_file = model_json_ego, number_of_episodes=number_of_episodes, callback_fn=callback_fn, maxlen_queue = maxlen_queue, save_model = save_model, option = option, factor= factor, seed = seed, focus_train=True, budget=budget, replay_episode=replay_episode, run_folder=run_folder)
        
        #success = not(crashed)
        #ego_success = not(ego_crashed)
        #success = random.choice([True, False])

        if success:
            dificulty_level = (final_episode+1)/budget #+1 because it starts in zero
            success_counter+=1
        else:
            dificulty_level = np.inf
            
        print('c: ', counter)
        print('success: ', success)

        
        print('dificulty: ', dificulty_level)
        counter+= 1      
        
        failure["focus_training"] = success
        failure["dificulty_level"] = dificulty_level
        
    
    print(list_of_failures)


    return list_of_failures, success_counter

def update_failures_file_after_focus_train(failures_dic, df,save_path):

    #df = pd.read_csv(file_path, index_col=0)
    print(df)
    for id in failures_dic:
        print(id)
        failure = failures_dic[id]
        failure_ep = failure['episode']
        print(failure['focus_training'])
        #print(failure['replay_with_IDM'])
        #df.loc[id,'focus_train'] = failure['focus_training']
        df.loc[df['episode'] == failure_ep,'focus_train'] = failure['focus_training']
        df.loc[df['episode'] == failure_ep, 'dificulty_level'] = failure['dificulty_level']
        #df.loc[df['episode'] == failure_ep,'replay_with_IDM'] = failure['replay_with_IDM']
        #print(df[id])
    #print(df)
    #print('file_path: ', file_path)
    df.to_csv(save_path)
    return df

def calculate_valid_success_rate(focus_training_df):
    print('shape: ', focus_training_df.shape)