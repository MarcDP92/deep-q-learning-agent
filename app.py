import numpy as np
import pandas as pd
import random

import pickle

import time

# PyTorch Libraries
import torch
import torch.optim as optim
import torch.nn.functional as F

from itertools import count

import tools.data_handler as dater
import tools.console_displayer as displayer
from tools.visualizer import Visualizer
from tools.metrics import MetricsTracker

from qlearning.model import MLP, LSTM
from qlearning.environment import EnvManager
from qlearning.greedy_strategy import EpsilonGreedyStrategy
from qlearning.agent import Agent
from qlearning.replay_memory import ReplayMemory
from qlearning.experience import Experience
from qlearning.tensor_processing import extract_tensors
from qlearning.qvalues import QValues


# Importing settings
from settings import (
    LIVE_MODE,
    INITIAL_MONEY,
    INPUT_SIZE,
    OUTPUT_SIZE,
    BATCH_SIZE,
    GAMMA,
    EPSILON_START,
    EPSILON_END,
    EPSILON_DECAY,
    TARGET_UPDATE,
    MEMORY_SIZE,
    LEARNING_RATE,
    NUM_EPISODES_TRAIN,
    NUM_EPISODES_TEST,
    PLOT_DATASETS,
    PLOT_TRAINING_SUMMARY,
    PLOT_TEST_SUMMARY,
    PLOT_HYPOTHESIS_TEST,
    PRINT_TRAINING_SUMMARY,
    LOAD_MODEL,
    SAVE_MODEL,
    PATH_MODEL,
    FILENAME_MODEL,
    MODEL_ARCH,
    DATA_PATH,
    TEST_FILENAME,
    TRAIN_FILENAME,
    SEED
)


def set_seeds() -> None:
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_data():
    # Getting data
    data_train = pd.read_csv(DATA_PATH+TRAIN_FILENAME)
    data_test = pd.read_csv(DATA_PATH+TEST_FILENAME)

    # We don't need all the data from the API
    data_train = dater.filter_useful_data(data_train)
    data_test = dater.filter_useful_data(data_test)

    # Adding previous Candlesticks to a row
    data_train = dater.add_prev_klines(data_train)
    data_test = dater.add_prev_klines(data_test)

    # Saving original prices
    prices_train = data_train.loc[:, 'Open'].values.copy()
    prices_test = data_test.loc[:, 'Open'].values.copy()

    # Transforming to numpy's array
    data_train = np.asarray(data_train)
    data_test = np.asarray(data_test)

    # Feature scaling
    data_train = dater.scale_all_states(data_train)
    data_test = dater.scale_all_states(data_test)

    return data_train, data_test, prices_train, prices_test


def initialize_model(train_mode, device, policy_net):
    if train_mode:
        # Initializing Models for policy and target network
        # and putting them into device
        # Selecting the right model architecure
        if MODEL_ARCH == 'MLP':
            policy_net = MLP(INPUT_SIZE, OUTPUT_SIZE).to(device)
            target_net = MLP(INPUT_SIZE, OUTPUT_SIZE).to(device)
        elif MODEL_ARCH == 'LSTM':
            policy_net = LSTM(OUTPUT_SIZE, device).to(device)
            target_net = LSTM(OUTPUT_SIZE, device).to(device)

        # Setting up target network with weights
        # of policy network (same random init)
        target_net.load_state_dict(policy_net.state_dict())
        target_net.eval()  # Not in training mode
    else:
        target_net = policy_net
        policy_net.eval()
        target_net.eval()

    return policy_net, target_net


def display_episode(train_mode, episode, tracker, money_available):
    if train_mode:
        displayer.training_episode_info(episode,
                                        tracker.mse_ep[episode],
                                        tracker.rewards_ep[episode],
                                        money_available)
    else:
        displayer.test_info(tracker.mse_ep[episode],
                            tracker.rewards_ep[episode],
                            money_available)


def display_summary(train_mode, start_time, tracker):
    if train_mode:
        displayer.title('Timekeeper')
        end_time = time.perf_counter()
        lapsed_seconds = end_time - start_time
        displayer.log(f'Training time has been {lapsed_seconds} seconds')

        if PLOT_TRAINING_SUMMARY:
            viz.plot_metrics_train(tracker.mse_ep,
                                   tracker.mse_all_steps,
                                   tracker.rewards_ep,
                                   tracker.money_ep)

        if PRINT_TRAINING_SUMMARY:
            displayer.best_training(tracker.best_index, tracker.best_mse,
                                    tracker.best_reward, tracker.best_money)
    else:
        buy_sell = dater.from_actions_to_buy_sell(tracker.actions_steps,
                                                  tracker.price)
        success_ops, total_ops = dater.get_operations(buy_sell)
        displayer.operations(success_ops, total_ops)

        if PLOT_TEST_SUMMARY:
            viz.plot_metrics_test(buy_sell,
                                  tracker.price,
                                  tracker.money_steps,
                                  tracker.qvalues_steps,
                                  tracker.rewards_steps)

        if PLOT_HYPOTHESIS_TEST:
            displayer.title('Hypothesis Test')
            buy_hold = dater.get_strategy(tracker.price, INITIAL_MONEY)
            bot_prices = [reward + tracker.price[0]
                          for reward in tracker.rewards_steps]
            bot = dater.get_strategy(bot_prices, INITIAL_MONEY)
            dater.hypothesis_test(bot, buy_hold)
            viz.plot_hypothesis_test(bot, buy_hold)


def simulate(data, prices, tracker, device, train_mode, policy_net=None):

    # Timekeeper
    if train_mode:
        start_time = time.perf_counter()
    else:
        start_time = None

    # Initializing Deep Q-Classes
    em = EnvManager(device, data, prices)
    strategy = EpsilonGreedyStrategy(EPSILON_START, EPSILON_END, EPSILON_DECAY)
    agent = Agent(strategy, em.num_actions_available(), device)
    memory = ReplayMemory(MEMORY_SIZE)

    policy_net, target_net = initialize_model(train_mode, device, policy_net)

    if train_mode:
        # Weight adjustment optimizer, weights of policy net
        # are the ones that will be updated
        optimizer = optim.Adam(params=policy_net.parameters(),
                               lr=LEARNING_RATE)
        num_episodes = NUM_EPISODES_TRAIN
    else:
        tracker.price = prices
        tracker.reset_episodes()
        num_episodes = NUM_EPISODES_TEST

    # Train Agent
    for episode in range(num_episodes):
        em.reset()
        state = em.get_state()
        tracker.reset_steps()

        for timestep in count():
            action = agent.select_action(state, policy_net, em.is_long,
                                         train_mode=train_mode)
            reward = em.take_action(action)
            next_state = em.get_state()

            if not em.done:
                memory.push(Experience(state, action, next_state,
                                       reward, em.is_long))

            state = next_state

            if memory.can_provide_sample(BATCH_SIZE):
                # Getting randomly sampled experiences
                experiences = memory.sample(BATCH_SIZE)

                # Each experience has an state, an action,
                # a reward and the next state
                states, actions, rewards, next_states, \
                    is_longs = extract_tensors(experiences)

                # Calculating the Q-values for each experience
                current_q_values = QValues.get_current(policy_net,
                                                       states,
                                                       actions)
                next_q_values = QValues.get_next(target_net,
                                                 next_states,
                                                 is_longs)
                target_q_values = (next_q_values * GAMMA) + rewards

                # Calculating the loss between the q-values
                # predicted and the target ones
                loss = F.mse_loss(current_q_values,
                                  target_q_values.unsqueeze(1))

                if train_mode:
                    for param in policy_net.parameters():
                        param.grad = None
                    loss.backward()
                    optimizer.step()

                tracker.add_step(em.money_available, action.item(),
                                 loss.item(), reward.item(), agent.qvalues)
            else:
                tracker.add_step(em.money_available, action.item(),
                                 0.1, reward.item(), agent.qvalues)

            if em.done:
                tracker.add_episode()
                display_episode(train_mode, episode, tracker,
                                em.money_available)
                break

        if episode % TARGET_UPDATE == 0:
            target_net.load_state_dict(policy_net.state_dict())

    display_summary(train_mode, start_time, tracker)

    return policy_net


def transform_live_data(data):
    # We don't need all the data from the API
    data = dater.filter_useful_data(data)

    # Adding previous Candlesticks to a row
    data = dater.add_prev_klines(data)
    data.reset_index(drop=True, inplace=True)

    # Saving original prices
    price = data.loc[:, 'Open'].values.copy()

    # Transforming to numpy's array
    data = np.asarray(data)

    # Feature scaling
    data = dater.scale_all_states(data)

    return data, price


def live_mode():
    displayer.title('Live Mode')
    displayer.title('Loading Model')

    # Selecting the right model architecure
    if MODEL_ARCH == 'MLP':
        policy_net = MLP(INPUT_SIZE, OUTPUT_SIZE).to(device)
    elif MODEL_ARCH == 'LSTM':
        policy_net = LSTM(OUTPUT_SIZE, device).to(device)
    displayer.log('Model loaded')

    policy_net.load_state_dict(torch.load(PATH_MODEL+FILENAME_MODEL, map_location=torch.device(device)))
    strategy = EpsilonGreedyStrategy(EPSILON_START, EPSILON_END, EPSILON_DECAY)
    agent = Agent(strategy, OUTPUT_SIZE, device)

    # Getting last data from Binance API
    displayer.title('Fetching Data')
    data = dater.fetch_last_data(INPUT_SIZE)

    # Transform data to pass it to the model
    state, price = transform_live_data(data)

    state = torch.tensor(state, dtype=torch.float, device=device)

    displayer.log('Data ready')

    displayer.title('Choosing Action')
    is_long = pickle.load(open(DATA_PATH+'test.pkl', 'rb'))
    action = agent.select_action(state, policy_net, is_long, train_mode=False).item()
    displayer.log(f'Action chosen is {action}')
        
    displayer.title('Executing Action')
    if action == 1 and not is_long:
        is_long = True
        dater.execute_order('BTCUSDT', 'BUY')
    elif action == 0 and is_long:
        is_long = False
        dater.execute_order('BTCUSDT', 'SELL')
    
    pickle.dump(is_long, open(DATA_PATH+'test.pkl', 'wb'))
    


if __name__ == '__main__':
    # Setting up logging
    displayer.init_logger()

    # Setting seed to get always the same result
    set_seeds()

    # Defining device used by NNs
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # device = 'cpu'
    displayer.log(f'Using device {device}')

    displayer.log(f'Model Architecture is {MODEL_ARCH}')

    if LIVE_MODE:
        live_mode()
    else:
        # Init Plot Manager
        viz = Visualizer()

        # Getting Data
        data_train, data_test, prices_train, prices_test = load_data()

        # Plotting Datasets if required
        if PLOT_DATASETS:
            viz.plot_datasets(prices_train, prices_test)

        # Init metrics manager
        tracker = MetricsTracker(prices_train)

        # Transforming data to tensors and passing to device,
        # then adding extra dimension
        data_train_t = torch.tensor(data_train, dtype=torch.float,
                                    device=device)
        data_train_t = torch.unsqueeze(data_train_t, dim=1)
        data_test_t = torch.tensor(data_test, dtype=torch.float,
                                device=device)
        data_test_t = torch.unsqueeze(data_test_t, dim=1)

        # In case we want to load a pretrained model
        if LOAD_MODEL:
            displayer.title('Loading Model')

            # Selecting the right model architecure
            if MODEL_ARCH == 'MLP':
                policy_net = MLP(INPUT_SIZE, OUTPUT_SIZE).to(device)
            elif MODEL_ARCH == 'LSTM':
                policy_net = LSTM(OUTPUT_SIZE, device).to(device)

            policy_net.load_state_dict(torch.load(PATH_MODEL+FILENAME_MODEL,
                                                map_location=torch.device(device)))

            strategy = EpsilonGreedyStrategy(EPSILON_START, EPSILON_END,
                                            EPSILON_DECAY)
            agent = Agent(strategy, OUTPUT_SIZE, device)
        else:  # If not, we have to train the model
            displayer.title('Training Model')

            # Returns the trained model and the agent that uses it
            policy_net = simulate(data_train_t, prices_train,
                                tracker, device, train_mode=True)

            if SAVE_MODEL:
                displayer.title('Saving Model')
                torch.save(policy_net.state_dict(), PATH_MODEL+FILENAME_MODEL)

        # Testing the Agent with unseen data
        displayer.title('Evaluating Model')
        simulate(data_test_t, prices_test, tracker, device, False, policy_net)
