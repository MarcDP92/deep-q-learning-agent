import numpy as np
import logging
import sys
from settings import (
    ALFA
)


def init_logger():
    """
    It creates a logger that writes to both the console and a file.
    """
    logging.basicConfig(filename='files/result/result.log',
                        filemode='w',
                        format='%(message)s',
                        encoding='utf-8',
                        level=logging.INFO)
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))


def title(title):
    """
    It prints a title.
    """
    logging.info('\n--------------')
    logging.info(f'{title}')
    logging.info('--------------')


def env_step(timestep, price, is_long, action, reward, money):
    """
    It prints out the timestep, price, is_long, action, reward, and money
    in each step.
    """
    print(f'Timestep = {timestep}', end=', ')
    print(f'Price = {price}', end=', ')
    print(f'Is Long? = {is_long}', end=', ')
    print(f'Action = {action}', end=', ')
    print(f'Reward = {reward}', end=', ')
    print(f'Money = {np.round_(money, decimals=2)}')


def test_info(loss, accum_reward,  money_available):
    """
    The function takes in the loss, accumulated reward,
    and money available and prints them out in a nice format.
    """
    logging.info(f'MSE = {np.round(loss, decimals=2)}, '
                 f'Accumulated Reward = {np.round(accum_reward, decimals=2)}, '
                 f'Final Money = ${np.round_(money_available, decimals=2)}')


def training_episode_info(episode, loss, accum_reward, money_available):
    """
    It takes in the episode number, the loss, the accumulated reward,
    and the money available, and logs a message to the console.
    """
    logging.info(f'Episode {episode}, '
                 f'MSE = {np.round(loss, decimals=2)}, '
                 f'Accumulated Reward = {np.round(accum_reward, decimals=2)}, '
                 f'Final Money = ${np.round_(money_available, decimals=2)}')


def best_training(episode, loss, accum_reward, money_available):
    """
    It prints the best metrics as a train summary.
    """
    title('Summary Train')
    logging.info(f'Best Episode = {episode}, '
                 f'MSE = {np.round(loss, decimals=2)}, '
                 f'Reward = {np.round(accum_reward, decimals=2)}, '
                 f'Money = ${np.round_(money_available, decimals=2)}')


def operations(success, total):
    logging.info(f'Positive Operations = {success}, '
                 f'Total Operations = {total}')


def hypothesis(p):
    """
    Prints the result of the hypothesis test.
    If the p-value is less than the significance level,
    then we reject the null hypothesis.
    """
    logging.info(f'p-value = {p}')
    logging.info(f'alfa = {ALFA}')
    if p < ALFA:
        logging.info('Alternative Hypothesis Accepted')
        logging.info('Bot strategy improves benefits')
    else:
        logging.info('Null Hypothesis Accepted')
        logging.info('Bot strategy does not improve benefits')


def log(text):
    """
    It takes a string as an argument and logs it to the console.
    """
    logging.info(text)
