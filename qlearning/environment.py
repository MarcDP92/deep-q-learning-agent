import torch
import numpy as np
import tools.console_displayer as displayer

from settings import (
    TRADE_FEE,
    COST_BUY,
    INITIAL_MONEY,
    MONEY_LIMIT,
    INPUT_SIZE,
    OUTPUT_SIZE,
    PRINT_STEP_TRAINING
)


class EnvManager():
    '''
    This class is in charge of giving out the current state of the market
    (extracted from a dataframe), and calculating the reward for each action
    taken by the agent.
    '''

    def __init__(self, device, states, prices):
        '''
        Initializes all fields and sets the environment
        to its initial state with reset().
        '''
        # Device where tensor calculations happens
        self.device = device

        # States of the environment
        self.states = states

        # Prices of the asset
        self.prices = prices

        # Resets Environment
        self.reset()

    def reset(self):
        '''
        Updates fields with initial values, so the environment
        goes to its initial state.
        '''
        # Current row of dataframe (starts at 0)
        self.current_step = 0
        # Rather or not the agent can continue
        self.done = False
        # Money available at the beginning
        self.money_available = INITIAL_MONEY
        # Is the Agent in a long position?
        self.is_long = False
        # Buying price is negative (not bought yet)
        self.buying_price = -1.0
        # Get 1st state
        self.state = self.get_state()

    def num_actions_available(self):
        '''
        Returns the num of action available by the agent.
        '''
        return OUTPUT_SIZE

    def take_action(self, action):
        '''
        Given an action (0 hold, 1 buy, 2 sell) as tensor and the amount
        of money we get the reward with the function step(action).
        Returns the reward in tensor format.
        '''
        # We only care about the reward and done flag (update field).
        _, reward, self.done = self.step(action.item())  # Receives 0, 1 or 2.
        return torch.tensor([reward], device=self.device)

    def get_state(self):
        '''
        Gets the current step of the environment.
        1 state is the group of data that describe that moment.
        '''
        # Transforming data to tensor first then return
        if self.done:
            state = np.array([[0] * INPUT_SIZE])
            state_tensor = torch.tensor(state, dtype=torch.float,
                                        device=self.device)
        else:
            state_tensor = self.states[self.current_step]

        return state_tensor

    def get_reward(self, price_t, price_t_1, action):
        # Reward calculation
        if action == 0:  # Cash
            # Always 0
            reward = 0

            if self.is_long:
                price_diff = price_t - self.buying_price
                price_diff_perc = price_diff / self.buying_price
                self.money_available += self.money_available * price_diff_perc
                cost = TRADE_FEE * self.money_available
                self.money_available -= cost  # Minus trade fee

                self.is_long = False
        elif action == 1:  # Buy
            # Trading fee cost
            cost = TRADE_FEE * self.money_available

            # Reward depends on price and cost
            reward = price_t_1 - price_t - COST_BUY

            self.money_available -= cost  # Minus trade fee
            self.buying_price = price_t  # Store price of buying

            self.is_long = True
        elif action == 2 and self.buying_price >= 0:  # Hold
            # Reward depends on price
            reward = price_t_1 - price_t
        else:
            reward = 0

        return reward

    def step(self, action):
        '''
        Given an action (Cash:0, Buy:1, Hold:2) returns a tuple with
        the environment observation, reward and whether or not
        the episode ended, result of executing the agent's action.
        '''
        price_t = float(self.prices[self.current_step])

        # Next step of the state
        self.current_step += 1

        # If there's no more data then we finish.
        if self.current_step < len(self.states):
            self.done = False
            # In case of loosing too much money we stop the bot
            if self.money_available < MONEY_LIMIT:
                self.done = True
        else:
            self.done = True

        if not self.done:
            price_t_1 = float(self.prices[self.current_step])
            reward = self.get_reward(price_t, price_t_1, action)
        else:
            reward = 0.0

        self.state = self.get_state()

        if PRINT_STEP_TRAINING:
            displayer.env_step(self.current_step-1, price_t, self.is_long,
                               action, reward, self.money_available)

        # Return step information
        return self.state, reward, self.done
