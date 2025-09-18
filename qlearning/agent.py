import random
import torch


class Agent():
    '''
    The agent is the one that takes the actions.
    It uses the policy network to chose the best action
    (most rewarding), given an state.
    '''

    def __init__(self, strategy, num_actions, device):
        self.current_step = 0  # How many actions the agent has taken
        self.strategy = strategy  # Strategy defined by EpsilonGreedyStrategy()
        self.num_actions = num_actions  # Number of actions available
        self.qvalues = []  # Last Q-values calculated
        self.device = device  # Device where tensor calculations happen

    def change_action_by_stance(self, action, is_long):
        if not is_long:
            # Idle: Hold->Buy
            if action == 2:
                action = 1
        elif is_long:
            # Long: Buy->Hold
            if action == 1:
                action = 2
        return action

    def get_valid_qvalues(self, q_values, is_long):
        """
        If the agent is idle, disable the hold action.
        If the agent is long, disable the buy action.
        """
        if not is_long:  # If Idle, disable Hold
            q_values[0][2] = float('-inf')
        elif is_long:  # If Long, disable Buy
            q_values[0][1] = float('-inf')
        return q_values

    def select_action(self, state, policy_net, is_long, train_mode=True):
        '''
        Given an state and the policy network, we get a random number [0,1],
        then we check if its higher than the exploration rate.
        If so, it goes in explotation mode: choose most rewarding action.
        If no, it goes in exploration mode: choose a random action.
        '''
        # Getting exploration rate from EpsilonGreedyStrategy()
        explore_rate = self.strategy.get_exploration_rate(self.current_step)
        self.current_step += 1

        # Checking if exploring or exploiting
        if explore_rate > random.random() and train_mode:
            action = random.randrange(self.num_actions)  # Random Action
            action_value = self.change_action_by_stance(action, is_long)
        else:
            # Disabling the tracking of gradient (no updates of weights)
            # of the NN, since we are infering
            with torch.no_grad():
                q_values = policy_net(state)  # Using the model to get Q-values
                self.qvalues = []
                self.qvalues.append(q_values[0][0].item())
                self.qvalues.append(q_values[0][1].item())
                self.qvalues.append(q_values[0][2].item())
                q_values = self.get_valid_qvalues(q_values, is_long)
                action = q_values.argmax(dim=1)  # Action w/ highest Q-Value
                action_value = action.item()

        action_tensor = torch.tensor([action_value]).to(self.device)

        return action_tensor
