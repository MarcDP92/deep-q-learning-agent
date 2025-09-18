from statistics import mean


class MetricsTracker():
    '''
    It keeps track of the metrics of the agent's performance.
    '''

    def __init__(self, price):
        self.price = price

        self.money_steps = []
        self.money_ep = []
        self.best_money = 0

        self.actions_steps = []
        self.success_ops = 0
        self.total_ops = 0

        self.mse_steps = []
        self.mse_all_steps = []
        self.mse_ep = []
        self.best_mse = 0

        self.rewards_steps = []
        self.rewards_ep = []
        self.best_reward = 0

        self.best_index = -1

        self.qvalues_steps = []

    def reset_steps(self):
        """
        The function resets the values of the lists that
        are used to store the values.
        """
        self.money_steps = []
        self.actions_steps = []
        self.mse_steps = []
        self.rewards_steps = []
        self.qvalues_steps = []

    def reset_episodes(self):
        """
        It resets episodes fields.
        """
        self.money_ep = []
        self.mse_ep = []
        self.mse_all_steps = []
        self.rewards_ep = []

    def add_step(self, money, action, mse, reward, qvalues):
        """
        It takes in the current money, action, mse, reward,
        and qvalues, and appends them to the corresponding lists.

        It also calculates the cumulative reward and appends it to the list.
        """
        self.money_steps.append(money)
        self.actions_steps.append(action)
        self.mse_all_steps.append(mse)
        self.mse_steps.append(mse)
        self.qvalues_steps.append(qvalues)

        # Cumulative reward calculation
        if len(self.rewards_steps) > 0:
            last_accum_reward = self.rewards_steps[len(self.rewards_steps) - 1]
        else:
            last_accum_reward = 0
        accum_reward = last_accum_reward + reward
        self.rewards_steps.append(accum_reward)

    def add_episode(self):
        """
        By using the data tracked in the steps of the episode, it appends it
        to another variable that contains all the info on the episodes.
        """
        mean_mse_ep = mean(self.mse_steps)
        self.mse_ep.append(mean_mse_ep)

        last_money = self.money_steps[len(self.money_steps) - 1]
        self.money_ep.append(last_money)

        last_cumulative_reward = self.rewards_steps[len(self.rewards_steps) - 1]
        self.rewards_ep.append(last_cumulative_reward)

        # Best metrics
        self.best_reward = max(self.rewards_ep)
        self.best_index = self.rewards_ep.index(self.best_reward)
        self.best_money = self.money_ep[self.best_index]
        self.best_mse = self.mse_ep[self.best_index]
