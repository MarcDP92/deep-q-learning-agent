from math import exp


class EpsilonGreedyStrategy():
    '''
    This class will be of use to define
    the exploration vs exploitation balance.
    The agent has two ways of selecting actions, by exploration
    (which means uniformly random chose btwn possible actions),
    or by explotation (which means to chose the best action
    considering the reward). Inititally the agent will start by
    only exploring the actions to update the Q-values,
    so the initial exploration rate will be 1 [0,1],
    meaning there's 100% chance the agent will be in explore mode.
    But along the actions taken by the Agent  the exploration rate
    will decay by a defined epsilon greedy strategy.
    So the agent will exploit more and more thwough the course of the episodes.
    '''

    def __init__(self, start, end, decay):
        self.start = start  # Usually starts at 1 (100% prob exploring)
        self.end = end  # Usually end is around 0.01 (1% prob exploiting)
        self.decay = decay  # Decay rate of strategy

    def get_exploration_rate(self, current_step):
        '''
        By a given step this function returns the current exploration rate.
        It uses an exponential decay function (which means the exploration
        will decay in a form of an exponential function).
        '''
        return self.end + (self.start - self.end) * exp(-1 * current_step * self.decay)
