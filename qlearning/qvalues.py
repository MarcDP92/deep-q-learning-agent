import numpy as np


class QValues():
    '''
    Class used as a namespace to call the functions that return
    the q-values for the current state, and the next state.
    These methods are used to train both the policy network (current states)
    and the target network (next states).
    '''

    @staticmethod
    def get_current(policy_net, states, actions):
        '''
        Getting the rewards of for each current states-action pair.
        '''
        # Calculating Q-values with Policy Network
        qvalues = policy_net(states)

        # gather() will filter the qvalues of the actions taken in each state
        return qvalues.gather(dim=1, index=actions.unsqueeze(-1))

    @staticmethod
    def get_next(target_net, next_states, is_longs):
        """
        For each state in the batch, get the maximum Q-value for
        the next state, but if the action is invalid,
        set the Q-value to -infinity.
        """
        # Calculating Q-values with Target Network
        qvalues = target_net(next_states)

        # Getting valid qvalues depending if is_long
        i_inf = [[i, 1] if is_longs[i] else [i, 2]
                 for i in range(0, len(is_longs))]
        i_inf = np.asarray(i_inf)
        qvalues[i_inf[:, 0], i_inf[:, 1]] = float('-inf')

        return qvalues.max(dim=1)[0].detach()
