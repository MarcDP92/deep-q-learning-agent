import torch
from qlearning.experience import Experience


def extract_tensors(experiences):
    '''
    Given a group of experiences as a tensor, it returns 4 different tensors:
    One for the group of states, another for the actions, then for the rewards
    and another for the next_states.
    '''
    # Convert batch of Experiences to Experience of batches
    batch = Experience(*zip(*experiences))

    t1 = torch.cat(batch.state)
    t2 = torch.cat(batch.action)
    t3 = torch.cat(batch.reward)
    t4 = torch.cat(batch.next_state)
    t5 = batch.is_long

    return (t1, t2, t3, t4, t5)
