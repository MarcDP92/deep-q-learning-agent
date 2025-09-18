from collections import namedtuple

'''
This tuple subclass (tuple is an unmutable list of objects),
contains a state, action, next_state and reward.
A batch of Experiences will be recorded in the Replay Memory
and then sampled for the NN training.
'''
Experience = namedtuple(
    'Experience',
    ('state', 'action', 'next_state', 'reward', 'is_long')
)
'''
e = Experience(2,3,1,4)
print(e)
'''
