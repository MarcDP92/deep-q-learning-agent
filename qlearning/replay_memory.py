import random


class ReplayMemory():
    '''
    ReplayMemory() is the memory where the group of experiences are stored,
    and then sampled to train the NN.
    '''
    def __init__(self, capacity):
        self.capacity = capacity  # Number of experiences that can store.
        self.memory = []  # Actual memory
        self.push_count = 0  # Number of experiences added to memory

    def push(self, experience):
        '''
        Adds an experience to memory.
        '''
        # Checks if we exceeded the memory capacity
        if len(self.memory) < self.capacity:  # Not exceeded
            self.memory.append(experience)
        else:  # Capacity exceeded
            # Using mod so we cicledly add experiences to the memory.
            self.memory[self.push_count % self.capacity] = experience
        self.push_count += 1

    def sample(self, batch_size):
        '''
        Returns a group of samples (randomly) from the memory
        '''
        return random.sample(self.memory, batch_size)

    def can_provide_sample(self, batch_size):
        '''
        Returns true if we have enough experiences in
        the memory that has been pushed.
        '''
        return len(self.memory) >= batch_size
