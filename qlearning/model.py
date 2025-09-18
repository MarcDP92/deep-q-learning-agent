import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable

from settings import (
    UNITS_PER_LAYER,
    INPUT_SIZE,
    HIDDEN_SIZE_LSTM
)


class MLP(nn.Module):

    def __init__(self, input_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, UNITS_PER_LAYER)
        self.fc2 = nn.Linear(UNITS_PER_LAYER, UNITS_PER_LAYER)
        self.fc3 = nn.Linear(UNITS_PER_LAYER, UNITS_PER_LAYER)
        self.fc4 = nn.Linear(UNITS_PER_LAYER, UNITS_PER_LAYER)
        self.out = nn.Linear(UNITS_PER_LAYER, output_size)

    def forward(self, t):
        t = F.relu(self.fc1(t))
        t = F.relu(self.fc2(t))
        t = F.relu(self.fc3(t))
        t = F.relu(self.fc4(t))
        t = self.out(t)
        return t


class LSTM(nn.Module):

    def __init__(self, output_size, device):
        super().__init__()
        self.device = device
        self.num_layers = 1
        self.hidden_size = HIDDEN_SIZE_LSTM

        self.lstm1 = nn.LSTM(input_size=1, hidden_size=self.hidden_size,
                             num_layers=self.num_layers, batch_first=True)
        self.fc1 = nn.Linear(HIDDEN_SIZE_LSTM, UNITS_PER_LAYER)
        self.fc2 = nn.Linear(UNITS_PER_LAYER, UNITS_PER_LAYER)
        self.fc3 = nn.Linear(UNITS_PER_LAYER, UNITS_PER_LAYER)
        self.fc4 = nn.Linear(UNITS_PER_LAYER, UNITS_PER_LAYER)
        self.out = nn.Linear(UNITS_PER_LAYER, output_size)

    def forward(self, t):
        dim_0 = t.shape[0]
        t = torch.reshape(t, (dim_0, INPUT_SIZE, 1))
        h0 = Variable(torch.zeros(self.num_layers, t.size(0),
                                  self.hidden_size)).to(self.device)
        c0 = Variable(torch.zeros(self.num_layers, t.size(0),
                                  self.hidden_size)).to(self.device)
        _, (hn, cn) = self.lstm1(t, (h0, c0))
        hn = hn.view(-1, self.hidden_size)
        t = F.relu(self.fc1(hn))
        t = F.relu(self.fc2(t))
        t = F.relu(self.fc3(t))
        t = F.relu(self.fc4(t))
        t = self.out(t)
        return t
