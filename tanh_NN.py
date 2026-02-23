import torch
import torch.nn as nn

class AssignmentNetwork(nn.Module):
    def __init__(self):
        super(AssignmentNetwork, self).__init__()

        # 2 inputs, 2 hidden neurons, and 1 output
        self.hidden_layer = nn.Linear(2, 2)
        self.output_layer = nn.Linear(2, 1)

        # use tanh activation
        self.tanh = nn.Tanh()

        # initialize weights randomly within [-0.5, 0.5]
        nn.init.uniform_(self.hidden_layer.weight, -0.5, 0.5)
        nn.init.uniform_(self.output_layer.weight, -0.5, 0.5)

        # set the biases
        with torch.no_grad():
            self.hidden_layer.bias.fill_(0.5)  # b1 = 0.5
            self.output_layer.bias.fill_(0.7)  # b2 = 0.7

    def forward(self, x):
        x = self.tanh(self.hidden_layer(x))
        x = self.tanh(self.output_layer(x))
        return x

model = AssignmentNetwork()
sample_input = torch.tensor([0.5, -0.2])
output = model(sample_input)

print("Professional Network Output:", output.item())