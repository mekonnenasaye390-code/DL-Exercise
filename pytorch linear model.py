
import torch
from torch import nn
import matplotlib.pyplot as plt
weight = 0.7
bias = 0.3

start = 0
end = 1
step = 0.02

x = torch.arange(start, end, step)
y = weight * x + bias

train_split = int(0.8 * len(x))
x_train = x[:train_split]
y_train = y[:train_split]
x_test = x[train_split:]
y_test = y[train_split:]
class LinearRegressionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(1,requires_grad=True,dtype=torch.float))
        self.bias = nn.Parameter(torch.zeros(1,requires_grad=True,dtype=torch.float))
        self.bias = nn.Parameter(torch.randn(2))
        def forward(self,x:torch.Tensor)->torch.Tensor:
            return self.weight * x + self.bias

class LinearRegressionModelV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_layer=nn.Linear(in_features=1,out_features=1,bias=True)
        def forward(self,x:torch.Tensor ) -> torch.Tensor:
            return self.linear_layer(x)
        ## set the manual seed
        torch.manual_seed(42)
        model_1=LinearRegressionModelV2()
print(x_train[:5],y_train[:5])