from statistics import LinearRegression

import torch
from matplotlib import pyplot as plt
from torch import nn
weight=0.7
bias=0.3
start=0
end=1
step=0.02
x=torch.arange(start,end,step)
y=weight*x + bias
print(x,y,len(x))
train_split=int(0.8 * len(x))
x_train=x[:train_split]
y_train=y[:train_split]
x_test=x[train_split:]
y_test=y[train_split:]
print(x_train,y_train,x_test,y_test,len(x_train),len(x_test))
## visiualize of the graph
def plot_prediction(train_data=x_train,train_label=y_train,test_data=x_test,test_label=y_test):
 plt.figure(figsize=(10,10))
plt.scatter(x_train,y_train,color='blue',label='train',s=8)
plt.scatter(x_train,y_train,color='red',label='train',s=2)
plt.legend(prop={'size':10})
plt.show()
## Linear regression model
class LinearRegressionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight=nn.parameter(torch.randn(1,requires_grad=True,dtype=torch.float))
        self.bias=nn.parameter(torch.randn(1,requires_grad=True,dtype=torch.float))

        def forward(self,x: torch.Tensor) -> torch.Tensor:
           return self.weight*x + self.bias


    torch.manual_seed(42)
model_0=LinearRegressionModel()
print(list(model_0.parameters()))
print(model_0.state_dict())
with torch.inference_model():
        y_preds=model_0(x_test)
        print(y_preds)
        print(y_preds.shape,y_test)
        ##  set up a loss function
loss_fn=nn.L1Loss
optimizer=torch.optim.SGD(params=model_0.parameters(),lr=0.01)
# training loop
epochs = 1

for epoch in range(epochs):
        model_0.train()

        y_preds = model_0(x_train)
        loss = loss_fn(y_preds, y_train)
        print(f"loss: {loss}")

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        model_0.eval()
        with torch.inference_mode():
            test_preds = model_0(x_test)
            test_loss = loss_fn(test_preds, y_test)

        if epoch % 10 == 0:
            print(f"Epoch {epoch} test loss: {test_loss}")

print(model_0.state_dict())
with torch.inference_mode():
        y_preds_new = model_0(x_test)
print(y_preds_new)
print(model_0.state_dict())
with torch .inference_mode():
    test_preds=model_0(x_test)
    print(test_preds)
    test_loss=loss_fn(test_preds, y_test)
    print(f"test loss: {test_loss}")
    print(model_0.state_dict())
## save loading model
from pathlib import Path
