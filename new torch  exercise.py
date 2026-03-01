import torch
from torch import nn
import matplotlib.pyplot as plt
weight=0.7
bias=0.3
start=0
end=1
step=0.02
x=torch.arange(start,end,step).unsqueeze(dim=1)
y=weight*x + bias
print(x,len(x))
print(y,len(y))

print('what is this ',x[:10],y[:10])
## create train split and test
train_split=int(0.8*len(x))
x_train,y_train=x[:train_split],y[:train_split]
x_test,y_test=x[train_split:],y[train_split:]
print(x_train,y_train,x_test,y_test)
print(len(x_train),len(y_train),len(x_test),len(y_test))
## visualize, the slit train test in agraph form
def plot_prediction(train_data=x_train,test_data=x_test,train_label=y_train,test_label=y_test):
    plt.figure(figsize=(10,5))
plt.scatter(x_train, y_train,c='b',s=4,label='train')
plt.scatter(x_test,y_test,c='r',s=4,label='test')
plt.scatter(x_train,y_train,c='g',s=4,label='prediction')
plt.legend(prop={'size':10})
plt.show()
##  linearRegression  model

class LinearRegressionModel(nn.Module):
    def __init__(self):
        super(LinearRegressionModel).__init__()
        self.weight = nn.Parameter(
            torch.randn(1, requires_grad=True, dtype=torch.float)
        )
        self.bias = nn.Parameter(
            torch.randn(1, requires_grad=True, dtype=torch.float)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x + self.bias


torch.manual_seed(42)
model_0 = LinearRegressionModel()

print(list(model_0.parameters()))
print(model_0.state_dict())


## prediction of model
with torch.inference_mode():
    model_0=LinearRegressionModel()
    y_preds=model_0(x_test)

loss_fn=nn.L1Loss()
optimizer=torch.optim.SGD(params=model_0.parameters(),lr=0.01)


## one  epoch in data
epochs=10
for epoch in range(epochs):
## model tain
 model_0.train()
## forwared  model
y_preds=model_0(x_train)
##loss
loss=loss_fn(y_preds,y_train)
##optimizer
optimizer.zero_grad()
## background
loss.backward()
## optimizer
optimizer.step()

model_0.eval()

## torch prediction
with torch.inference_mode():
    y_preds_new=model_0(x_test)

    ## testing
    with torch.infernce_mode():
        test_preds=model_0(x_test)
        test_loss=loss_fn(y_preds,y_test)
print(f"Epoch :{epoch},| Loss{loss},| Test Loss{test_loss}")
print(model_0.state_dict())

