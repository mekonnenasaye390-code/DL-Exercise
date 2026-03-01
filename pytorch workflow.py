import torch
from torch import nn, inference_mode
import matplotlib.pyplot as plt
weight=0.7
bias=0.3
start=0
end=1
step=0.02
x=torch.arange(start,end,step)
y=weight*x + bias
print(x)
print(y)
print(x[:10])
print(x[:10])
print(len(x),len(y))

## create train/test split
train_split=int(0.8*len(x))
x_train,y_train=x[:train_split],y[:train_split]
x_test,y_test=x[train_split:],y[train_split:]
print(x_train)
print(y_train)
print(x_test)
print(y_test)
print(len(x_train),len(y_train),len(x_test),len(y_test))
## visualize visualize visualize
"""
def plot_prediction(train_data=x_train,train_labels=y_train,test_data=x_test,test_labels=y_test):
 plt.figure(figsize=(10,10))
plt.scatter(x_train,y_train,color='red',s=4,label='train')
plt.scatter(x_test,y_test,color='blue',s=4,label='test')
plt.legend()
plt.show()
"""
## model train
class LinearRegressionModel(nn.Module):
 def __init__(self):
  super().__init__()
  self.weights = nn.Parameter(torch.randn(1, requires_grad=True, dtype=torch.float))
  self.bias = nn.Parameter(torch.randn(1, requires_grad=True, dtype=torch.float))

 def forward(self, x: torch.Tensor) -> torch.Tensor:
  return self.weights * x + self.bias
## check the content of pytorch model
torch.manual_seed(42)
model_0=LinearRegressionModel()
print(list(model_0.parameters()))
print(model_0.state_dict())
## prediction of the code
with torch.inference_mode():
 y_preds=model_0(x_test)
print(y_preds)
with torch.no_grad():
 y_preds=model_0(x_test)
print('no_grad',y_preds)
 ## calculate loss
loss_fn=nn.L1Loss()
optimizer=torch.optim.SGD(params=model_0.parameters(),lr=0.01)
print('loss_fn',loss_fn)
## based on the epoch
epochs=100
for epoch in range(epochs):
 model_0.train()
 y_pred=model_0(x_train)
 loss=loss_fn(y_pred,x_train)
 optimizer.zero_grad()
 loss.backward()
 optimizer.step()
 model_0.eval()

with inference_mode():
 y_preds=model_0(x_test)
 test_loss=loss_fn(y_preds,x_test)
 if epoch % 10 == 0:
  print(epoch,loss,test_loss)
 print('test_loss',test_loss)

