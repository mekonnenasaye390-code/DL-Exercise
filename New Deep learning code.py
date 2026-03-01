import torch
import matplotlib.pyplot as plt
from torch import nn

weight=0.5
bias=0.3
start=0
end=1
step=0.03

x=torch.arange(start,end,step).squeeze()
y=weight*x + bias
train_split=int(0.8*len(x))
x_train,y_train=x[:train_split],y[:train_split]
x_test,y_test=x[train_split:],y[train_split:]
# plt.scatter(x_train,y_train,c='blue',s=4,label='train')
# plt.scatter(x_test,y_test,c='red',s=4,label='test')

class LinearRegressionModel(nn.Module):
    def __init__(self):
        super(LinearRegressionModel,self).__init__()

        self.weight=nn.Parameter(torch.randn(1,requires_grad=True,dtype=torch.float))
        self.bias=nn.Parameter(torch.randn(1,requires_grad=True,dtype=torch.float))

    def forward(self,x:torch.Tensor)->torch.Tensor:

     return self.weight*x + self.bias

    torch.manual_seed(42)
model_0=LinearRegressionModel()
print(model_0)
print(list(model_0.parameters()))
print(model_0.bias)

with torch.inference_mode():
    y_pred=model_0(x_train)
    print('y_pred',y_pred)

    loss_fn=nn.L1Loss()
    optimizer=torch.optim.SGD(model_0.parameters(),lr=0.01)

    epochs=10
for epoch in range(epochs):
        model_0.train()
        y_pred=model_0(x_train)
        loss=loss_fn(y_pred,y_train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
model_0.eval()
print(model_0.weight)
print(model_0.bias)
print(list(model_0.parameters()))
print(list(model_0.bias))

with torch.inference_mode():
    test_pred=model_0(x_test)
    test_loss=loss_fn(test_pred,y_test)
    print('test_loss',test_loss)
    print(list(model_0.parameters()))
    print(list(model_0.bias))
    print(test_pred)
if epochs%2==0:
    print(f"epoch {epochs} ,loss {test_loss},test loss {test_loss},test_pred:{test_pred}")

    plt.plot(epochs,test_loss,'r')
    plt.plot(epochs,test_loss,'b')
    plt.legend(['loss','test_loss','test_pred'],loc='upper right')


















































plt.show()



