import torch
from torch import nn
import matplotlib.pyplot as plt


weight=0.7
bias=0.2
start=0
end=1
step=0.03
x=torch.arange(start,end,step)
y=weight * x + bias
train_split=int(0.8*len(x))
x_train,y_train=x[:train_split],y[:train_split]
x_test,y_test=x[train_split:],y[train_split:]
print('x_train',x_train)
print('y_train',y_train)
print('x_test',x_test)
plt.scatter(x_train,y_train, color='blue')
plt.scatter(x_test,y_test, color='red')
plt.title('worked  by mekonnen asaye',color='blue',fontsize=20,fontweight='bold')

class LinearRegressionModuleV2(nn.Module):
    def __init__(self):
        super( self).__init__()

        self.linear_layer=nn.Linear(in_features=1,out_features=1,bias=True)
def forward(self,x:torch.Tensor)->torch.Tensor:
    return self.linear_layer(x)
torch.manual_seed(42)
model_1=LinearRegressionModuleV2()
print(model_1.state_dict())
print(model_1.parameters())

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)

loss_fn=nn.L1Loss()
optimizer=torch.optim.SGD(model_1.parameters(),lr=0.01)

torch.manual_seed(42)
epochs=1000
x_train=x_train.to(device)
y_train=y_train.to(device)
x_test=x_test.to(device)
y_test=y_test.to(device)

for epoch in range(epochs):
    y_pred=model_1(x_train)
    loss=loss_fn(y_pred,y_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    model_1.eval()
    with torch.inference_mode():
        test_pred=model_1(x_test)
        test_loss=loss_fn(test_pred,y_test)

        if epoch % 10==0:
            print("epoch:{epoch}  loss:{loss}  ".format(epoch=epoch,loss=test_loss))




























plt.show()
