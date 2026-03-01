import torch
from torch import nn
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
"""
scalar=torch.tensor(7)
print(scalar.ndim,scalar.size(),scalar.item(),scalar.dtype)
vector=torch.tensor([7,7])
print(vector.ndim)
print(vector.size())
print(vector.shape)
matrix=torch.tensor([[7,3,4],[5,6,7]])
print(matrix.ndim)
print(matrix.size())
print(matrix[1],matrix[0,2] + matrix[0,1])
rand=torch.randn(2,3)
print(rand)
rand_torch=torch.randn(1,10,10)
print(rand_torch)
zeros=torch.zeros(1,10,10)
print(zeros)
ones=torch.ones(1,9,9)
print(ones)
print(torch.range(0,100,10))
print(torch.zeros(1,10))
tensor=torch.tensor([1,2,3])
print(tensor + 10)
print(tensor + tensor)
random_a=torch.rand(1,10)
random_b=torch.rand(1,10)
print(random_a==random_b)
print(random_a!=random_b)
"""
##create know parameter
weight=0.7
bias=0.3
## create
start=0
end=1
step=0.02
x=torch.arange(start,end,step)
y=weight*x + bias
print(x,x[:10])
print(y[:10])
print(len(x),len(y))
## create spliting train and test
train_split=int(0.8 *len(x))
x_train,y_train=x[:train_split],y[:train_split]
x_test,y_test=x[train_split:],y[train_split:]

print(x_train,y_train)
print(x_test,y_test)
## visulize visualize,visualize the graph
from sklearn.model_selection import train_test_split
x_train,y_train=x[train_split:],y[train_split:]
x_test,y_test=x[train_split:],y[train_split:]
def plot_prediction(train_data=x_train,test_data=x_test,train_label=y_train,test_label=y_test):
    plt.figure(figsize=(10,10))
plt.scatter(x_train, y_train,c='b',s=4,label='train')
plt.scatter(x_test,y_test,c='r',s=4,label='test')
plt.scatter(x_train,y_train,c='g',s=4,label='prediction')
plt.legend(prop={'size':10})
plt.show()
## training model
class LinearRegressionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight=nn.Parameter(torch.randn(1,requires_grad=True,dtype=torch.float32))
        self.bias=nn.Parameter(torch.randn(1,requires_grad=True,dtype=torch.float32))
        def forward(self,x:torch.Tensor)->torch.Tensor:
            return forward(self.weight*x + self.bias)
        torch.manual_seed(42)
model_0=LinearRegressionModel()
print(model_0)
print(model_0.parameters())
print(model_0.weight)
print(model_0.bias)
print(model_0.forward)
print(model_0.state_dict())
print(model_0.weight.grad)
print(model_0.bias.grad)
## make prediction
import torch
from torch import nn

# Assume model_0, x_train, y_train, x_test, y_test are already defined
loss_fn = nn.L1Loss()
optimizer = torch.optim.SGD(params=model_0.parameters(), lr=0.01)
epochs = 1000

for epoch in range(epochs):
    # ---- Training ----
    model_0.train()  # set model to training mode
    y_preds = model_0(x_train)
    loss = loss_fn(y_preds, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # ---- Evaluation ----
    if epoch % 10 == 0:
        model_0.eval()  # set model to evaluation mode
        with torch.inference_mode():  # no gradients needed
            test_preds = model_0(x_test)
            test_loss = loss_fn(test_preds, y_test)
        print(f"Epoch {epoch}: Train Loss={loss.item():.4f}, Test Loss={test_loss.item():.4f}")

# Print model parameters
print(model_0.state_dict())





