import torch
from torch import nn
from sklearn.datasets import make_circles

n_samples=1000
x,y=make_circles(n_samples,factor=0.8,noise=0.1,random_state=10)
## dataframe using in pandas for used to dataframe
import pandas as pd
circles=pd.DataFrame({'x1':x[:,0],'x2':x[:,1],'labels':y})
print('circle',circles.head())
##visualize visualize visualize
import matplotlib.pyplot as plt
#plt.scatter(x=x[:,0],y=x[:,1],c=y,cmap=plt.cm.RdYlBu)
plt.show()
x_samples=x[0]
y_samples=y[0]
## turn data in tensor
x=torch.from_numpy(x).type(torch.FloatTensor)
y=torch.from_numpy(y).type(torch.FloatTensor)
## split into data  train and teest
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.5,random_state=10)
# agnostic device
device='cuda' if torch.cuda.is_available() else 'cpu'
print(device)
## circle in_feature  and out_features
from sklearn import datasets
class CircleModelVo(nn.Module):
    def __init__(self):
        super(CircleModelVo,self).__init__()
        self.layer_1=nn.Linear(in_features=1,out_features=5)
        self.layer_2=nn.Linear(in_features=5,out_features=2)
def forward(self,x):
  return self.layer_2(self.layer_1(x))
model_0=CircleModelVo()
print(model_0)
model_0=nn.Sequential(nn.Linear(in_features=1,out_features=5),nn.Linear(in_features=5,out_features=2)).to(device)
print(model_0)
print(model_0.state_dict())
print('parameter',model_0.parameters())
"""
##make prediction
with torch.inference_mode():
    untrained_model=model_0(x_test.to(device))
    """
  ## stetup loss function
loss_fn=nn.BCEWithLogitsLoss()
optimizer=torch.optim.SGD(params=model_0.parameters(),lr=0.01)
model_0.train()
## accuracy
def accuracy_fn(y_true,y_pred):
    correct=torch.eq(y_true,y_pred).sum().item()
    acc=correct/y_true.size(0)
    return acc
##train mode

model_0.eval()
with torch.inference_mode():
    y_logits=model_0(x_test.to(device))

# use sigmoid
y_pred_probs=torch.sigmoid(y_logits)
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
good=torch.arange(-10,10,1)
#plt.plot(good)
#plt.plot(torch.relu(good))
#plt.plot(torch.sigmoid(good)
NUM_CLASSES=4
NUM_FEATURES=2
RANDOM_SEED=42
x_blob,y_blob=make_blobs(n_samples=1000,n_features=NUM_FEATURES,random_state=RANDOM_SEED,centers=NUM_CLASSES,center_std=1.5)
x_blob=torch.from_numpy(x_blob).type(torch.float)
y_blob=torch.from_numpy(y_blob).type(torch.float)

x_blob_train,x_blob_test,y_blob_train,y_blob_test=train_test_split(x_blob,y_blob,test_size=0.2,random_state=RANDOM_SEED)
plt.figure(figsize=(10,10))
plt.scatter(x_blob[:,0],x_blob[:,1],c=y_blob,cmap=plt.cm.RdYlBu)
import torch
from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from torch import nn

# ReLU example
code = torch.arange(-10, 10, 1)
print(code)
plt.plot(torch.relu(code))
plt.show()

# Blob data
N_FEATURES = 2
NAME_CLASSES = 4
RANDOM_SEED = 42

x_blob, y_blob = make_blobs(
    n_samples=1000,
    n_features=N_FEATURES,
    centers=NAME_CLASSES,
    random_state=RANDOM_SEED,
    cluster_std=1.5
)

x_blob = torch.from_numpy(x_blob).float()
y_blob = torch.from_numpy(y_blob).long()

x_blob_train, x_blob_test, y_blob_train, y_blob_test = train_test_split(
    x_blob,
    y_blob,
    test_size=0.2,
    random_state=RANDOM_SEED
)

plt.figure(figsize=(10, 10))
plt.scatter(
    x_blob[:, 0],
    x_blob[:, 1],
    c=y_blob,
    cmap=plt.cm.RdYlBu
)

device = "cuda" if torch.cuda.is_available() else "cpu"


class BlobModel(nn.Module):
    def __init__(self, in_features, out_features, hidden_units=8):
        super().__init__()

        self.linear_layer_stack = nn.Sequential(
            nn.Linear(in_features, hidden_units),
            nn.ReLU(),
            nn.Linear(hidden_units, hidden_units),
            nn.ReLU(),
            nn.Linear(hidden_units, out_features)
        )

    def forward(self, x):
        return self.linear_layer_stack(x)


# Create model
model_4 = BlobModel(
    in_features=1,
    out_features=1,
    hidden_units=8
).to(device)

print(model_4.state_dict())
plt.show()
## setup loss and optimizer

loss_fn=nn.CrossEntropyLoss()
optimizer=torch.optim.SGD(params=model_4.parameters(), lr=0.01)

model_4.eval()
with (torch.inference_mode()):
    y_logits=model_4(x_blob_test.to(device))
    print(y_logits)
    y_blob_preds=torch.softmax(y_logits,dim=1)
    print(y_logits)
    y_preds=torch.argmax(y_logits,dim=1)
    print(y_preds)
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    epochs=100.
        x_blob_train, y_blob_train=x_blob.train.to(device)
        x_blob_test, y_blob_test =x_blob_test.to(device)
    for epoch in range(epochs):
model_4.train()
y_logits=model_4(x_blob_train.to(device))
y_preds=torch.softmax(y_logits,dim=1).argmax(dim=1)
print(y_preds)
loss=loss_fn(y_preds,y_blob_train)
acc=accuracy_fn(y_preds,y_blob_train)
optimizer.zero_grad()
loss.backward()
optimizer.step()
print(loss)
print(acc)
model_4.eval()
with torch.inference_mode():
    test_logits=model_4(x_blob_test.to(device))
    test_preds=torch.argmax(test_logits,dim=1)
    test_loss=loss_fn(test_preds,y_blob_test)
    test_acc=accuracy_fn(y_true=y_blob_test,y_preds=test_preds)
    if epoch % 10 == 0:
        print(test_loss)
        print(test_acc)
plt.show()


