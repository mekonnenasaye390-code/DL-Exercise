from hmac import digest_size

import torch
from torch import nn
import sklearn
from sklearn.datasets import make_circles
n_samples=1000
x,y=make_circles(n_samples,factor=0.5,noise=0.07,random_state=10)
print(x,y,'length',len(x),'length_y',len(y),x[:5],y[:5])
## datasets  work by pandas
import pandas as pd
circle=pd.DataFrame({'x1':x[:,0],'x2':x[:,1],'labels':y})
print(circle.head())
"""
## visualize of circle in matplotlib
import matplotlib.pyplot as plt
#plt.scatter(x=x[:,0],y=x[:,1],c=y,cmap=plt.cm.RdYlBu)
plt.show()
"""
x_sample=x[0]
y_sample=x[0]
print(x_sample,y_sample)
print(type(x),x.dtype)
## turn data to tensor
x=torch.from_numpy(x).type(torch.float)
y=torch.from_numpy(y).type(torch.float)
print(x,x[:5],x.dtype,x.shape)
## make train test  and split
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.5,random_state=10)
print('x_train',x_train[:5],y_train[:5])
print(len(x_train),len(x_test),y_test[:5])

## make device agnostic code
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)

## function and agnostic code relation
class CircleModelVo(nn.Module):
 def __init__(self):
        super(CircleModelVo,self).__init__()
        self.layer_1=nn.Linear(in_features=2,out_features=1)
        self.layer_2=nn.Linear(in_features=2,out_features=1)

def forward(self, x):
    return self.layer_2(self.layer_1(x))
model_0=CircleModelVo().to(device)
print(model_0)
print(next(model_0.parameters()).device)
print(next(model_0.parameters()).shape)

## let,s replicate the model above using nn.seqestial
model_0=nn.Sequential(nn.Linear(in_features=2,out_features=5),
                      nn.Linear(in_features=5,out_features=1).to(device))
print(model_0)
print(model_0.state_dict())

## make prediction
untrained_preds=model_0(x_test.to(device))
print('untrained',len(untrained_preds),untrained_preds.shape)
print(len(x_test),x_test.shape)
print('prediction',untrained_preds[:5],untrained_preds[5:])
print('labels of the test',y_test[:5],y_test[5:])
print(x_test,y_test)

## set up loss function
loss_fn=nn.BCEWithLogitsLoss()
optimizer=torch.optim.SGD(params=model_0.parameters(),lr=0.01)
print('today is amasene day',model_0.state_dict())

## calcute accuracy out of 100 exmples what percentage
def accuracy_fn(y_true,y_pred):
    correct=torch.eq(y_true,y_pred).sum().item()
    acc=(correct/len(y_pred))*100
    return acc

## view the first 5 outputs of thr forward passon the test data
y_logits=model_0(x_test.to(device))[:5]
print('logits',y_logits[:5],y_logits[5:])

## use the sigmoid activation function on our model logits
y_pred_probs=torch.sigmoid(y_logits)
print('kesongoyyey',y_pred_probs)
print(torch.round(y_pred_probs))
## find predict labels
y_pred=torch.round(y_pred_probs)
y_pred_labels=torch.round(torch.sigmoid(model_0(x_test.to(device))[:5]))

## Builiding  a testing and training loop
torch.manual_seed(42)
torch.cuda.manual_seed(42)
## leta epochs
epochs=100
x_train,y_train=x_train.to(device),y_train.to(device)
x_test,y_test=x_test.to(device),y_test.to(device)
for  epoch in range(epochs):
    ## training
    model_0.train()
    ## forward function
    y_logits=model_0(x_train).squeeze()
    y_pred=torch.round(torch.sigmoid(y_logits))
     ## calculate loos/accuracy
    loss=loss_fn(y_logits,y_train)
    acc=accuracy_fn(y_true=y_train,y_pred=y_pred)
    ## optimizer
    optimizer.zero_grad()
    ## loss backward
    loss.backward()
    ## optimizer
    optimizer.step()

## testing
model_0.eval()
with torch.inference_mode():
    ## forward pass
    test_logits=model_0(x_test).squeeze()
    test_pred=torch.round(torch.sigmoid(test_logits))
    ## calculate loss/accuracy
    test_loss=loss_fn(test_logits,y_test)
    test_acc=accuracy_fn(y_true=y_test,y_pred=test_pred)

if epoch %10==0:

        ##print loss,test,pred,accuracy
        print(f"Epoch:{epoch},Loss:{loss:.4f},Accuracy:{acc:.2f}%, Test Loss:{test_loss:.4f},Test Accuracy:{test_acc:.2f}")

        ## visualize visualize of the circle
import matplotlib as plt
plt.figure(figsize=(10,10))
plt.subplot(1,2,1)
plt.title('train')
plt.subplot(1,2,2)
plt.title('test')
plt.show()



