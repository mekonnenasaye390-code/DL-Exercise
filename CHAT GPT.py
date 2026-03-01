import torch
from torch import nn
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
rose=torch.arange(-1000,1000,10)
##plt.plot(rose)
##plt.plot(torch.relu(rose))
##plt.plot(torch.sigmoid(rose))
plt.title('worked by Mekonnen software',color='blue',fontsize=20,fontweight='bold')
plt.show()
## multiple classification
from sklearn.datasets import make_blobs
NUM_FEATURES=10,
NUM_CLASSES=2,
RANDOM_SEED=42

X_blob,y_blob=make_blobs(n_samples=1000,n_features=NUM_FEATURES,centers=NUM_CLASSES,center_std=1.5,random_state=RANDOM_SEED)

x_blob=torch.from_numpy(X_blob).type(torch.float)
y_blob=torch.from_numpy(y_blob).type(torch.float)

x_blob_train,x_blob_test,y_blob_train,y_blob_test=train_test_split(x_blob,y_blob,test_size=0.5,random_state=RANDOM_SEED)
print(x_blob_train)
print(y_blob_train)

plt.scatter(x_blob[:,0],x_blob[:,1],c=y_blob_train)
plt.show()



