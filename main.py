from torch import nn
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from torchvision import datasets,transforms
from torchvision.transforms import ToTensor

train_dataset = datasets.MNIST(root='./data',download=True,train=True,transform=transforms.ToTensor())
print(train_dataset)
test_dataset = datasets.MNIST(root='./data',train=False,transform=transforms.ToTensor(),target_transform=ToTensor())
print(test_dataset)
class_names=train_dataset.classes
print(class_names)
class_to_idx=train_dataset.class_to_idx
print('class_to_idx',class_to_idx)
image,label=train_dataset[0]
print(image.shape)

BATCH_SIZE=45
train_loader = DataLoader(dataset=train_dataset,batch_size=BATCH_SIZE,shuffle=True)
test_loader = DataLoader(dataset=test_dataset,batch_size=BATCH_SIZE,shuffle=True)
print(train_loader)
print(test_loader)
print(type(train_loader))
print(type(test_loader))
print(type(BATCH_SIZE))

train_features_batch,train_labels_batch=next(iter(train_loader))
print('train_features_batch',train_features_batch)

"""
torch.manual_seed(42)
randint=torch.randint(0,len(train_features_batch),size=(BATCH_SIZE,1)).item()
image,label=train_features_batch[randint],train_labels_batch[randint]
plt.imshow(image.squeeze(),cmap='gray')
plt.title(class_names[label])
"""

flatten_model=nn.Flatten()
x=train_features_batch[0]
y=train_labels_batch[0]
output=flatten_model(x)
print('output',output)
print('train_features_batch',train_features_batch)
print('train_labels_batch',train_labels_batch)

dummy_x=flatten_model(train_features_batch)
print('dummy_x',dummy_x)
output=flatten_model(dummy_x)
print('output',output)
print(dummy_x.shape)
print(dummy_x.dtype)
print(dummy_x.unique())



