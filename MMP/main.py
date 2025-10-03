import os
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from jedi.api.refactoring import inline
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from tqdm import tqdm
from IPython.display import clear_output

from PIL import Image

import torch
import torchvision
import torch.optim as optim
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from torchvision import datasets, models

#%matplotlib inline
warnings.simplefilter('ignore')
########2#########
SEED = 123456
PATH = ''
TRAIN_PATH = '../../Downloads/photocontacts/images_for_train/images_for_train/'
TEST_PATH = '../../Downloads/photocontacts/images_for_test/images_for_test/'
TRAIN_IMAGES = '../../Downloads/photocontacts/train_images.csv'
TRAIN_ITEMS = '../../Downloads/photocontacts/train_items.csv'
SUB_FILE = '../../Downloads/photocontacts/sample_submission.csv'
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32
BATCH_SIZE_TEST = 128
LR1 = 0.001
LR2 = 0.0001

train_images = pd.read_csv(os.path.join(PATH, TRAIN_IMAGES))
train_items = pd.read_csv(os.path.join(PATH, TRAIN_ITEMS))
solution = pd.read_csv(os.path.join(PATH, SUB_FILE))


def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(SEED)

########3#########

train_images.head(5)

########4#########

train_items.head(5)

########5#########

solution.head(5)

########6#########

train_images.shape[0]

########7#########

train_images['item'].nunique()

########8#########

train_images = train_images[train_images['is_first_photo'] == 1]
train_images.shape[0]

########9#########

train_images = train_images.merge(train_items[['item', 'is_blocked']], on='item', how='left')

########10#########

train_images['is_blocked'].mean()

########11#########

train_images['image'] = train_images['image'].apply(lambda x: str(x) + '.jpg')
solution['image_path'] = solution['image'].apply(lambda x: str(x) + '.jpg')

########12#########

def plot_samples(images, labels, nrows=3, ncols=3):

    f, axes = plt.subplots(nrows=nrows, ncols=nrows,)
    f.set_figheight(9)
    f.set_figwidth(12)

    for image_file, num, ax in zip(images, labels, axes.flatten()):
        image_file = image_file
        im_path = os.path.join(TRAIN_PATH, image_file)
        im = plt.imread(im_path)
        ax.imshow(im, cmap='gray')
        ax.set_title(num)
        ax.axis('off')

########13#########

sample = train_images.sample(9, random_state=5)
plot_samples(sample['image'], sample['is_blocked']);

########14#########

MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])

train_transforms = T.Compose([
    T.ToPILImage(),
    T.Resize(size=(224, 224)),

    # место для того, чтобы добавить аугментации

    T.ToTensor(),
    T.Normalize(MEAN, STD)
])

val_transforms = T.Compose([
    T.ToPILImage(),
    T.Resize(size=(224, 224)),

    # нужно ли добавлять аугментации на валидации?

    T.ToTensor(),
    T.Normalize(MEAN, STD)
])

########15#########

image_file = train_images['image'][0]
img = plt.imread(os.path.join(TRAIN_PATH, image_file))
img_transformed = train_transforms(img)
plt.imshow(img_transformed.permute(1, 2, 0).numpy() * STD + MEAN)

########16#########

class ImageDataset(Dataset):

    def __init__(self, images, labels, path, mode='train'):

        super(ImageDataset).__init__()
        self.images = images
        self.labels = labels
        self.path = path
        self.mode = mode

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        if self.mode == 'train' or self.mode == 'val':
            x = self.read_image(file=self.images[index])
            y = torch.tensor([self.labels[index]])
            return x, y

        else:
            x = self.read_image(file=self.images[index])
            return x

    def preprocess_image(self, img):

        if self.mode == 'train':
            img = train_transforms(img)
        else:
            img = val_transforms(img)

        return img

    def read_image(self, file):
        img = plt.imread(os.path.join(self.path, file))
        img = self.preprocess_image(img)
        return img

########17#########

train_images, val_images, train_labels, val_labels = train_test_split(train_images['image'].values,
                                                                      train_images['is_blocked'].values,
                                                                      random_state=1)

train_dataset = ImageDataset(train_images, train_labels, path=TRAIN_PATH, mode='train')
val_dataset = ImageDataset(val_images, val_labels, path=TRAIN_PATH, mode='val')
test_dataset = ImageDataset(solution['image_path'].values, None,
                            path=TEST_PATH, mode='test')

train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE_TEST, shuffle=False)

########18#########

train_dataset[0][0].shape, train_dataset[0][1].shape

########19#########

next(iter(train_dataloader))[0].shape, next(iter(train_dataloader))[1].shape

########20#########

def plot_progress(train_losses, train_roc_aucs, test_loss, test_roc_aucs):
    clear_output(True)

    f, (ax1, ax2) = plt.subplots(nrows=1, ncols=2)
    f.set_figheight(6)
    f.set_figwidth(12)

    ax1.plot(train_losses, label='train loss')
    ax1.plot(test_loss, label='test loss')
    ax1.plot(np.zeros_like(train_losses), '--', label='zero')

    #     Для ограничения графика loss можно пользоваться set_ylim:
    ax1.set_ylim([-0.05, 2])

    ax1.set_title('Loss')
    ax1.set_ylabel('Loss')
    ax1.set_xlabel('Batch number')
    ax1.legend()

    ax2.plot(train_roc_aucs, label='train roc-auc')
    ax2.plot(test_roc_aucs, label='test roc-auc')
    ax2.plot(np.ones_like(train_roc_aucs), '--', label='100% roc-auc')
    ax2.plot(np.ones_like(train_roc_aucs) * 0.5, '--', label='50% roc-auc')
    ax2.set_title('ROC-AUC')
    ax2.set_ylabel('ROC-AUC')
    ax2.set_xlabel('Batch number')
    ax2.legend()

    plt.show()

########21#########

model = torchvision.models.resnet18(pretrained=True)
model.fc = torch.nn.Sequential(torch.nn.Linear(512, 1))

model = model.to(DEVICE)

########22#########

optimizer = torch.optim.Adam(model.parameters(), lr=LR1)
criterion = torch.nn.BCEWithLogitsLoss()

n_epochs = 5

train_roc_aucs = []
test_roc_aucs = []

train_losses = []
test_losses = []

for epoch in tqdm(range(n_epochs)):
    for data_train, target_train in train_dataloader:
        model.train()

        data_train = data_train.to(DEVICE)
        target_train = target_train.to(DEVICE)

        optimizer.zero_grad()

        train_preds = model(data_train)
        train_loss = criterion(train_preds, target_train.float())

        train_loss.backward()
        optimizer.step()

        data_test, target_test = next(iter(val_dataloader))
        model.eval()
        with torch.no_grad():
            data_test = data_test.to(DEVICE)
            target_test = target_test.to(DEVICE)

            test_preds = model(data_test)
            test_loss = criterion(test_preds, target_test.float())

            train_losses.append(train_loss.item())
            test_losses.append(test_loss.item())

            train_roc_aucs.append(roc_auc_score(target_train.cpu(), train_preds.cpu()))
            test_roc_aucs.append(roc_auc_score(target_test.cpu(), test_preds.cpu()))

            plot_progress(train_losses, train_roc_aucs, test_losses, test_roc_aucs)

########23#########

outputs = []

model.eval()
for data_test in tqdm(test_dataloader):
    with torch.no_grad():
        data_test = data_test.to(DEVICE)
        output = torch.sigmoid(model(data_test))

        outputs.extend(output.reshape(-1).tolist())

########24#########

solution['prediction'] = outputs

########25#########

del solution['image_path']

########26#########

