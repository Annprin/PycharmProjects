import os
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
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


%matplotlib inline
warnings.simplefilter('ignore')

###################2###############
SEED = 123456
PATH = ''
TRAIN_PATH = '../input/photocontacts/images_for_train/images_for_train/'
TEST_PATH = '../input/photocontacts/images_for_test/images_for_test/'
TRAIN_IMAGES = '../input/photocontacts/train_images.csv'
TRAIN_ITEMS = '../input/photocontacts/train_items.csv'
SUB_FILE = '../input/photocontacts/sample_submission.csv'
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

###################3###############

train_images.head(5)

###################4###############

train_items.head(5)

###################5###############

solution.head(5)

###################6###############

train_images.shape[0]

###################7###############

train_images['item'].nunique()

###################8###############

train_images = train_images[train_images['is_first_photo'] == 1]
train_images.shape[0]

###################9###############

train_images = train_images.merge(train_items[['item', 'is_blocked']], on='item', how='left')

##################10###############

train_images['is_blocked'].mean()

##################11###############

train_images['image'] = train_images['image'].apply(lambda x: str(x) + '.jpg')
solution['image_path'] = solution['image'].apply(lambda x: str(x) + '.jpg')

##################12###############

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

##################13###############

sample = train_images.sample(9, random_state=5)
plot_samples(sample['image'], sample['is_blocked']);

##################14###############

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

##################15###############

image_file = train_images['image'][0]
img = plt.imread(os.path.join(TRAIN_PATH, image_file))
img_transformed = train_transforms(img)
plt.imshow(img_transformed.permute(1, 2, 0).numpy() * STD + MEAN);

##################16###############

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

##################17###############