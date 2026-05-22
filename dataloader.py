import glob

import numpy as np
import rasterio as rio
import torch
from rasterio.enums import Resampling
from torch.utils.data import Dataset
from torchvision.transforms import Normalize
from skimage import  morphology as mp
from dataset.data_augmentation import DataAug
from skimage.transform import rescale
import numpy as np
import random
import torch
from torchvision import transforms
import os
import numpy as np
import torch
import rasterio
from skimage.transform import resize
from torch.utils.data import DataLoader


class DualDataset(Dataset):
    def __init__(self, root_dir):
        """
        读取指定目录下所有子文件夹内的 .tif 文件，并按名称排序，同时读取对应的标签。

        :param root_dir: 影像数据根目录
        :param label_dir: 标签数据目录（不含子文件夹）
        """
        self.label_dir = os.path.join(root_dir,'label')
        self.opt_dir = os.path.join(root_dir, 'opt')
        self.s1_dir = os.path.join(root_dir, 'sar')
        self.s1_folders = [os.path.join(self.s1_dir, d) for d in os.listdir(self.s1_dir)
                           if os.path.isdir(os.path.join(self.s1_dir, d))]
        self.s1_files = []
        for folder in self.s1_folders:
            tif_files = sorted([os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.tif')])
            self.s1_files.append(tif_files)
        self.label_files = [os.path.join(self.label_dir, f) for f in os.listdir(self.label_dir) if f.endswith(".tif")]
        self.opt_files = [os.path.join(self.opt_dir, f) for f in os.listdir(self.opt_dir) if f.endswith(".tif")]
    def __len__(self):
        return len(self.label_files)

    def __getitem__(self, idx):
        """
        读取 .tif 文件及其对应的标签，并转换为 PyTorch Tensor。
        """
        opt_path = self.opt_files[idx]
        label_path = self.label_files[idx]

        with rasterio.open(opt_path) as src:
            img_opt = src.read()  # 读取所有通道
            img_opt = img_opt.astype(np.float32) / 255.0  # 归一化处理
            img_opt[np.isnan(img_opt)] = 0  # 处理 NaN 值

        with rasterio.open(label_path) as src:
            label = src.read(1)  # 读取单通道标签
            label = label.astype(np.int64)  # 确保标签为整数类型

        times_img = []

        # 遍历每个区域，获取每个区域的第 idx 张图像
        for month_dir in self.s1_files:
            tif_path = month_dir[idx]  # 获取每个区域的第 idx 个时间点的文件
            with rasterio.open(tif_path) as src:
                img_s1 = src.read([1, 2])  # 读取所有通道
                img_s1 = img_s1.astype(np.float32)/20.0  # 转换数据类型为 float32
                img_s1[np.isnan(img_s1)] = 0  # 处理 NaN 值
                img_resized = np.stack([resize(img_s1[c], (128, 128), mode='reflect', anti_aliasing=True)
                                        for c in range(img_s1.shape[0])], axis=0)
                # img_resized = resize(img_s1, (128, 128), mode='reflect', anti_aliasing=True)  # 调整大小

            times_img.append(img_resized)  # 将该区域的图像加入堆叠列表

        # 将所有区域的图像堆叠成 (time, c, h, w) 形状的数组
        # 这里 times_img 会是一个包含多个 (c, h, w) 的列表
        times_img = np.stack(times_img, axis=0)  # 堆叠成 (time, c, h, w)

        return torch.from_numpy(img_opt),torch.from_numpy(times_img),torch.from_numpy(label)

class DualDataset_txt(Dataset):
    def __init__(self, root_dir, txt_path):
        """
        仅加载 txt 记录的文件名对应的数据。

        :param root_dir: 影像数据根目录
        :param txt_path: 记录训练/测试文件名的 txt 文件
        """
        self.label_dir = os.path.join(root_dir, 'label')
        self.opt_dir = os.path.join(root_dir, 'opt')
        self.s1_dir = os.path.join(root_dir, 'sar')

        # 读取txt中的文件名
        self.file_names = self._load_filenames(txt_path)

        # 获取完整路径
        self.label_files = [os.path.join(self.label_dir, f) for f in self.file_names]
        self.opt_files = [os.path.join(self.opt_dir, f) for f in self.file_names]

        # 读取 SAR 文件夹（时间序列）
        self.s1_folders = [os.path.join(self.s1_dir, d) for d in os.listdir(self.s1_dir) if os.path.isdir(os.path.join(self.s1_dir, d))]
        self.s1_files = []
        for folder in self.s1_folders:
            tif_files = [os.path.join(folder, f) for f in self.file_names] # 只选取 txt 里列出的文件
            self.s1_files.append(tif_files)

    def _load_filenames(self, txt_path):
        """ 从 txt 读取文件名 """
        with open(txt_path, "r") as f:
            return [line.strip() for line in f.readlines() if line.strip()]  # 去掉空行

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx):
        """
        根据 txt 记录的文件名加载样本
        """
        opt_path = self.opt_files[idx]
        label_path = self.label_files[idx]

        # 读取光学影像
        with rasterio.open(opt_path) as src:
            img_opt = src.read().astype(np.float32) / 10000.0
            img_opt[np.isnan(img_opt)] = 0

        # 读取标签
        with rasterio.open(label_path) as src:
            label = src.read(1).astype(np.int64)

        # 读取 SAR 时间序列影像
        times_img = []
        for month_dir in self.s1_files:
            tif_path = month_dir[idx]
            with rasterio.open(tif_path) as src:
                img_s1 = src.read([1, 2]).astype(np.float32)/20.0
                img_s1[np.isnan(img_s1)] = 0
                img_resized = np.stack([resize(img_s1[c], (128, 128), mode='reflect', anti_aliasing=True)
                                        for c in range(img_s1.shape[0])], axis=0)

            times_img.append(img_resized)

        times_img = np.stack(times_img, axis=0)

        return torch.from_numpy(img_opt), torch.from_numpy(times_img), torch.from_numpy(label)

class DualDataset_npy_txt(Dataset):
    def __init__(self, root_dir, txt_path):
        """
        仅加载 txt 记录的文件名对应的数据。

        :param root_dir: 影像数据根目录
        :param txt_path: 记录训练/测试文件名的 txt 文件
        """
        self.label_dir = os.path.join(root_dir, 'label')
        self.opt_dir = os.path.join(root_dir, 'opt')
        self.s1_dir = os.path.join(root_dir, 'npy_sar')

        # 读取txt中的文件名
        self.file_names = self._load_filenames(txt_path)
        self.s1_file_names = [os.path.splitext(file)[0] + '.npy' for file in self.file_names]
        # 获取完整路径
        self.label_files = [os.path.join(self.label_dir, f) for f in self.file_names]
        self.opt_files = [os.path.join(self.opt_dir, f) for f in self.file_names]
        self.s1_files = [os.path.join(self.s1_dir, f) for f in self.s1_file_names]
        # 读取 SAR 文件夹（时间序列）


    def _load_filenames(self, txt_path):
        """ 从 txt 读取文件名 """
        with open(txt_path, "r") as f:
            return [line.strip() for line in f.readlines() if line.strip()]  # 去掉空行

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx):
        """
        根据 txt 记录的文件名加载样本
        """
        opt_path = self.opt_files[idx]
        label_path = self.label_files[idx]
        s1_path=self.s1_files[idx]
        # 读取光学影像
        with rasterio.open(opt_path) as src:
            img_opt = src.read().astype(np.float32)/10000.0
            img_opt[np.isnan(img_opt)] = 0

        # 读取标签
        with rasterio.open(label_path) as src:
            label = src.read(1).astype(np.int64)

        # 读取 SAR 时间序列影像
        times_img=np.load(s1_path).astype(np.float32)/30.0

        return torch.from_numpy(img_opt), torch.from_numpy(times_img), torch.from_numpy(label)


import numpy as np
import torch



class TemporalDataset_npy_txt(Dataset):
    def __init__(self, root_dir, txt_path):
        """
        仅加载 txt 记录的文件名对应的数据。

        :param root_dir: 影像数据根目录
        :param txt_path: 记录训练/测试文件名的 txt 文件
        """
        self.label_dir = os.path.join(root_dir, 'label')
        #self.opt_dir = os.path.join(root_dir, 'opt')
        self.s1_dir = os.path.join(root_dir, 'npy')

        # 读取txt中的文件名
        self.file_names = self._load_filenames(txt_path)
        self.s1_file_names = [os.path.splitext(file)[0] + '.npy' for file in self.file_names]
        # 获取完整路径
        self.label_files = [os.path.join(self.label_dir, f) for f in self.file_names]
        #self.opt_files = [os.path.join(self.opt_dir, f) for f in self.file_names]
        self.s1_files = [os.path.join(self.s1_dir, f) for f in self.s1_file_names]
        # 读取 SAR 文件夹（时间序列）
        #self.transform = transform

    def _load_filenames(self, txt_path):
        """ 从 txt 读取文件名 """
        with open(txt_path, "r") as f:
            return [line.strip() for line in f.readlines() if line.strip()]  # 去掉空行

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx):
        """
        根据 txt 记录的文件名加载样本
        """
        #opt_path = self.opt_files[idx]
        label_path = self.label_files[idx]
        s1_path=self.s1_files[idx]
        # 读取光学影像
        # with rasterio.open(opt_path) as src:
        #     img_opt = src.read().astype(np.float32) / 255.0
        #     img_opt[np.isnan(img_opt)] = 0

        # 读取标签
        with rasterio.open(label_path) as src:
            label = src.read(1).astype(np.int64)
        #label[label > 3] = 3

        # 读取 SAR 时间序列影像
        times_img = np.load(s1_path).astype(np.float32) # shape: (t, c, h, w)

        # if self.transform:
        #     # 仅对图像添加噪声，不对标签做任何变换
        #     times_img = self.transform(times_img)
        return  torch.from_numpy(times_img ), torch.from_numpy(label)


