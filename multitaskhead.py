import torch
import torch.nn as nn
from torch.nn import functional as F    
filters=[256]
class OutConvExtent(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        mid_channels = 32
        self.out_channels = out_channels
        self.conv = nn.Sequential(nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
                                  nn.BatchNorm2d(mid_channels),
                                  nn.ReLU(inplace=True),
                                  nn.Conv2d(mid_channels, out_channels, kernel_size=1)
                                  )

    def forward(self, x):

        if self.out_channels > 1:
            out = torch.softmax(self.conv(x), dim=1)
        else:
            out = torch.sigmoid(self.conv(x))
        return out


class OutConvDistance(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        mid_channels = in_channels // 2
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, 1, kernel_size=1),
        )

    def forward(self, x):
        out = torch.sigmoid(self.conv(x))
        return out


class OutConvBoundary(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        mid_channels = in_channels // 2
        self.conv_v = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=(3, 1), padding=(1, 0)),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=(3, 1), padding=(1, 0)),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True)
        )
        self.conv_h = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=(1, 3), padding=(0, 1)),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, kernel_size=(1, 3), padding=(0, 1)),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True)
        )
        self.out_conv = nn.Conv2d(mid_channels, 1, kernel_size=1)

    def forward(self, x):
        x = self.conv_v(x) + self.conv_h(x)
        out = torch.sigmoid(self.out_conv(x))
        return out
    
class SemanticSeg(nn.Module):
    def __init__(self,
                 num_classes,
                 filters
                 ):
        super(SemanticSeg, self).__init__()
        

        self.extent_conv = OutConvExtent(filters[0],num_classes)
        self.distance_conv = OutConvDistance(filters[0])
        self.boundary_conv = OutConvBoundary(filters[0])

        
    def forward(self,x):
        
        distance = self.distance_conv(x)

        extent = self.extent_conv(x)
        boundary = self.boundary_conv(x)
        prediction = {'extent':extent,
                       'distance':distance,
                       'boundary':boundary}
            
        return prediction
