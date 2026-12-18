"""One RGB pass produces four spatial-detail scales; no semantic encoder duplication."""
import torch.nn as nn

def conv_gn_act(cin,cout,kernel=3,stride=1,groups=1):
    return nn.Sequential(nn.Conv2d(cin,cout,kernel,stride,kernel//2,groups=groups,bias=False),
                         nn.GroupNorm(8,cout),nn.SiLU())

class HighResolutionDetailBranch(nn.Module):
    def __init__(self,channels=(16,32,64,128)):
        super().__init__()
        if len(channels)!=4 or any(c%8 for c in channels):
            raise ValueError('HRDB requires four widths divisible by 8')
        self.channels=tuple(channels)
        self.stem=conv_gn_act(3,channels[0])
        self.detail1=nn.Sequential(conv_gn_act(channels[0],channels[0],groups=channels[0]),
                                   conv_gn_act(channels[0],channels[0],kernel=1))
        self.detail2=nn.Sequential(conv_gn_act(channels[0],channels[1],kernel=7,stride=4),
                                   conv_gn_act(channels[1],channels[1],groups=channels[1]))
        self.detail3=nn.Sequential(conv_gn_act(channels[1],channels[2],stride=2),
                                   conv_gn_act(channels[2],channels[2],groups=channels[2]))
        self.detail4=nn.Sequential(conv_gn_act(channels[2],channels[3],stride=2),
                                   conv_gn_act(channels[3],channels[3],groups=channels[3]))

    def forward(self,rgb):
        d1=self.detail1(self.stem(rgb))
        d2=self.detail2(d1)
        d3=self.detail3(d2)
        d4=self.detail4(d3)
        return d1,d2,d3,d4
