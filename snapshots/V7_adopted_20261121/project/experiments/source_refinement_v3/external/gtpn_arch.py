"""Original v003 GTPN class, copied from evaluation/v003/gtpn.py without dataset-specific imports."""
import torch
from torch import nn
class GTPN(nn.Module):
    def __init__(self):
        super().__init__()
        def embedding(dim):
            return nn.Sequential(nn.Linear(dim,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,128))
        self.xyz=embedding(3);self.angle=embedding(1)
        self.position_grid=nn.Parameter(torch.randn(1,25,128)*.02)
        self.position_joint=nn.Parameter(torch.randn(1,6,128)*.02)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(128,4,256,dropout=.3,batch_first=True),4,enable_nested_tensor=False)
        self.decoder=nn.TransformerDecoder(nn.TransformerDecoderLayer(128,4,256,dropout=.3,batch_first=True),4)
        self.readout=nn.Linear(6*128,3)
    def forward(self,angle,position):
        memory=self.encoder(self.xyz(position)+self.position_grid)
        decoded=self.decoder(self.angle(angle[:,:,None])+self.position_joint,memory)
        return self.readout(decoded.flatten(1))
