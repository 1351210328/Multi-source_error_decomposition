"""Matched point and finite-difference supervision, with a separate physical scale per coordinate."""
import math
import torch
import torch.nn.functional as F


def loss_pair(ah,bh,ay,by,radius,delta_weight,temperature=1.):
    scale=ay.new_tensor([1.]*3+[radius*math.pi/180.]*3)
    ea=(ah-ay)*scale;eb=(bh-by)*scale
    phi=lambda x:F.smooth_l1_loss(x,torch.zeros_like(x),beta=temperature)
    point=.5*(phi(ea)+phi(eb))
    paired=phi(eb-ea)
    return point+delta_weight*paired,point,paired
