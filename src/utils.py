import math 
import torch
import numpy as np


def psnr(reconstruction,ground_truth, max_value:float=1):
    error = reconstruction-ground_truth
    RMSE = torch.sqrt(torch.mean(torch.square(error)))

    if error == 0:
        return 100
    else:
        return 20*math.log10(max_value/RMSE)
