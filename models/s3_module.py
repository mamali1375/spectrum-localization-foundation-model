# models/s3_module.py
# Wraps the S3 (Segment Shuffle and Scramble) time-series augmentation module
# as a PyTorch nn.Module for use during pretraining.
import torch
import torch.nn as nn
from S3 import S3

class S3Wrapper(nn.Module):
    def __init__(self, num_channels, num_layers=2, num_segments=4, segment_multiplier=1, shuffle_vector_dim=1, use_conv_w_avg=True):
        super(S3Wrapper, self).__init__()
        self.s3 = S3(
            num_layers=num_layers,
            initial_num_segments=num_segments,
            segment_multiplier=segment_multiplier,
            shuffle_vector_dim=shuffle_vector_dim,
            use_conv_w_avg=use_conv_w_avg
        )

    def forward(self, x):
        return self.s3(x)
