# models/patchtst.py
# Builds PatchTST models for pretraining, classification, and regression tasks
# using HuggingFace Transformers PatchTST variants.
from transformers import PatchTSTForClassification, PatchTSTForPretraining, PatchTSTConfig, PatchTSTForRegression
import torch.nn as nn

def build_patchtst_model(args):
    """
    Returns a PatchTST model based on the specified task.

    Args:
        args: An argparse.Namespace object with required model parameters.
              Must include `model_type` in ['classification', 'pretraining', 'regression'].

    Returns:
        A PatchTST model instance.
    """

    # Create config
    config = PatchTSTConfig(
        num_input_channels=args.num_channels,
        num_targets=args.num_classes,
        context_length=args.context_length,
        patch_length=args.patch_length,
        stride=args.stride,
        patch_stride=args.patch_stride,
        use_cls_token=args.use_cls_token,
        attention_dropout=args.attention_dropout,
        positional_dropout=args.positional_dropout,
        path_dropout=getattr(args, "path_dropout", 0.0),
        ff_dropout=getattr(args, "ff_dropout", 0.0),
        head_dropout=getattr(args, "head_dropout", 0.0),
        num_hidden_layers=args.num_layers,
        d_model=args.d_model,
        num_attention_heads=args.num_heads,
        mask_type=getattr(args, "mask_type", "random"),
        random_mask_ratio=getattr(args, "mask_ratio", 0.0)
    )

    # Build model based on task
    if args.model_type == 'classification':
        print("Classification model loading----")
        model = PatchTSTForClassification(config=config)

    elif args.model_type == 'pretraining':
        print("Pretraining model loading----")
        model = PatchTSTForPretraining(config=config)

    elif args.model_type == 'regression':
        print("Regression model loading----")
        model = PatchTSTForRegression(config=config)


    else:
        raise ValueError(f"Unsupported model type: {args.model_type}")

    return model
