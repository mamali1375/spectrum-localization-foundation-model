# main.py
# Entry point for all experiments: pretraining, supervised pretraining,
# fine-tuning (classification and regression), and class distribution analysis.
import argparse
import os
from experiments.pretraining import run_pretraining
from experiments.pretraining_s3 import run_pretraining_s3
from experiments.supervised_pretraining import run_supervised_pretraining
from experiments.fine_tune import run_fine_tune
from experiments.fine_tune_sample import run_fine_tune_sample
from experiments.finetune_regression_sample import run_fine_tune_regression
from experiments.class_distribution import print_class_distribution


def main():
    parser = argparse.ArgumentParser(description="Foundation model training/fine-tuning pipeline for wireless signal classification and UWB ranging.")

    # General args
    parser.add_argument('--experiment', type=str, required=True,
                        choices=['pretraining', 'supervised_pretraining', 'fine_tune', 'fine_tune_sample', 'regression_sample', 'class_dist_print'])
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--model_type', type=str, default='patchtst')
    parser.add_argument('--pretrained_weights', type=str, default=None)

    # Model args
    parser.add_argument('--context_length', type=int, default=4096)
    parser.add_argument('--patch_length', type=int, default=128)
    parser.add_argument('--stride', type=int, default=128)
    parser.add_argument('--patch_stride', type=int, default=128)
    parser.add_argument('--num_channels', type=int, default=2)
    parser.add_argument('--num_classes', type=int, default=1)
    parser.add_argument('--d_model', type=int, default=128)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--num_layers', type=int, default=4)
    parser.add_argument('--use_cls_token', action='store_true')

    # Dropouts
    parser.add_argument('--attention_dropout', type=float, default=0.3)
    parser.add_argument('--positional_dropout', type=float, default=0.3)
    parser.add_argument('--path_dropout', type=float, default=0.0)
    parser.add_argument('--ff_dropout', type=float, default=0.0)
    parser.add_argument('--head_dropout', type=float, default=0.0)

    # Training
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-2)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--lr_patience', type=int, default=5)
    parser.add_argument('--lr_factor', type=float, default=0.5)

    # Pretraining
    parser.add_argument('--mask_ratio', type=float, default=0.5)
    parser.add_argument('--mask_type', type=str, default='random')
    parser.add_argument('--positional_encoding_type', type=str, default='random',choices=['random', 'sincos'])
    parser.add_argument('--filter_data', action='store_true')

    # Fine-tuning specific
    parser.add_argument('--task_name', type=str, default='TechRec',
                        choices=['SubGhz', 'CellWiFi', 'TechRec', 'UWB', 'modulation'])
    parser.add_argument('--finetune_mode', type=str, default='full',choices=['full', 'lora', 'LP', 'FN', 'LP-FN', 'ia3', 'LP-lora', 'LP-ia3'])
    parser.add_argument('--lora_r', type=int, default=8)
    parser.add_argument('--lora_alpha', type=float, default=1.0)
    parser.add_argument('--lora_dropout', type=float, default=0.3)


    # S3
    parser.add_argument('--enable_S3', action='store_true')
    parser.add_argument('--num_S3_layers', type=int, default=2)
    parser.add_argument('--num_segments', type=int, default=4)
    parser.add_argument('--segment_multiplier', type=float, default=1.0)
    parser.add_argument('--shuffle_vector_dim', type=int, default=1)
    parser.add_argument('--use_conv_w_avg', type=int, default=1)

    #LP-FN
    parser.add_argument('--linear_probe_epochs', type=int, default=5)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456, 2025],
                    help="List of random seeds for repeated training runs.")

    args = parser.parse_args()
    print(args)
    os.makedirs(args.output_dir, exist_ok=True)
    print('experiment is:  ', args.experiment)
    if args.experiment == 'pretraining':
        if args.enable_S3:
            print('s3 model:)))')
            run_pretraining_s3(args)
        else:
            run_pretraining(args)
    elif args.experiment == 'supervised_pretraining':
        run_supervised_pretraining(args)
    elif args.experiment == 'fine_tune':
        run_fine_tune(args)
    elif args.experiment == 'fine_tune_sample':
        run_fine_tune_sample(args)
    elif args.experiment == 'regression_sample':
        run_fine_tune_regression(args)
    elif args.experiment == 'class_dist_print':
        print_class_distribution(args)
        
        
    else:
        raise ValueError("Unsupported experiment type")

if __name__ == '__main__':
    main()
