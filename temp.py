import os
import argparse

if __name__ == "__main__":
    args_parser = argparse.ArgumentParser()
    args_parser.add_argument("--output_path", type=str, required=True)
    args_parser.add_argument("--lr", type=float, required=True)
    args_parser.add_argument("--beta", type=float, required=True)
    args = args_parser.parse_args()
    
    if not os.path.exists(args.output_path):
        os.makedirs(args.output_path)
        
    print(args.lr, args.beta)
    # checkpoint_path = os.path.join(args.output_path, f"{args.lr}")
    # if not os.path.exists(os.path.join(args.output_path, f"{args.lr}")):
    #     os.makedirs(os.path.join(args.output_path, f"{args.lr}"))