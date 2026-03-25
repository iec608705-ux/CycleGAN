import argparse
from pathlib import Path
from util import util
import torch
import models
import data


class BaseOptions:
    """This class defines options used during both training and test time."""

    def __init__(self):
        self.initialized = False

    def initialize(self, parser):
        # basic parameters
        parser.add_argument("--dataroot", required=True, help="path to images")
        parser.add_argument("--name", type=str, default="experiment_name", help="experiment name")
        parser.add_argument("--checkpoints_dir", type=str, default="./checkpoints")

        # 🔥 ADD THIS (YOU WERE MISSING THIS)
        parser.add_argument("--gpu_ids", type=str, default="0", help="gpu ids: e.g. 0  0,1,2  -1 for CPU")

        # model parameters
        parser.add_argument("--model", type=str, default="cycle_gan")
        parser.add_argument("--input_nc", type=int, default=3)
        parser.add_argument("--output_nc", type=int, default=3)
        parser.add_argument("--ngf", type=int, default=64)
        parser.add_argument("--ndf", type=int, default=64)
        parser.add_argument("--netD", type=str, default="basic")
        parser.add_argument("--netG", type=str, default="resnet_9blocks")
        parser.add_argument("--n_layers_D", type=int, default=3)
        parser.add_argument("--norm", type=str, default="instance")
        parser.add_argument("--init_type", type=str, default="normal")
        parser.add_argument("--init_gain", type=float, default=0.02)
        parser.add_argument("--no_dropout", action="store_true")

        # dataset parameters
        parser.add_argument("--dataset_mode", type=str, default="unaligned")
        parser.add_argument("--direction", type=str, default="AtoB")
        parser.add_argument("--serial_batches", action="store_true")
        parser.add_argument("--num_threads", default=4, type=int)
        parser.add_argument("--batch_size", type=int, default=1)
        parser.add_argument("--load_size", type=int, default=286)
        parser.add_argument("--crop_size", type=int, default=256)
        parser.add_argument("--max_dataset_size", type=int, default=float("inf"))
        parser.add_argument("--preprocess", type=str, default="resize_and_crop")
        parser.add_argument("--no_flip", action="store_true")
        parser.add_argument("--display_winsize", type=int, default=256)

        # additional parameters
        parser.add_argument("--epoch", type=str, default="latest")
        parser.add_argument("--load_iter", type=int, default=0)
        parser.add_argument("--verbose", action="store_true")
        parser.add_argument("--suffix", default="", type=str)

        # wandb
        parser.add_argument("--use_wandb", action="store_true")
        parser.add_argument("--wandb_project_name", type=str, default="CycleGAN-and-pix2pix")

        self.initialized = True
        return parser

    def gather_options(self):
        if not self.initialized:
            parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
            parser = self.initialize(parser)

        opt, _ = parser.parse_known_args()

        # model-specific options
        model_option_setter = models.get_option_setter(opt.model)
        parser = model_option_setter(parser, self.isTrain)
        opt, _ = parser.parse_known_args()

        # dataset-specific options
        dataset_option_setter = data.get_option_setter(opt.dataset_mode)
        parser = dataset_option_setter(parser, self.isTrain)

        self.parser = parser
        return parser.parse_args()

    def print_options(self, opt):
        message = ""
        message += "----------------- Options ---------------\n"
        for k, v in sorted(vars(opt).items()):
            comment = ""
            default = self.parser.get_default(k)
            if v != default:
                comment = "\t[default: %s]" % str(default)
            message += "{:>25}: {:<30}{}\n".format(str(k), str(v), comment)
        message += "----------------- End -------------------"
        print(message)

        expr_dir = Path(opt.checkpoints_dir) / opt.name
        util.mkdirs(expr_dir)
        file_name = expr_dir / f"{opt.phase}_opt.txt"
        with open(file_name, "wt") as opt_file:
            opt_file.write(message)
            opt_file.write("\n")

    def parse(self):
        opt = self.gather_options()
        opt.isTrain = self.isTrain

        # suffix
        if opt.suffix:
            suffix = ("_" + opt.suffix.format(**vars(opt))) if opt.suffix != "" else ""
            opt.name = opt.name + suffix

        # 🔥 GPU + DEVICE FIX (CRITICAL)
        str_ids = opt.gpu_ids.split(',')
        opt.gpu_ids = []
        for str_id in str_ids:
            id = int(str_id)
            if id >= 0:
                opt.gpu_ids.append(id)

        if len(opt.gpu_ids) > 0 and torch.cuda.is_available():
            opt.device = torch.device(f"cuda:{opt.gpu_ids[0]}")
        else:
            opt.device = torch.device("cpu")

        self.print_options(opt)
        self.opt = opt
        return self.opt
