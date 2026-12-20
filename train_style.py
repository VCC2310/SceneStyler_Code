#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
# region Import
import os
import torch
import numpy as np
from random import randint
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, network_gui
import sys
from scene import Scene
from scene.gaussian_model import GaussianModel
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm
from utils import image_utils
from utils import style_utils
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False
# endregion


def training(dataset, opt, pipe, style_path, ply_path):
    tb_writer = prepare_output_and_logger(dataset)

    # region Gaussian Setting
    gaussians = GaussianModel(sh_degree=0)
    scene = Scene(dataset, gaussians, shuffle=False)
    gaussians.load_ply(ply_path, scene.cameras_extent)
    with torch.no_grad():
        gaussians._features_rest[:] = 0.0

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    ema_style_loss_for_log = 0.0
    ema_cont_loss_for_log = 0.0
    # endregion

    # region Train Opt
    n_views = len(scene.getTrainCameras())
    if args.llff_scene:
        print("Stylize llff_scene")
        style_iterations = max(n_views*50, 2000)
        color_transfer_iterations = max(n_views*25, 1000)
        guide_iteration = int(style_iterations/2.5)
    else:
        print("Stylize mipnerf_scene")
        if n_views <= 200: 
            style_iterations = n_views*20
        else: 
            style_iterations = n_views*15
        color_transfer_iterations = max(n_views*5, 1000)
        guide_iteration = int(style_iterations/3)
    
    style_weight = 30
    content_weight = 0.005
    style_lr_start = 0.01
    style_lr_end = 0.005
    style_lr_decay = -np.log(style_lr_end/style_lr_start)/style_iterations
    # endregion

    # region Style Process
    viewpoint = (scene.getTrainCameras().copy())[0]
    if os.path.exists(args.style_path):
        long_size = max(viewpoint.image_width, viewpoint.image_height)
        if long_size >= 1200: 
            style_image = image_utils.image_loader(style_path, int(long_size/3))
        else: 
            style_image = image_utils.image_loader(style_path, int(long_size/2))
    else:
        assert False, "Could not find style image!"
    
    style_vgg_feats = [x.detach() for x in style_utils.get_vgg_feats(style_image)]
    # endregion
    
    # region Color Transfer
    if color_transfer_iterations > 0:
        color_transfer_optimizer = torch.optim.Adam([gaussians._features_dc], lr=0.01)
        progress_bar = tqdm(range(0, color_transfer_iterations), desc=f"Color transfer progress")
        
        for iteration in range(1, color_transfer_iterations + 1):
            iter_start.record()

            color_transfer_optimizer.zero_grad()

            # Pick a random Camera
            if not viewpoint_stack:
                viewpoint_stack = scene.getTrainCameras().copy()
            viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))

            bg = torch.rand((3), device="cuda") if opt.random_background else background

            render_pkg = render(viewpoint_cam, gaussians, pipe, bg)
            image = render_pkg["render"].unsqueeze(0)

            gt_image = viewpoint_cam.original_image.cuda().unsqueeze(0)
            gt_image = image_utils.bwhc_to_bcwh(image_utils.match_colors_for_image_set(image_utils.bcwh_to_bwhc(gt_image), image_utils.bcwh_to_bwhc(style_image)[0])[0])
            
            Ll1 = l1_loss(image, gt_image)
            color_loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))

            loss = color_loss

            loss.backward()
            color_transfer_optimizer.step()

            iter_end.record()

            with torch.no_grad():
                # Progress bar
                ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
                if iteration % 10 == 0:
                    progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                    progress_bar.update(10)
                if iteration == color_transfer_iterations:
                    progress_bar.close()
    # endregion
    
    # region Stylization
    gaussians.stylization_setup(style_lr_start)
    progress_bar = tqdm(range(0, style_iterations), desc=f"Stylization progress")

    for iteration in range(1, style_iterations + 1):
        iter_start.record()

        gaussians.update_style_lr(iteration, style_lr_start, style_lr_decay)
        gaussians.stylization_optimizer.zero_grad()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))

        gt_image = viewpoint_cam.original_image.cuda().unsqueeze(0)
        if color_transfer_iterations > 0:
            gt_image = image_utils.bwhc_to_bcwh(image_utils.match_colors_for_image_set(image_utils.bcwh_to_bwhc(gt_image), image_utils.bcwh_to_bwhc(style_image)[0])[0])
        gt_vgg_feats = [x.detach() for x in style_utils.get_vgg_feats(gt_image)]

        # Render
        bg = torch.rand((3), device="cuda") if opt.random_background else background
        render_pkg = render(viewpoint_cam, gaussians, pipe, bg)
        image = render_pkg["render"].unsqueeze(0)
        render_vgg_feats = style_utils.get_vgg_feats(image)

        style_loss = style_utils.topk_uot_guide_loss(render_vgg_feats, style_vgg_feats, guide_start_iter=guide_iteration, now_iter=iteration) * style_weight
        content_loss = style_utils.mse_content_loss(render_vgg_feats, gt_vgg_feats) * content_weight
        
        loss = style_loss + content_loss

        loss.backward()
        gaussians.stylization_optimizer.step()
        
        iter_end.record()

        with torch.no_grad():
            # region progress_bar
            ema_style_loss_for_log = 0.4 * style_loss.item() + 0.6 * ema_style_loss_for_log
            ema_cont_loss_for_log = 0.4 * content_loss.item() + 0.6 * ema_cont_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"STYLELoss": f"{ema_style_loss_for_log:.{7}f}",
                                          "CONTLoss": f"{ema_cont_loss_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == style_iterations:
                progress_bar.close()
            # endregion

    if style_iterations > 0 and color_transfer_iterations == 0:
        print('Saving Stylized Gaussians')
        scene.save(style_iterations)
    # endregion

    # region Recolor Transfer
    if color_transfer_iterations > 0:
        viewpoint_stack_for_recoloring = scene.getTrainCameras().copy()
        recolored_viewpoint_renderings = []
        
        with torch.no_grad():
            for i in range(len(viewpoint_stack_for_recoloring)):
                viewpoint_cam = viewpoint_stack_for_recoloring[i]        
                bg = torch.rand((3), device="cuda") if opt.random_background else background

                render_pkg = render(viewpoint_cam, gaussians, pipe, bg)
                image = render_pkg["render"].unsqueeze(0)
                
                recolored_image = image_utils.bwhc_to_bcwh(image_utils.match_colors_for_image_set(image_utils.bcwh_to_bwhc(image), image_utils.bcwh_to_bwhc(style_image)[0])[0])
                recolored_viewpoint_renderings.append(recolored_image.cpu().detach())

        color_transfer_optimizer = torch.optim.Adam([gaussians._features_dc], lr=0.01)
        progress_bar = tqdm(range(0, color_transfer_iterations), desc=f"Color transfer progress")

        viewpoint_stack_for_recoloring = []
        for iteration in range(1, color_transfer_iterations + 1):
            iter_start.record()

            color_transfer_optimizer.zero_grad()

            # Pick a random Camera
            if not viewpoint_stack_for_recoloring:
                viewpoint_stack_for_recoloring = scene.getTrainCameras().copy()
                recolored_renderings = recolored_viewpoint_renderings.copy()
            random_cam_id = randint(0, len(viewpoint_stack_for_recoloring)-1)
            viewpoint_cam = viewpoint_stack_for_recoloring.pop(random_cam_id)
            gt_image = recolored_renderings.pop(random_cam_id).cuda()

            bg = torch.rand((3), device="cuda") if opt.random_background else background

            render_pkg = render(viewpoint_cam, gaussians, pipe, bg)
            image = render_pkg["render"].unsqueeze(0)
            
            Ll1 = l1_loss(image, gt_image)
            color_loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))

            loss = color_loss

            loss.backward()
            color_transfer_optimizer.step()

            iter_end.record()

            with torch.no_grad():
                # Progress bar
                ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
                if iteration % 10 == 0:
                    progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                    progress_bar.update(10)
                if iteration == color_transfer_iterations:
                    progress_bar.close()

    if color_transfer_iterations > 0:            
        print('Saving Recolored Gaussians')
        scene.save(style_iterations + color_transfer_iterations)
    # endregion

# region logger & report
def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer
# endregion

# region main
if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--style_path", type=str, default = None)
    parser.add_argument("--ply_path", type=str, default=None)
    parser.add_argument('--llff_scene', action="store_true", default=False)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)

    # Initialize system state
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.style_path, args.ply_path)

    # All done
    print("\nTraining complete.")
# endregion