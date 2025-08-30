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

import os
import torch
from random import randint

from utils.loss_utils import l1_loss, l1_loss_specular
from fused_ssim import fused_ssim
import sys
from scene import Scene, BetaModel
from utils.general_utils import safe_state
from tqdm import tqdm
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, ViewerParams, OptimizationParams
from scene.beta_model import build_scaling_rotation
import viser
from scene.beta_viewer import BetaViewer
import time
import json
from torchvision.utils import save_image

from intrinsic.pipeline import load_models, run_residual_pipeline_gpu

@torch.inference_mode()
def specular_detection(scene: Scene, return_cpu=True):
    print("[INFO] loading intrinsic model")
    intrinsic_model = load_models('v2')
    results = []
    
    viewpoint_stack = scene.getTrainCameras()
    for idx, viewpoint in tqdm(enumerate(viewpoint_stack)):
        gt_image = viewpoint.original_image.to("cuda")
        
        result = run_residual_pipeline_gpu(
        intrinsic_model,
        gt_image,
        device='cuda',
        specular_threshold=0.2,
        inputs='other' #can be all, rgb, base or full
        )
        
        spec_image = (result['neg_res'] + result['pos_res']).clip(0,1).permute(2, 0, 1) 
        save_image(spec_image, os.path.join(scene.model_path, f"specular_detection_{idx:05d}.png"))
        results.append(spec_image)
    
    print(f"[INFO] spec_detection results shape: {len(results)} x {results[0].shape}")

    if return_cpu:
        #TODO if we know all inputs are the of the same size use torch.stack
        results = [r.cpu() for r in results]
        return results
        
    return results
    
def training(args):
    first_iter = 0
    prepare_output_and_logger(args)
    beta_model = BetaModel(args.sh_degree, args.sb_number)
    scene = Scene(args, beta_model)
    
    if args.specular_detection:
        print("[INFO] detecting specular regions")
        spec_maps = specular_detection(scene, return_cpu=True)
        
    beta_model.training_setup(args)
    
    if args.start_checkpoint:
        (model_params, first_iter) = torch.load(args.start_checkpoint)
        beta_model.restore(model_params, args)

    bg_color = [1, 1, 1] if args.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    if not args.disable_viewer:
        server = viser.ViserServer(port=args.port, verbose=False)
        viewer = BetaViewer(
            server=server,
            render_fn=lambda camera_state, render_tab_state: beta_model.view(
                camera_state, render_tab_state, args.center
            ),
            mode="training",
            share_url=args.share_url,
        )

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0

    # Patience-related variables for evaluation mode
    patience = 20
    patience_counter = 0

    # Initialize iteration and progress_bar for logging
    iteration = first_iter + 1
    if args.cap_max < beta_model._xyz.shape[0]:
        print(
            f"Warning: cap_max ({args.cap_max}) is smaller than the number of points initialized ({beta_model._xyz.shape[0]}). Resetting cap_max to the number of points initialized."
        )
        args.cap_max = beta_model._xyz.shape[0]
    if not args.eval:
        progress_bar = tqdm(
            range(first_iter, args.iterations), desc="Training progress"
        )
    else:
        progress_bar = tqdm(desc="Training progress")
    global_time = time.time()
    while True:
        # For non-eval mode, break when reaching the specified iterations
        # if not args.eval and iteration > args.iterations:
        if iteration > args.iterations:
            break

        iter_start.record()
        if not args.disable_viewer:
            while viewer.state == "paused":
                time.sleep(0.01)
            viewer.lock.acquire()
            tic = time.time()

        xyz_lr = beta_model.update_learning_rate(iteration)

        if iteration % 1000 == 0:
            beta_model.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        rand_idx = randint(0, len(viewpoint_stack) - 1)
        viewpoint_cam = viewpoint_stack.pop(rand_idx)

        beta_model.background = (
            torch.rand((3), device="cuda") if args.random_background else background
        )
        render_pkg = beta_model.render(viewpoint_cam)
        image = render_pkg["render"]

        gt_image = viewpoint_cam.original_image.cuda()
        if args.specular_detection:
            Ll1 = l1_loss_specular(image, gt_image, spec_maps[rand_idx].cuda(), specular_weight=5.0)
        else: 
            Ll1 = l1_loss(image, gt_image)
        loss = (1.0 - args.lambda_dssim) * Ll1 + args.lambda_dssim * (
            1.0 - fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
        )
        if args.densify_from_iter < iteration < args.densify_until_iter:
            loss += args.opacity_reg * torch.abs(beta_model.get_opacity).mean()
            loss += args.scale_reg * torch.abs(beta_model.get_scaling).mean()

        loss.backward()
        iter_end.record()

        with torch.no_grad():
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            progress_bar.set_postfix(
                {
                    "Iter": iteration,
                    "Loss": f"{ema_loss_for_log:.7f}",
                    "Mean Beta": f"{beta_model._beta.mean().item():.2f}",
                }
            )
            progress_bar.update(1)

            if iteration in args.save_iterations:
                print(f"\n[ITER {iteration}] Saving beta_model")
                scene.save(iteration)

            if (
                iteration < args.densify_until_iter
                and iteration > args.densify_from_iter
                and iteration % args.densification_interval == 0
            ):
                dead_mask = (beta_model.get_opacity <= 0.005).squeeze(-1)
                beta_model.relocate_gs(dead_mask=dead_mask)
                beta_model.add_new_gs(cap_max=args.cap_max)

                L = build_scaling_rotation(
                    beta_model.get_scaling, beta_model.get_rotation
                )
                actual_covariance = L @ L.transpose(1, 2)

                noise = (
                    torch.randn_like(beta_model._xyz)
                    * (torch.pow(1 - beta_model.get_opacity, 100))
                    * args.noise_lr
                    * xyz_lr
                )
                noise = torch.bmm(actual_covariance, noise.unsqueeze(-1)).squeeze(-1)
                beta_model._xyz.add_(noise)

            beta_model.optimizer.step()
            beta_model.optimizer.zero_grad(set_to_none=True)

            if not args.disable_viewer:
                num_train_rays_per_step = (
                    gt_image.numel()
                )  # Total number of rays in the image
                viewer.lock.release()
                num_train_steps_per_sec = 1.0 / (time.time() - tic + 1e-8)
                num_train_rays_per_sec = (
                    num_train_rays_per_step * num_train_steps_per_sec
                )
                viewer.render_tab_state.num_train_rays_per_sec = num_train_rays_per_sec
                viewer.update(iteration, num_train_rays_per_step)

            # Patience-based best model saving in eval mode
            if args.eval and iteration % 500 == 0 and iteration >= 15_000:
                if scene.save_best_model():
                    patience_counter = 0
                else:
                    patience_counter += 1
                if patience_counter >= patience:
                    print(f"\nEarly stopping.")
                    break

        iteration += 1
    total_training_time = time.time() - global_time
    max_memory_reserved = torch.cuda.max_memory_reserved() / 1024**3
    # include count of betas in the stats too
    stats = {
        "total_training_time": total_training_time,
        "max_memory_reserved": max_memory_reserved,
        "total_iterations": args.iterations,
        "beta_count": beta_model._xyz.shape[0],
    }

    # Save training statistics in a json file
    with open(os.path.join(scene.model_path, "training_stats.json"), "w") as f:
        json.dump(stats, f, indent=True)

    progress_bar.close()

    print("\nTraining complete.\n")

    if args.eval:
        print("\nEvaluating Best Model Performance\n")
        beta_model.load_ply(
            os.path.join(scene.model_path, "point_cloud/iteration_best/point_cloud.ply")
        )
        result = scene.eval()
        with open(
            os.path.join(scene.model_path, "point_cloud/iteration_best/metrics.json"),
            "w",
        ) as f:
            json.dump(result, f, indent=True)

    if args.compress:
        if args.eval:
            print("Compressing model at iteration_best...")
            beta_model.save_png(
                os.path.join(scene.model_path, "point_cloud/iteration_best")
            )
        else:
            iteration = args.save_iterations[-1]
            print(f"Compressing model at iteration {iteration}...")
            beta_model.save_png(
                os.path.join(scene.model_path, f"point_cloud/iteration_{iteration}")
            )

    if not args.disable_viewer:
        print("Viewer running... Ctrl+C to exit.")
        time.sleep(1000000)


def prepare_output_and_logger(args):
    if not args.model_path:
        args.model_path = os.path.join("./output/", os.path.basename(args.source_path))

    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), "w") as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    ModelParams(parser), OptimizationParams(parser), ViewerParams(parser)
    parser.add_argument("--specular_detection", type=bool, default=False)
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    parser.add_argument(
        "--no-compress",
        action="store_false",
        dest="compress",
        help="Disable compression (compression is on by default)",
    )
    parser.set_defaults(compress=True)
    parser.add_argument(
        "--share_url", action="store_true", help="Share URL for the viewer"
    )
    parser.add_argument(
        "--center",
        action="store_true",
        help="Center the model in the viewer",
    )
    args = parser.parse_args(sys.argv[1:])

    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)

    safe_state(args.quiet)

    training(args)
