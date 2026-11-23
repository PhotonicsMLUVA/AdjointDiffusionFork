import os
import numpy as np
import torch as th
import torch.distributed as dist
import argparse

from guided_diffusion import dist_util
from guided_diffusion.script_util import (
    NUM_CLASSES,
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    add_dict_to_argparser,
    args_to_dict,
)

def make_eta_schedule(n_steps, eta, kind="constant", eta_end=None, start=0.0):
    """One eta per sampling step. Index 0 = first (noisiest) step.
    Holds eta until fraction `start` of the run, then moves to eta_end by the last step."""
    if kind == "constant" or eta_end is None:
        return np.full(n_steps, float(eta))
    p = np.linspace(0.0, 1.0, n_steps)                          # progress through the run
    s = np.clip((p - start) / max(1.0 - start, 1e-12), 0, 1)   # 0 before start, 1 at the end
    if kind == "linear":
        w = s
    elif kind == "cosine":
        w = 0.5 * (1 - np.cos(np.pi * s))                       # smooth start and finish
    else:
        raise ValueError(f"unknown eta schedule: {kind}")
    return eta + (eta_end - eta) * w


def model_out_to_standard_image(sample):
    sample = ((sample + 1) * 127.5).clamp(0, 255).to(th.uint8)
    sample = sample.permute(0, 2, 3, 1)
    return sample

def run_sampling(args, logger, sim=None):

    assert args.guidance_type in ['dps', 'dds']
    
    n_eta_steps = int(args.timestep_respacing) if args.timestep_respacing else args.diffusion_steps
    eta_end = args.eta_end if args.eta_end >= 0 else None
    
    eta_schedule = make_eta_schedule(
    	n_steps = n_eta_steps,
    	eta = args.eta,
    	kind = args.eta_schedule,
    	eta_end = eta_end,
    	start = args.eta_decay_start
    )
    
    my_kwargs = {
        'sim_guided': args.sim_guided,
        'eta': args.eta,
        'eta_schedule': eta_schedule,
        'exp_name': os.path.basename(args.log_dir),
        'prop_dir': args.prop_dir,
        'save_inter': args.save_inter,
        'interval': args.interval,
        'inter_rate': args.inter_rate,
        'guidance_type': args.guidance_type,
        'use_normed_grad': args.use_normed_grad,
        'stoptime': args.stoptime,
        'use_adjgrad_norm': args.use_adjgrad_norm,
        'sim_type': args.sim_type,
        'tsr': args.tsr,
        'manual_class_id': args.manual_class_id,
        'log_dir': args.log_dir
    }
    
    if args.seed >= 0:
        th.manual_seed(args.seed)
        np.random.seed(args.seed)

    if sim is not None:
            my_kwargs['simulation_'] = sim

    if not args.gpu_id == '':
            logger.log(f'using device {args.gpu_id}.')
            th.cuda.set_device(th.device(f'cuda:{int(args.gpu_id)}'))
            
    dist_util.setup_dist()

    logger.log('setting up diffusion model.')
    model, diffusion = create_model_and_diffusion(
            **args_to_dict(args, model_and_diffusion_defaults().keys())
    )

    model.load_state_dict(
            dist_util.load_state_dict(args.model_path, map_location='cpu')
    )

    model.to(dist_util.dev())

    if args.use_fp16:
            model.convert_to_fp16()
            
    model.eval()

    sample_fun = diffusion.p_sample_loop
    if args.use_ddim:
            sample_fun = diffusion.ddim_sample_loop
            
    channels = 1 if args.gray_imgs else 3
    sample_shape = (args.batch_size, channels, args.image_size, args.image_size)

    logger.log('sampling...')
    all_images = []
    all_labels = []

    while len(all_images) * args.batch_size < args.num_samples:
        model_kwargs = {}
        if args.class_cond:
                classes = None
                if args.manual_class_id != "":
                        assert 0 <= int(args.manual_class_id) < args.num_classes
                        classes = th.ones(
                            args.batch_size,
                            dtype = th.long,
                        device = dist_util.dev(),
                        )
                            
                        classes *= int(args.manual_class_id)
                else:
                        classes = th.randint(
                                low = 0,
                                high = args.num_classes,
                                size = (args.batch_size,),
                                device = dist_util.dev()
                        )
                            
                    
                model_kwargs['y'] = classes
                print(f'classes: {classes}.')
                    
        sample = sample_fun(
                model = model,
                shape = sample_shape,
                clip_denoised = args.clip_denoised,
                model_kwargs = model_kwargs,
                my_kwargs = my_kwargs,
        )
        
        sample = model_out_to_standard_image(sample)
        
        sample = sample.contiguous()
        
        gathered_samples = [
                th.zeros_like(sample) for _ in range(dist.get_world_size())
        ]
        
        dist.all_gather(gathered_samples, sample)
            
        cpu_sample_arr = [sample.cpu().numpy() for sample in gathered_samples]
        all_images.extend(cpu_sample_arr)
                
        if args.class_cond:
                gathered_labels = [
                        th.zeros_like(classes) for _ in range(dist.get_world_size())
                ]
                dist.all_gather(gathered_labels, classes)
                cpu_label_arr = [labels.cpu().numpy() for labels in gathered_labels]
                all_labels.extend(cpu_label_arr)
                
        logger.log(f'created {len(all_images) * args.batch_size} samples.')
            
    img_arr = np.concatenate(all_images, axis=0)
    img_arr = img_arr[:args.num_samples]
    label_arr = []
    if args.class_cond:
        label_arr = np.concatenate(all_labels, axis=0)
        label_arr = label_arr[:args.num_samples]
        
    if dist.get_rank() == 0:
        shape_str = 'x'.join([str(x) for x in img_arr.shape])
        out_path = os.path.join(logger.get_dir(), f'samples_{shape_str}.npz')
        logger.log(f'saving to {out_path}.')
                
        if args.class_cond:
                np.savez(out_path, img_arr, label_arr)
        else:
                np.savez(out_path, img_arr)
                        
    if args.save_img:
            
        from PIL import Image
        img_path = os.path.join(logger.get_dir(), 'imgs')
        os.makedirs(img_path, exist_ok=True)

        for i, img in enumerate(img_arr):
            pil_img = Image.fromarray(img.squeeze())
            pil_img.save(os.path.join(img_path, f'{i}.png'))
                    
    dist.barrier()
    logger.log('sampling complete.')

    return img_arr, label_arr

def create_argparser():
    defaults = dict(
        clip_denoised=True,
        num_samples=10000,
        batch_size=16,
        use_ddim=False,
        model_path="",
        log_dir="./log_dir",
        gray_imgs=True, ##### modified by sum: for admitting grayscale images #####
        num_classes=3,
        manual_class_id="",
        gpu_id="",
        save_img=False,
        sim_guided=False, # parameters for simulation-guided sampling
        eta=1.0,
        eta_schedule='constant',
        eta_end=-1.0, # not used
        eta_decay_start=0.0,
        prop_dir='top',
        save_inter=False,
        interval=10,
        inter_rate=1,
        guidance_type='dps',
        use_normed_grad=False,
        stoptime=0.0,
        use_adjgrad_norm = False,
        sim_type = 'waveguide',
        seed=-1,
        tsr=100
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser

def main():

    from guided_diffusion import logger
    import meep_sims.splitter_1by2 as splitter_1by2
    
    sim_cfg = splitter_1by2.SplitterConfig()
    sim = splitter_1by2.make_sampler_sim(cfg=sim_cfg)

    args = create_argparser().parse_args()
    logger.configure(dir=args.log_dir)
    run_sampling(args, logger, sim)

if __name__ == "__main__":
    main()
