import argparse
import numpy as np
import os
import importlib
import csv
import pickle
import image_sample_new as image_sample
from guided_diffusion import logger

def run_single(args):
    # final.npy and the evaluation row describe one design. Refuse settings
    # that would silently evaluate only the last design (or bypass guidance).
    if args.batch_size != 1 or args.num_samples != 1:
        raise ValueError("image_sampler evaluates one design: set batch_size=1 and num_samples=1")
    if not args.sim_guided or args.use_ddim:
        raise ValueError("image_sampler requires sim_guided=True and use_ddim=False")
    os.makedirs(args.log_dir, exist_ok=True)
    sim_mod = importlib.import_module(args.sim_module)
    
    sim_cfg = None
    if args.sim_cfg_file:
        with open(args.sim_cfg_file, 'rb') as fd:
            sim_cfg = pickle.load(fd)
    else:
        sim_cfg = sim_mod.Config()

    if hasattr(sim_cfg, 'Nx') and hasattr(sim_cfg, 'Ny'):
        if (args.nx, args.ny) != (sim_cfg.Nx, sim_cfg.Ny):
            raise ValueError("sampler nx/ny must match the simulation Config Nx/Ny")
    
    
    with open(f'{args.log_dir}/sim_cfg.pkl', 'wb') as fd:
        pickle.dump(sim_cfg, fd)
        
    sim = sim_mod.make_sampler_sim(cfg=sim_cfg)
    
    logger.configure(dir=args.log_dir)
    _, _ = image_sample.run_sampling(args, logger, sim)
    
    results_dir = f'{args.log_dir}/results'
    os.makedirs(results_dir, exist_ok=True)
    
    m, f = None, None
    with open(f'{results_dir}/eval_results.csv', 'w', newline='') as fd_csv:
        
        design = np.load(f'{args.log_dir}/final.npy')
        m = sim_mod.evaluate(design, sim_cfg)
        f = sim_mod.get_fields(design, sim_cfg)
        
        with open(f'{results_dir}/eval_results.pkl', 'wb') as fd_eval:
            pickle.dump(m, fd_eval)
            
        with open(f'{results_dir}/field.pkl', 'wb') as fd_field:
            pickle.dump(f, fd_field)
            
        with open(f'{results_dir}/sim_cfg.pkl', 'wb') as fd_cfg:
            pickle.dump(sim_cfg, fd_cfg)
            
        writer = csv.writer(fd_csv, delimiter=',')
        writer.writerow(list(m.keys()))
        writer.writerow(list(m.values()))
    return m, f

def create_argparser():
    parser = image_sample.create_argparser()
    parser.add_argument('--sim_module', type=str, required=True)
    parser.add_argument('--sim_cfg_file', type=str, default='')
    return parser
    
if __name__ == '__main__':

    
    args = create_argparser().parse_args()
    _, _ = run_single(args)
    
