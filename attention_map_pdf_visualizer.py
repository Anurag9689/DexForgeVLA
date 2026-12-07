import os
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import argparse
import torch
import torch.nn.functional as F
from skimage.color import rgb2hsv, hsv2rgb
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from tqdm import tqdm
import shutil
import concurrent.futures # <-- We're back to multiprocessing!
import itertools

# --- Global variable for our worker processes ---
# We use this to share the single loaded dataset
g_data_store = {}

def find_latest_log_dir(base_dir='logs/demo'):
    """Finds the most recent log directory in the base path."""
    log_dirs = [os.path.join(base_dir, d) for d in os.listdir(base_dir) 
                if os.path.isdir(os.path.join(base_dir, d))]
    if not log_dirs:
        return None
    latest_log_dir = max(log_dirs, key=os.path.getmtime)
    return latest_log_dir

# --- New worker initializer ---
def init_worker(data):
    """
    This function is called once per worker process.
    It loads the (read-only) data into the global scope
    of that worker, allowing all tasks to access it
    without re-loading or re-copying it.
    """
    global g_data_store
    g_data_store['data'] = data

# --- New task function for a single PNG ---
def render_single_png_task(args):
    """
    This is the function that runs in parallel.
    It renders ONE head's plot (3x3 grid) to a PNG.
    It gets all the data it needs from the global 'g_data_store'.
    """
    # Unpack all arguments
    (pkl_path_stem, temp_cache_dir, 
     sample_idx, timestep, block_idx, head_idx) = args
    
    # Access the shared global data
    global g_data_store
    data = g_data_store['data']
    
    timestep_attention_maps = data['attention_maps']
    obs_dict = data['obs_dict']
    
    # --- Get data for this specific job ---
    rgbm_all_T = obs_dict['rgbm'][sample_idx][:, [2, 1, 0, 3]] 
    right_cam_all_T = obs_dict['right_cam_img'][sample_idx][:, [2, 1, 0]]
    
    rgbm_data = rgbm_all_T[0]
    right_cam_data = right_cam_all_T[0]

    if hasattr(rgbm_data, 'numpy'): 
        rgbm = rgbm_data.cpu().numpy() if hasattr(rgbm_data, 'cpu') else rgbm_data.numpy()
    else: 
        rgbm = rgbm_data
    
    if hasattr(right_cam_data, 'numpy'): 
        right_cam = right_cam_data.cpu().numpy() if hasattr(right_cam_data, 'cpu') else right_cam_data.numpy()
    else: 
        right_cam = right_cam_data

    rgb = rgbm[:3].transpose(1, 2, 0)
    mask = rgbm[3]
    right_cam_rgb = right_cam.transpose(1, 2, 0)

    block_attn = timestep_attention_maps[timestep][block_idx]
    
    attn_data = block_attn[sample_idx, head_idx]
    if hasattr(attn_data, 'numpy'): 
        attn = attn_data.cpu().numpy() if hasattr(attn_data, 'cpu') else attn_data.numpy()
    else: 
        attn = attn_data

    # --- Start plotting (this is the CPU-heavy part) ---
    fig = plt.figure(figsize=(15, 12)) 
    sub_gs = fig.add_gridspec(3, 3, wspace=0.1, hspace=0.3)
    fig.suptitle(f'Step: {pkl_path_stem} | Sample: {sample_idx} | Timestep: {timestep} | Block: {block_idx} | Head: {head_idx}', 
                 fontsize=14, y=0.98)

    token_attn = attn[None, :]
    vmin = token_attn.min().item()
    vmax = token_attn.max().item()
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    
    ax1 = fig.add_subplot(sub_gs[0, 0]); ax1.imshow(rgb); ax1.set_title('Head RGB', fontsize=8); ax1.axis('off')
    ax2 = fig.add_subplot(sub_gs[0, 1]); ax2.imshow(mask, cmap='gray'); ax2.set_title('Head Mask', fontsize=8); ax2.axis('off')
    ax3 = fig.add_subplot(sub_gs[0, 2]); ax3.imshow(right_cam_rgb); ax3.set_title('Wrist Camera', fontsize=8); ax3.axis('off')
    
    ax4 = fig.add_subplot(sub_gs[1, 0]); head_attn = token_attn[:, :1369].reshape(1, 37, 37); im1 = ax4.imshow(head_attn.squeeze(), cmap='viridis', norm=norm, aspect='equal'); ax4.set_title('Head Heatmap', fontsize=8); ax4.axis('off')
    ax5 = fig.add_subplot(sub_gs[1, 1]); wrist_attn = token_attn[:, 1369:2738].reshape(1, 37, 37); ax5.imshow(wrist_attn.squeeze(), cmap='viridis', norm=norm, aspect='equal'); ax5.set_title('Wrist Heatmap', fontsize=8); ax5.axis('off')
    
    ax6 = fig.add_subplot(sub_gs[1, 2]); other_tokens = token_attn[:, 2738:].T; sns.heatmap(other_tokens, cmap='viridis', square=True, norm=norm, yticklabels=['State', 'Time'], cbar=False, ax=ax6, annot=False); ax6.set_title('Other Tokens', fontsize=8)
    
    ax7 = fig.add_subplot(sub_gs[2, 0]); head_attn_scaled = (head_attn - vmin) / (vmax - vmin); head_attn_upsampled = F.interpolate(torch.from_numpy(head_attn_scaled).unsqueeze(0), size=rgb.shape[:2], mode='bilinear').squeeze().numpy(); rgb_hsv = rgb2hsv(rgb); v_channel = rgb_hsv[... , 2] * head_attn_upsampled; rgb_hsv[..., 2] = np.clip(v_channel, 0.0, 1.0); rgb_with_attn = hsv2rgb(rgb_hsv); ax7.imshow(rgb_with_attn); ax7.set_title('Head Overlay', fontsize=8); ax7.axis('off')
    ax8 = fig.add_subplot(sub_gs[2, 1]); wrist_attn_scaled = (wrist_attn - vmin) / (vmax - vmin); wrist_attn_upsampled = F.interpolate(torch.from_numpy(wrist_attn_scaled).unsqueeze(0), size=right_cam_rgb.shape[:2], mode='bilinear').squeeze().numpy(); rgb_hsv = rgb2hsv(right_cam_rgb); v_channel = rgb_hsv[..., 2] * wrist_attn_upsampled; rgb_hsv[..., 2] = np.clip(v_channel, 0.0, 1.0); rgb_with_attn = hsv2rgb(rgb_hsv); ax8.imshow(rgb_with_attn); ax8.set_title('Wrist Overlay', fontsize=8); ax8.axis('off')
    
    ax9 = fig.add_subplot(sub_gs[2, 2]); cbar = fig.colorbar(im1, cax=ax9, orientation='vertical'); cbar.ax.tick_params(labelsize=6)
    
    png_filename = f"step_{pkl_path_stem}_sample_{sample_idx}_timestep_{timestep}_block_{block_idx}_head_{head_idx}.png"
    png_path = os.path.join(temp_cache_dir, png_filename)
    
    fig.savefig(png_path, dpi=300, bbox_inches='tight') 
    plt.close(fig)
    return png_path # Return path for logging, if needed

def pass_2_assemble_pdf(pkl_path_stem, pdf_output_dir, temp_cache_dir, num_blocks, num_heads, batch_size, timesteps):
    """
    PASS 2: Assembles the final 12-page PDF by loading the
    lightweight PNGs from the cache. This is memory-safe.
    """
    
    output_pdf_path = os.path.join(pdf_output_dir, pkl_path_stem + '.pdf')
    
    with PdfPages(output_pdf_path) as pdf:
        for sample_idx in range(batch_size):
            for timestep in timesteps:
                for block_idx in range(num_blocks):
                    
                    fig = plt.figure(figsize=(25, 12)) 
                    fig.suptitle(f'Step: {pkl_path_stem} | Sample: {sample_idx} | Timestep: {timestep} | Block: {block_idx}', 
                                 fontsize=16, y=0.98)
                    
                    main_gs = fig.add_gridspec(2, 4, wspace=0.02, hspace=0.05) 

                    for head_idx in range(num_heads):
                        row = head_idx // 4
                        col = head_idx % 4
                        
                        png_filename = f"step_{pkl_path_stem}_sample_{sample_idx}_timestep_{timestep}_block_{block_idx}_head_{head_idx}.png"
                        png_path = os.path.join(temp_cache_dir, png_filename)
                        
                        ax = fig.add_subplot(main_gs[row, col])
                        try:
                            img = plt.imread(png_path)
                            ax.imshow(img)
                        except FileNotFoundError:
                            ax.text(0.5, 0.5, f"Image not found:\n{png_filename}", 
                                    horizontalalignment='center', verticalalignment='center',
                                    transform=ax.transAxes, color='red', fontsize=8)
                        
                        ax.set_title(f"Head {head_idx}", fontsize=10, pad=5)
                        ax.axis('off')
                    
                    pdf.savefig(fig)
                    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description='Visualize attention maps and save as a multi-page PDF report.')
    parser.add_argument('--attn_maps_dir', type=str, required=False, default=None,
                        help='Directory containing pkl files with attention maps (e.g., logs/demo/latest/attn_maps)')
    args = parser.parse_args()
    
    attn_maps_dir = args.attn_maps_dir
    if attn_maps_dir is None:
        latest_run_dir = find_latest_log_dir()
        if latest_run_dir is None:
            print("Error: No log directories found in 'logs/demo/'.")
            return
        attn_maps_dir = os.path.join(latest_run_dir, 'attn_maps')

    p = Path(attn_maps_dir)
    pdf_output_dir = p.parent / f"{p.name}_pdf"
    os.makedirs(pdf_output_dir, exist_ok=True)
    
    # --- We'll create ONE cache for ALL files ---
    # This is fine as filenames are now unique
    temp_cache_dir = p.parent / "_attn_map_cache"
    os.makedirs(temp_cache_dir, exist_ok=True)
    
    pkl_files = sorted(Path(attn_maps_dir).glob('*.pkl'))
    
    if not pkl_files:
        print(f"Error: No .pkl files found in {attn_maps_dir}")
        shutil.rmtree(temp_cache_dir)
        return
    
    print(f"Found {len(pkl_files)} .pkl files to process in {attn_maps_dir}")
    print(f"Saving PDF reports to: {pdf_output_dir}")
    print(f"Using temporary cache: {temp_cache_dir}")
        
    print("Running in HYBRID mode (Sequential-File, Parallel-Render) (RAM-safe).")
    
    # --- Set worker count ---
    total_cpus = os.cpu_count() or 1 # os.cpu_count() can return None
    num_workers = max(1, int(total_cpus * 0.8)) # Use 80% of cores
    print(f"Using {num_workers} parallel workers (80% of {total_cpus} cores).")
    
    success_count = 0
    
    # --- Outer Sequential Loop (RAM Safety) ---
    for pkl_file in tqdm(pkl_files, desc="Processing Files", unit="file"):
        try:
            # --- Load file ONCE in the main process ---
            with open(str(pkl_file), 'rb') as f:
                data = pickle.load(f)
            
            # --- Prepare all job arguments for this file ---
            pkl_path_stem = Path(pkl_file).stem
            first_timestep = list(data['attention_maps'].keys())[0]
            num_blocks = len(data['attention_maps'][first_timestep])
            num_heads = data['attention_maps'][first_timestep][0].shape[1]
            batch_size = data['attention_maps'][first_timestep][0].shape[0]
            timesteps = sorted(data['attention_maps'].keys())

            # Create a list of all jobs for the inner loop
            job_args_list = []
            for sample_idx in range(batch_size):
                for timestep in timesteps:
                    for block_idx in range(num_blocks):
                        for head_idx in range(num_heads):
                            job_args_list.append(
                                (pkl_path_stem, temp_cache_dir, 
                                 sample_idx, timestep, block_idx, head_idx)
                            )
            
            # --- PASS 1 (Parallel Inner Loop) ---
            tqdm.write(f"  Pass 1: Rendering {len(job_args_list)} PNGs for {pkl_file.name}...")
            
            with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers, initializer=init_worker, initargs=(data,)) as executor:
                # Use executor.map and wrap with tqdm for a nested progress bar
                list(tqdm(
                    executor.map(render_single_png_task, job_args_list),
                    total=len(job_args_list),
                    desc=f"  ↳ Rendering PNGs",
                    unit="png",
                    leave=False # Clear bar after completion
                ))
            
            # --- PASS 2 (Sequential) ---
            # tqdm.write(f"  Pass 2: Assembling PDF for {pkl_file.name}...")
            # pass_2_assemble_pdf(pkl_path_stem, str(pdf_output_dir), str(temp_cache_dir), num_blocks, num_heads, batch_size, timesteps)
            
            success_count += 1
            
        except Exception as e:
            tqdm.write(f"A critical error occurred while processing {pkl_file}: {e}")
            
    # --- PASS 3: Cleanup ---
    try:
        shutil.rmtree(temp_cache_dir)
        print(f"Cleaned up temporary cache: {temp_cache_dir}")
    except Exception as e:
        print(f"Warning: Could not clean up cache {temp_cache_dir}: {e}")

    print(f"\n--- All processing complete. ---")
    print(f"Successfully created {success_count} / {len(pkl_files)} PDF reports in {pdf_output_dir}")

# --- IMPORTANT: Add this guard for multiprocessing ---
if __name__ == '__main__':
    main()