import numpy as np
import os
import time
import argparse
import glob
import pickle
import yaml

# --- Prerequisites ---
try:
    import zarr
    import cv2
    import h5py
    import matplotlib.cm
except ImportError:
    print("Error: Required packages ('zarr', 'opencv-python', 'h5py', 'matplotlib') not found.")
    print("Please install them in your (dexgraspvla) environment:")
    print("pip install zarr opencv-python h5py matplotlib")
    exit()
# ---

# ######################################################################
# ## LOGIC FOR --training FLAG (Zarr Replay Buffer)
# ######################################################################

class ReplayBuffer:
    """Dummy base class for StreamingReplayBuffer"""
    def __init__(self):
        pass

class ZarrImageReference:
    """Lazy loading image data reference"""
    def __init__(self, zarr_array):
        self.zarr_array = zarr_array
        self.shape = zarr_array.shape
        self.dtype = zarr_array.dtype
        self.chunks = zarr_array.chunks

    def __getitem__(self, idx):
        return self.zarr_array[idx]

    def __len__(self):
        return len(self.zarr_array)

class StreamingReplayBuffer(ReplayBuffer):
    """
    Streaming replay buffer, for handling large-scale zarr data
    """
    def __init__(self, root=None):
        self._data = None
        self._meta = None
        self._episode_ends = None
        self.zarr_path = None
        
    @classmethod
    def copy_from_path(cls, path, keys=None):
        buffer = cls()
        buffer.zarr_path = path
        src = zarr.open(path, mode='r')
        
        buffer._meta = dict()
        if 'meta' in src:
            for key, value in src['meta'].items():
                if len(value.shape) == 0:
                    buffer._meta[key] = np.array(value)
                else:
                    buffer._meta[key] = value[:]
        
        buffer._data = dict()
        if 'data' not in src:
            src_data = src
        else:
            src_data = src['data']
            
        if keys is None:
            keys = list(src_data.keys())
            
        for key in keys:
            arr = src_data[key]
            if key in ['rgbm', 'right_cam_img', 'right_state', 'action']:
                buffer._data[key] = ZarrImageReference(arr)
            else:
                buffer._data[key] = arr[:]
                
        return buffer

    @property
    def data(self):
        return self._data

    @property
    def meta(self):
        return self._meta

    @property
    def episode_ends(self):
        if self._episode_ends is None:
            if 'episode_ends' in self.meta:
                self._episode_ends = self.meta['episode_ends'] # Fixed path
            else:
                first_data = next(iter(self.data.values()))
                self._episode_ends = np.array([len(first_data)])
        return self._episode_ends

    def __len__(self):
        if self._episode_ends is None:
             _ = self.episode_ends
        
        if len(self.episode_ends) == 0:
            return 0
        return int(self.episode_ends[-1])

    def __getitem__(self, key):
        return self.data[key]


def load_inference_config():
    """Load system configuration from YAML file"""
    config_path = os.path.join(os.path.dirname(__file__), 'inference_utils', 'config.yaml')
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def scale(x, lower, upper):
    """
    Scale a list of angles from [-1, 1] to a specified range [lower, upper].

    Parameters:
    x (list or np.ndarray): List of angles in the range [-1, 1].
    lower (list or np.ndarray): Lower bounds for each angle.
    upper (list or np.ndarray): Upper bounds for each angle.

    Returns:
    np.ndarray: Scaled angles.
    """
    x = np.array(x, dtype=np.float32)
    lower = np.array(lower, dtype=np.float32)
    upper = np.array(upper, dtype=np.float32)

    if len(x.shape) > 1:
        lower = np.expand_dims(lower, axis=0)  # Shape (1, 7)
        upper = np.expand_dims(upper, axis=0)  # Shape (1, 7)

    return 0.5 * (x + 1.0) * (upper - lower) + lower



def unscale(x, lower, upper):
    """
    Convert a list of scaled values to [-1, 1].

    Parameters:
    x (list of float): List of scaled values.
    lower (list of float): List of lower bounds for scaling.
    upper (list of float): List of upper bounds for scaling.
    
    Returns:
    list of float: List of unscaled values.
    """
    return [(xi - lower_i) * 2 / (upper_i - lower_i) - 1 for xi, lower_i, upper_i in zip(x, lower, upper)]


def visualize_training_data():
    """
    Main logic for visualizing the Zarr training data.
    """
    DATA_PATH = 'data/grasp_demo_example' # Path to your zarr dataset

    if not os.path.exists(DATA_PATH):
        print(f"Error: Directory not found: {DATA_PATH}")
        print("Please run this script from your 'DexGraspVLA' project root.")
        return

    print(f"Loading data from: {DATA_PATH}")
    
    try:
        buffer = StreamingReplayBuffer.copy_from_path(DATA_PATH)
    except Exception as e:
        print(f"Error loading Zarr data: {e}")
        return

    total_steps = len(buffer)
    if total_steps == 0:
        print("Error: Loaded data, but it has 0 steps.")
        return
        
    print(f"Data loaded. Total steps: {total_steps}")
    print("Keys found:", list(buffer.data.keys()))

    print("\n--- Starting Training Data Visualization ---")
    print("  Press [Space] to pause/play.")
    print("  Press [Q] to quit.")
    print("  Press [A] to go back one frame.")
    print("  Press [D] to go forward one frame.")
    
    paused = True
    i = 0
    config = load_inference_config()
    dof_lower_limits = config['robot']['dof_limits']['lower']
    dof_upper_limits = config['robot']['dof_limits']['upper']
    while True:
        try:
            head_image_data = buffer['rgbm'][i]       # This is (H, W, 4)
            wrist_image = buffer['right_cam_img'][i] # This is (H, W, 3)
            right_state = buffer['right_state'][i]
            print("right_state: ", right_state.shape, type(right_state))
            right_state = scale(np.array(buffer['right_state'][i][:7]).round(3), dof_lower_limits[:7], dof_upper_limits[:7])
            right_state[1] = -1*right_state[1]
            right_state[2] = -1*right_state[2]
            right_state[6] = -1*right_state[6]
            action = buffer['action'][i]
            print("action: ", action.shape, type(action))
            action = scale(np.array(buffer['action'][i][:7]).round(3), dof_lower_limits[:7], dof_upper_limits[:7])
            action[1] = -1*action[1]
            action[2] = -1*action[2]
            action[6] = -1*action[6]
        except Exception as e:
            print(f"Error getting frame {i}: {e}")
            i = (i + 1) % total_steps
            continue

        head_rgb = head_image_data[..., :3]
        head_rgb_bgr = cv2.cvtColor(head_rgb, cv2.COLOR_RGB2BGR)
        wrist_image_bgr = cv2.cvtColor(wrist_image, cv2.COLOR_RGB2BGR)
        wrist_image_bgr_cp = cv2.cvtColor(wrist_image, cv2.COLOR_RGB2BGR)

        if head_rgb_bgr.shape[0] != wrist_image_bgr.shape[0]:
            target_h = wrist_image_bgr.shape[0]
            target_w = max(1, int(round(head_rgb_bgr.shape[1] * target_h / max(1, head_rgb_bgr.shape[0]))))
            head_rgb_bgr = cv2.resize(head_rgb_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)

        combined_image = np.hstack([head_rgb_bgr, wrist_image_bgr, wrist_image_bgr_cp])
        
        cv2.putText(combined_image, f"Step: {i+1}/{total_steps}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(combined_image, "Head Image", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        wrist_x_off = head_rgb_bgr.shape[1] + 10
        cv2.putText(combined_image, "Wrist Image", (wrist_x_off, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(combined_image, f"Right State: {right_state[:7]}", (wrist_x_off, 120), 
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.putText(combined_image, f"Action: {action[:7]}", (wrist_x_off, 160), 
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        if paused:
            cv2.putText(combined_image, "PAUSED", (10, 90), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.imshow("DexGraspVLA Training Data (Head RGB | Wrist RGB)", combined_image)
        
        key = cv2.waitKey(30 if not paused else 0)

        if key == ord('q'):
            break
        elif key == ord(' '):
            paused = not paused
        elif key == ord('a'):
            i = max(0, i - 1)
            paused = True
        elif key == ord('d'):
            i = min(total_steps - 1, i + 1)
            paused = True
        
        if not paused:
            i = (i + 1)
            if i >= total_steps:
                i = 0 

    cv2.destroyAllWindows()
    print("Training data visualization finished.")


# ######################################################################
# ## LOGIC FOR --logs FLAG (HDF5 Log Directories)
# ######################################################################

def find_latest_log_dir(base_dir='logs/demo'):
    """Finds the most recent log directory in the base path."""
    log_dirs = [os.path.join(base_dir, d) for d in os.listdir(base_dir) 
                if os.path.isdir(os.path.join(base_dir, d))]
    if not log_dirs:
        return None
    latest_log_dir = max(log_dirs, key=os.path.getmtime)
    return latest_log_dir

def create_heatmap(attn_map_img):
    """Normalizes a 2D attention map and applies a color map."""
    if attn_map_img.max() > attn_map_img.min():
        norm_img = (attn_map_img - attn_map_img.min()) / (attn_map_img.max() - attn_map_img.min())
    else:
        norm_img = np.zeros_like(attn_map_img)
    
    heatmap = matplotlib.cm.viridis(norm_img)[..., :3] * 255
    heatmap = heatmap.astype(np.uint8)
    # Convert heatmap from RGB to BGR for OpenCV
    heatmap_bgr = cv2.cvtColor(heatmap, cv2.COLOR_RGB2BGR)
    return heatmap_bgr, norm_img

def load_attention_maps(attn_dir):
    """
    Loads all attention maps from a directory into a dictionary.
    
    Now returns a dict per step with 'head_heatmap', 'wrist_heatmap', 
    'head_norm', and 'wrist_norm'.
    """
    attn_maps = {}
    if not os.path.exists(attn_dir):
        return attn_maps
        
    pkl_files = glob.glob(os.path.join(attn_dir, "*.pkl"))
    
    try:
        import torch
    except ImportError:
        print("Warning: PyTorch not found. Cannot process attention maps.")
        return attn_maps

    for pkl_file in pkl_files:
        try:
            step_num = int(os.path.splitext(os.path.basename(pkl_file))[0])
            with open(pkl_file, 'rb') as f:
                save_dict = pickle.load(f)
            
            if not isinstance(save_dict, dict) or 'attention_maps' not in save_dict:
                print(f"Warning: {pkl_file} is not a valid attention map dict.")
                continue

            all_timestep_maps = save_dict['attention_maps']
            first_timestep_key = next(iter(all_timestep_maps))
            attn_map_for_step = all_timestep_maps[first_timestep_key]
            attn_map_tensor = attn_map_for_step[-1] # Get last layer's map
            
            if hasattr(attn_map_tensor, 'detach'):
                attn_map = attn_map_tensor.detach().cpu().numpy()
            else:
                attn_map = np.array(attn_map_tensor)

            # Shape is (B, Heads, Query, Key). B=1.
            # Average over all heads
            attn_map_avg_heads = attn_map[0].mean(axis=0) # Shape: (Query, Key)
            
            # --- THIS IS THE FIX ---
            # Sum attention from ALL query tokens to the keys
            attn_to_keys = attn_map_avg_heads.sum(axis=0) # Shape: (K,)
            
            # --- MODIFIED PART ---
            # Get keys for HEAD CAMERA (first 1369 tokens)
            head_attn_total = attn_to_keys[:1369] # Shape: (1369,)
            head_attn_img = head_attn_total.reshape(37, 37)
            
            # Get keys for WRIST CAMERA (next 1369 tokens)
            wrist_attn_total = attn_to_keys[1369:2738] # Shape: (1369,)
            wrist_attn_img = wrist_attn_total.reshape(37, 37)
            
            # Create heatmaps and normalized maps
            head_heatmap_bgr, head_norm = create_heatmap(head_attn_img)
            wrist_heatmap_bgr, wrist_norm = create_heatmap(wrist_attn_img)
            
            # --- END MODIFIED PART ---

            attn_maps[step_num] = {
                'head_heatmap': head_heatmap_bgr,
                'wrist_heatmap': wrist_heatmap_bgr,
                'head_norm': head_norm,
                'wrist_norm': wrist_norm
            }
            
        except Exception as e:
            print(f"Warning: Could not load/process attention map {pkl_file}: {e}")
            
    return attn_maps

def draw_text(img, text, pos, color=(0, 255, 0), scale=0.5, thickness=1):
    """Helper to draw text on an image."""
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)

def create_overlay(rgb_img, norm_attn_map):
    """Applies the normalized attention map as an overlay on the RGB image."""
    # Resize attention map to match image dimensions
    h, w = rgb_img.shape[:2]
    norm_attn_upsampled = cv2.resize(norm_attn_map, (w, h), interpolation=cv2.INTER_LINEAR)
    
    # Convert RGB image to HSV
    # Note: OpenCV uses BGR, so we must convert RGB input to BGR first
    bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    hsv_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    
    # Multiply the Value (V) channel by the attention map
    # hsv_img is (H, W, 3). V channel is hsv_img[..., 2]
    # Ensure V channel is float for multiplication, then clip
    v_channel = hsv_img[..., 2].astype(np.float32)
    v_channel *= norm_attn_upsampled
    v_channel = np.clip(v_channel, 0, 255)
    
    hsv_img[..., 2] = v_channel.astype(np.uint8)
    
    # Convert back to BGR for display
    overlay_bgr = cv2.cvtColor(hsv_img, cv2.COLOR_HSV2BGR)
    return overlay_bgr


def visualize_log_data():
    """
    Main logic for visualizing the HDF5 log data.
    NOW INCLUDES A 2x3 SUBPLOT LAYOUT WITH OVERLAYS.
    """
    latest_run_dir = find_latest_log_dir()
    if latest_run_dir is None:
        print("Error: No log directories found in 'logs/demo/'.")
        return

    print(f"Visualizing latest run: {latest_run_dir}")

    # --- 1. Load Key Moment Images (Optional, good for sanity check) ---
    images_dir = os.path.join(latest_run_dir, 'images')
    try:
        img_start_paths = glob.glob(os.path.join(images_dir, "*_head_image_start.png"))
        if img_start_paths:
            img_start = cv2.imread(img_start_paths[0])
            # cv2.imshow("Start Image", img_start) # Optional
    except Exception as e:
        print(f"Warning: Could not load key-moment images. {e}")

    # --- 2. Load Step-by-Step Data ---
    data_path = os.path.join(latest_run_dir, 'data.h5')
    attn_path = os.path.join(latest_run_dir, 'attn_maps')
    
    if not os.path.exists(data_path):
        print(f"Error: data.h5 not found in {latest_run_dir}.")
        print("Did you run inference.py with '--save_deployment_data'?")
        return

    print("Loading attention maps... (this may take a moment)")
    attn_maps = load_attention_maps(attn_path)
    if not attn_maps:
        print("Warning: No attention maps found or loaded. Attn windows will be black.")

    try:
        with h5py.File(data_path, 'r') as f:
            actions = f['action'][:]
            states = f['state'][:]
            rgbm_data = f['rgbm'][:]
            wrist_data = f['right_cam_img'][:]
    except Exception as e:
        print(f"Error: Could not read data.h5 file. {e}")
        return
        
    total_steps = len(actions)
    print(f"Loaded {total_steps} steps from data.h5.")

    # --- 3. Interactive Visualization Loop ---
    paused = True
    i = 0
    
    h, w = 240, 320 # Standard size for subplot windows
    
    while True:
        # --- Get data for step i ---
        head_rgb = rgbm_data[i][..., :3] # (H, W, 3) RGB
        mask = rgbm_data[i][..., 3]      # (H, W)
        wrist_img = wrist_data[i]        # (H, W, 3) RGB
        action = actions[i]
        state = states[i]
        
        # --- Get attention maps ---
        attn_map_dict = attn_maps.get(i)
        
        # Create black placeholders if no attention map
        default_heatmap = np.zeros((h, w, 3), dtype=np.uint8)
        default_overlay = np.zeros((h, w, 3), dtype=np.uint8)
        
        if attn_map_dict:
            head_heatmap = cv2.resize(attn_map_dict['head_heatmap'], (w, h))
            wrist_heatmap = cv2.resize(attn_map_dict['wrist_heatmap'], (w, h))
            head_overlay = create_overlay(head_rgb, attn_map_dict['head_norm'])
            head_overlay = cv2.resize(head_overlay, (w, h))
            wrist_overlay = create_overlay(wrist_img, attn_map_dict['wrist_norm'])
            wrist_overlay = cv2.resize(wrist_overlay, (w, h))
        else:
            head_heatmap = default_heatmap
            wrist_heatmap = default_heatmap
            head_overlay = default_overlay
            wrist_overlay = default_overlay


        # --- Prepare images for display ---
        # Convert source images to BGR for OpenCV display
        head_rgb_bgr = cv2.cvtColor(head_rgb, cv2.COLOR_RGB2BGR)
        wrist_img_bgr = cv2.cvtColor(wrist_img, cv2.COLOR_RGB2BGR)
        mask_bgr = cv2.cvtColor(mask * 255, cv2.COLOR_GRAY2BGR)

        # Resize all components to standard size
        head_rgb_small = cv2.resize(head_rgb_bgr, (w, h))
        wrist_img_small = cv2.resize(wrist_img_bgr, (w, h))
        mask_bgr_small = cv2.resize(mask_bgr, (w, h))

        # Add labels to images
        draw_text(head_rgb_small, "Head RGB", (10, 20))
        draw_text(wrist_img_small, "Wrist RGB", (10, 20))
        draw_text(mask_bgr_small, "Head Mask (from Cutie)", (10, 20))
        # draw_text(head_heatmap, "Head Attn (Heatmap)", (10, 20))
        # draw_text(wrist_heatmap, "Wrist Attn (Heatmap)", (10, 20))
        # draw_text(head_overlay, "Head Attn (Overlay)", (10, 20))
        # draw_text(wrist_overlay, "Wrist Attn (Overlay)", (10, 20)) # Replaced with mask

        # --- Create 2x3 Grid ---
        top_row = np.hstack([head_rgb_small, wrist_img_small, mask_bgr_small])
        bottom_row = np.hstack([head_heatmap, wrist_heatmap, head_overlay])
        combined_image = np.vstack([top_row, bottom_row])
        
        # --- Create Text Panel ---
        text_panel = np.zeros((combined_image.shape[0], 350, 3), dtype=np.uint8)
        draw_text(text_panel, f"Step: {i+1}/{total_steps}", (10, 30), (0, 255, 0), 0.6)
        
        draw_text(text_panel, "State (Arm 1-7, Hand 1-6)", (10, 60))
        draw_text(text_panel, f" Arm: {np.round(state[:7], 2)}", (10, 80), (255, 255, 255), 0.4)
        draw_text(text_panel, f" Hand: {np.round(state[7:], 2)}", (10, 100), (255, 255, 255), 0.4)

        draw_text(text_panel, "Action (Arm 1-7, Hand 1-6)", (10, 140))
        draw_text(text_panel, f" Arm: {np.round(action[:7], 2)}", (10, 160), (255, 255, 255), 0.4)
        draw_text(text_panel, f" Hand: {np.round(action[7:], 2)}", (10, 180), (255, 255, 255), 0.4)

        if paused:
            draw_text(text_panel, "PAUSED (Space=Play)", (10, 220), (0, 0, 255), 0.6)
            draw_text(text_panel, " (A=Back, D=Fwd, Q=Quit)", (10, 250), (255, 255, 255), 0.5)
        else:
            draw_text(text_panel, "PLAYING (Space=Pause)", (10, 220), (0, 255, 0), 0.6)

        # --- Combine Grid and Text Panel ---
        final_view = np.hstack([combined_image, text_panel])
        
        cv2.imshow("DexGraspVLA Log Visualization", final_view)
        
        # --- Handle Key Presses ---
        key = cv2.waitKey(30 if not paused else 0)

        if key == ord('q'):
            break
        elif key == ord(' '):
            paused = not paused
        elif key == ord('a'):
            i = max(0, i - 1)
            paused = True
        elif key == ord('d'):
            i = min(total_steps - 1, i + 1)
            paused = True
        
        if not paused:
            i = (i + 1)
            if i >= total_steps:
                i = 0 # Loop back to start

    cv2.destroyAllWindows()
    print("Log data visualization finished.")


# ######################################################################
# ## MAIN ARGUMENT PARSER
# ######################################################################

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DexGraspVLA Data Visualizer")
    
    # Create a mutually exclusive group, so only one can be chosen
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        '--training', 
        action='store_true', 
        help='Visualize the Zarr training dataset from "data/grasp_demo_example".'
    )
    group.add_argument(
        '--logs', 
        action='store_true', 
        help='Visualize the latest HDF5 log data from "logs/demo/".'
    )

    args = parser.parse_args()

    # Run the appropriate function based on the flag
    if args.training:
        print("Starting training data visualization...")
        visualize_training_data()
    elif args.logs:
        print("Starting log data visualization...")
        visualize_log_data()