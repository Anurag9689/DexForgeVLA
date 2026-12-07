import mujoco
import mujoco.viewer
import cv2
import numpy as np
import os
import time
import threading
import queue

# Load the model
xml_path = 'franka_shadow_scene.xml'
if not os.path.exists(xml_path):
    print(f"Error: Cannot find model file '{xml_path}'")
    exit(1)

model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)

# Create a directory to save images
os.makedirs('screenshots', exist_ok=True)

# --- Create synchronization tools ---
data_lock = threading.Lock()
print("Data lock created.")
render_queue = queue.Queue()
print("Render queue created.")

# --- ADD THIS EVENT ---
# This event will signal the render thread that the viewer is ready
viewer_ready_event = threading.Event()
# ---

# Flag to signal the rendering thread to stop
stop_render_thread = False

def rendering_thread_func():
    """
    Dedicated thread that creates its own renderer and handles 
    all rendering requests from the queue.
    """
    
    # --- 1. WAIT for the viewer to launch before creating renderer ---
    print("[RendererThread] Waiting for viewer to initialize...")
    viewer_ready_event.wait() # This line will block until .set() is called
    print("[RendererThread] Viewer is ready, creating renderer...")
    # ---

    try:
        # 2. Create the renderer *after* the viewer is up
        renderer = mujoco.Renderer(model, height=480, width=640)
        print("[RendererThread] Offscreen renderer created successfully.")
    except Exception as e:
        print(f"[RendererThread] FATAL: Failed to create renderer: {e}")
        return # Exit the thread

    while not stop_render_thread:
        try:
            # Wait for a request from the queue
            cam_name = render_queue.get(timeout=0.1)
            if cam_name is None: # Sentinel value to stop the thread
                break
            
            # --- 3. Render and Save (as before) ---
            pixels = None
            try:
                with data_lock:
                    renderer.update_scene(data, camera=cam_name)
                pixels = renderer.render()
            except Exception as e:
                print(f"[RendererThread] Error rendering {cam_name}: {e}")
                continue

            # --- 4. Save to File (as before) ---
            if pixels is not None:
                try:
                    img_bgr = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    filename = f"screenshots/{cam_name}_{timestamp}.png"
                    cv2.imwrite(filename, img_bgr)
                    print(f"[RendererThread] Saved {filename}")
                except Exception as e:
                    print(f"[RendererThread] Error saving image file: {e}")
            
            render_queue.task_done()
            
        except queue.Empty:
            continue

    del renderer
    print("[RendererThread] Exiting and cleaning up renderer.")


def key_callback(keycode):
    """Callback for key presses - just puts a request into the queue."""
    if keycode == ord('H') or keycode == ord('h'):
        print("[Viewer Thread] Queuing request for head_camera")
        render_queue.put('head_camera')
    elif keycode == ord('R') or keycode == ord('r'):
        print("[Viewer Thread] Queuing request for wrist_camera")
        render_queue.put('wrist_camera')

# --- Start the dedicated rendering thread ---
render_worker = threading.Thread(target=rendering_thread_func, name="RendererThread", daemon=True)
render_worker.start()
print("Dedicated rendering thread started (waiting for viewer).")

# Launch the viewer
print("Launching viewer...")
try:
    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        
        # --- ADD THIS LINE ---
        # Signal the render thread that the viewer is up and GLFW is initialized
        viewer_ready_event.set()
        print("Viewer launched, signaled render thread.")
        # ---

        print("\n=============================================================")
        # ...(print statements)...
        print("=============================================================\n")

        # Base target controls (as before)
        base_target_controls = np.array([
            0.029, 0.617, 0.232, -1.69, 2.67, 3.28, -0.464, # Arm
            0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 # Hand
        ])
        # base_target_controls = np.array([
        #     1.5732, 1.5124, -0.1535, -1.9220, -2.0136, 1.7374, -0.9995, # Arm
        #     0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 # Hand
        # ])
        # base_target_controls = np.array([
        #     1.7876, 1.5653, -0.2317, -2.0286, -1.8774, 1.0305, -1.3066, # Arm
        #     0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 # Hand
        # ])
        if len(base_target_controls) != model.nu: exit(1)
        try: ctrl_index_ffj3 = model.actuator('rh_A_FFJ3').id
        except KeyError: exit(1)
        
        count = 0
        while viewer.is_running():
            step_start = time.time()
            with data_lock:
                if count < 2:
                    data.ctrl[:] = base_target_controls
                count += 1
                # current_time = time.time()
                # ffj3_target = 0.5 * np.sin(current_time * 2) + 0.5
                # data.ctrl[ctrl_index_ffj3] = ffj3_target
                mujoco.mj_step(model, data)

            viewer.sync()
            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

except KeyboardInterrupt:
    print("\nCtrl+C detected. Shutting down...")
finally:
    print("Signaling render thread to stop...")
    stop_render_thread = True
    render_queue.put(None) 
    render_worker.join(timeout=2)
    print("Render thread joined.")
    print("Viewer closed.")