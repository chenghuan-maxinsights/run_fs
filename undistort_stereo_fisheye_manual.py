#%%
import os
import json
import cv2
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def load_stereo_calibration(param_file, right_cam='fr', left_cam='fl'):
    """
    Load stereo calibration parameters from param.json.
    Right camera is cam1 (first), left camera is cam2 (second).
    R,T is the transformation from right camera to left camera.
    """
    with open(param_file, 'r') as f:
        params = json.load(f)
    
    # Extract right camera parameters (first camera)
    right_data = params[right_cam]
    K_right = np.array([
        [right_data['intrinsics'][0], 0, right_data['intrinsics'][2]],
        [0, right_data['intrinsics'][1], right_data['intrinsics'][3]],
        [0, 0, 1]
    ], dtype=np.float64)
    D_right = np.array(right_data['distortion_coeffs'], dtype=np.float64).reshape(-1, 1)
    
    # Extract left camera parameters (second camera)
    left_data = params[left_cam]
    K_left = np.array([
        [left_data['intrinsics'][0], 0, left_data['intrinsics'][2]],
        [0, left_data['intrinsics'][1], left_data['intrinsics'][3]],
        [0, 0, 1]
    ], dtype=np.float64)
    D_left = np.array(left_data['distortion_coeffs'], dtype=np.float64).reshape(-1, 1)
    
    # Compute relative transformation from right to left: T_left_right
    T_right_to_imu = np.array(params[f'T_{right_cam}_i'], dtype=np.float64)
    T_left_to_imu = np.array(params[f'T_{left_cam}_i'], dtype=np.float64)
    
    T_right_to_left = np.linalg.inv(T_left_to_imu) @ T_right_to_imu
    
    # Extract rotation and translation (ensure contiguous arrays)
    R = np.ascontiguousarray(T_right_to_left[:3, :3])
    T = np.ascontiguousarray(T_right_to_left[:3, 3].reshape(3, 1))
    
    # Image size
    img_size = tuple(right_data['resolution'])  # (width, height)
    
    return K_right, D_right, K_left, D_left, R, T, img_size


def stereo_rectify_fisheye(K_left, D_left, K_right, D_right, R, T, img_size, 
                           balance=0.0, fov_scale=1.0):
    """
    Perform stereo rectification for fisheye cameras.
    Right camera is cam1 (first), left camera is cam2 (second).
    
    Args:
        K_left, K_right: Camera intrinsic matrices (3x3)
        D_right, D_left: Distortion coefficients (4,) for fisheye model
        R: Rotation matrix from left to right camera (3x3)
        T: Translation vector from left to right camera (3x1)
        img_size: Image size (width, height)
        balance: Balance parameter (0=minimize FOV loss, 1=maximize FOV)
        fov_scale: Scale factor for FOV
    
    Returns:
        Rectification maps for both cameras (right first, then left)
    """
    """
    R: Output rotation matrix. Together with the translation vector T, 
    this matrix brings points given in the first camera's coordinate system to points 
    in the second camera's coordinate system. In more technical terms, 
    the tuple of R and T performs a change of basis from the 
    first camera's coordinate system to the second camera's coordinate system. 
    Due to its duality, this tuple is equivalent to the position of the first camera 
    with respect to the second camera coordinate system.
    T: Output translation vector, see description above.
    
    """
    # Stereo rectification for fisheye cameras.
    # newImageSize=(0,0) uses original size so P has correct pixel scale (avoid tiny P).

    def stereoRectify(R, T):
        """
        Compute rectification rotations so both cameras have the same orientation
        and the baseline is along X (disparity = horizontal).
        Convention: R, T take left camera -> right camera (p_right = R @ p_left + T).

        Step 1: Average rotation r_r
        R is the rotation left->right. In axis-angle, rvec*(-0.5) is "halfway back"
        from right toward left, so r_r rotates the right frame into an "average" frame
        that lies between left and right. Then:
          - r_r.T rotates left frame -> average frame
          - r_r    rotates right frame -> average frame
        """
        rvec, _ = cv2.Rodrigues(R)
        rvec *= -0.5  # half rotation (average orientation between left and right)
        r_r, _ = cv2.Rodrigues(rvec)

        # Step 2: Baseline in the average frame (we want it along X)
        t = r_r.dot(T)

        # Target X direction: same sign as baseline so disparity is positive
        if t[0] > 0:
            uu = np.array([1.0, 0, 0])[:, np.newaxis]
        else:
            uu = np.array([-1.0, 0, 0])[:, np.newaxis]

        # Step 3: Rotation wr around axis (t x uu) to align t with X
        # ww = axis * angle; Rodrigues(ww) rotates so t ends up along uu
        ww = np.cross(t.flatten(), uu.flatten())
        nw = np.linalg.norm(ww)
        if nw > 0.0:
            ww *= np.arccos(np.abs(t[0]) / np.linalg.norm(t)) / nw
        wr, _ = cv2.Rodrigues(ww)

        # Step 4: Final rectification rotations (camera frame -> rectified frame)
        # rectR1: left  -> rectified (left to average via r_r.T, then average to rectified via wr)
        # rectR2: right -> rectified (right to average via r_r, then average to rectified via wr)
        rectR1 = wr.dot(r_r.T)
        rectR2 = wr.dot(r_r)
        rectT = rectR2.dot(T)
        return rectR1, rectR2, rectT

    def stereoNewK(K1, K2, scale=1.0):
        newK = np.eye(3)
        fc_new = min(K1[1,1], K2[1,1])
        cc_new = (K1[:2,2]+K2[:2,2])*0.5
        newK[0,0] = fc_new*scale
        newK[1,1] = fc_new*scale
        newK[:2,2] = cc_new   
        return  newK
        
    rectR1, rectR2, rectT = stereoRectify(R, T)
    newK = stereoNewK(K_left, K_right, scale=1.0)
    map1x, map1y = cv2.fisheye.initUndistortRectifyMap(
        K_left, D_left, rectR1, newK, img_size, cv2.CV_16SC2
    )
    map2x, map2y = cv2.fisheye.initUndistortRectifyMap(
        K_right, D_right, rectR2, newK, img_size, cv2.CV_16SC2
    )
    
    return map1x, map1y, map2x, map2y, newK, T


def rectify_video(input_video, output_video, map_x, map_y, interpolation=cv2.INTER_LINEAR):
    """Rectify a video using the provided remap tables"""
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {input_video}")
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
    
    # Process frames with progress bar
    with tqdm(total=total_frames, desc=f"Processing {os.path.basename(input_video)}") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Rectify frame
            rectified_frame = cv2.remap(frame, map_x, map_y, interpolation=interpolation)
            
            # Write frame
            out.write(rectified_frame)
            pbar.update(1)
    
    cap.release()
    out.release()
    print(f"Saved rectified video to: {output_video}")


def write_epipolar_lines_video(
    left_video_path,
    right_video_path,
    output_video_path,
    map1x, map1y,
    map2x, map2y,
    num_lines=20,
    line_thickness=2,
    interpolation=cv2.INTER_LINEAR,
):
    """
    Generate a side-by-side video of rectified left | right with the same
    horizontal lines drawn on both. In rectified space epipolar lines are
    horizontal, so aligned lines indicate good rectification.
    """
    cap_l = cv2.VideoCapture(left_video_path)
    cap_r = cv2.VideoCapture(right_video_path)
    if not cap_l.isOpened():
        raise ValueError(f"Cannot open left video: {left_video_path}")
    if not cap_r.isOpened():
        raise ValueError(f"Cannot open right video: {right_video_path}")

    fps = cap_l.get(cv2.CAP_PROP_FPS) or 30.0
    total_l = int(cap_l.get(cv2.CAP_PROP_FRAME_COUNT))
    total_r = int(cap_r.get(cv2.CAP_PROP_FRAME_COUNT))
    n_frames = min(total_l, total_r)
    # Single rectified frame size (maps define it)
    h, w = map1x.shape[0], map1x.shape[1]
    # Side-by-side: left | right
    out_w = w * 2
    out_h = h
    # Horizontal line y positions (same on both sides)
    line_ys = np.linspace(0, h - 1, num_lines + 2, dtype=np.int32)[1:-1]
    np.random.seed(42)
    colors = [tuple(int(x) for x in np.random.randint(0, 255, 3).tolist()) for _ in range(num_lines)]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (out_w, out_h))
    if not out.isOpened():
        raise RuntimeError(f"Could not create output video: {output_video_path}")

    with tqdm(total=n_frames, desc="Epipolar lines video") as pbar:
        for _ in range(n_frames):
            ret_l, frame_l = cap_l.read()
            ret_r, frame_r = cap_r.read()
            if not ret_l or not ret_r:
                break
            rect_l = cv2.remap(
                frame_l, map1x, map1y, interpolation=interpolation, borderMode=cv2.BORDER_CONSTANT
            )
            rect_r = cv2.remap(
                frame_r, map2x, map2y, interpolation=interpolation, borderMode=cv2.BORDER_CONSTANT
            )
            for i, y in enumerate(line_ys):
                rect_l = cv2.line(
                    rect_l, (0, y), (w - 1, y), colors[i], line_thickness
                )
                rect_r = cv2.line(
                    rect_r, (0, y), (w - 1, y), colors[i], line_thickness
                )
            side_by_side = np.hstack([rect_l, rect_r])
            # Optional: vertical separator
            side_by_side[:, w : w + 2, :] = 255
            out.write(side_by_side)
            pbar.update(1)

    cap_l.release()
    cap_r.release()
    out.release()
    print(f"Saved epipolar lines video to: {output_video_path}")


def plot_camera_transforms_3d(param_file, save_path=None):
    """
    Plot IMU and all camera transformations in 3D space.
    
    Args:
        param_file: Path to param.json file
        save_path: Optional path to save the plot image
    """
    with open(param_file, 'r') as f:
        params = json.load(f)
    
    # Camera names
    cam_names = ['fl', 'fr', 'l', 'r']
    cam_colors = {'fl': 'red', 'fr': 'blue', 'l': 'green', 'r': 'orange'}
    cam_labels = {'fl': 'Front Left', 'fr': 'Front Right', 'l': 'Left', 'r': 'Right'}
    
    # Create figure
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Draw IMU coordinate frame at origin
    axis_length = 0.1
    ax.quiver(0, 0, 0, axis_length, 0, 0, color='red', arrow_length_ratio=0.3, linewidth=2, label='IMU X')
    ax.quiver(0, 0, 0, 0, axis_length, 0, color='green', arrow_length_ratio=0.3, linewidth=2, label='IMU Y')
    ax.quiver(0, 0, 0, 0, 0, axis_length, color='blue', arrow_length_ratio=0.3, linewidth=2, label='IMU Z')
    
    # Plot each camera
    for cam_name in cam_names:
        T_cam_imu_key = f'T_{cam_name}_i'
        if T_cam_imu_key not in params:
            continue
        
        T_cam_to_imu = np.array(params[T_cam_imu_key], dtype=np.float64)
        
        # Extract rotation and translation
        R = T_cam_to_imu[:3, :3]
        t = T_cam_to_imu[:3, 3]
        
        # Camera position
        cam_pos = t
        
        # Camera orientation (coordinate axes)
        cam_x = R[:, 0] * axis_length * 0.5  # X-axis of camera
        cam_y = R[:, 1] * axis_length * 0.5  # Y-axis of camera
        cam_z = R[:, 2] * axis_length * 0.5  # Z-axis of camera (optical axis)
        
        # Plot camera position
        ax.scatter(cam_pos[0], cam_pos[1], cam_pos[2], 
                  c=cam_colors[cam_name], s=100, marker='o', 
                  label=f'{cam_labels[cam_name]} ({cam_name})')
        
        # Plot camera coordinate axes (RGB for XYZ)
        ax.quiver(cam_pos[0], cam_pos[1], cam_pos[2],
                 cam_x[0], cam_x[1], cam_x[2],
                 color='red', arrow_length_ratio=0.2, linewidth=1.5, alpha=0.7)
        ax.quiver(cam_pos[0], cam_pos[1], cam_pos[2],
                 cam_y[0], cam_y[1], cam_y[2],
                 color='green', arrow_length_ratio=0.2, linewidth=1.5, alpha=0.7)
        ax.quiver(cam_pos[0], cam_pos[1], cam_pos[2],
                 cam_z[0], cam_z[1], cam_z[2],
                 color='blue', arrow_length_ratio=0.2, linewidth=1.5, alpha=0.7)
        
        # Add text label
        ax.text(cam_pos[0], cam_pos[1], cam_pos[2] + 0.02, cam_name.upper(),
               fontsize=10, weight='bold')
    
    # Set labels and title
    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    ax.set_zlabel('Z (m)', fontsize=12)
    ax.set_title('Camera Rig Configuration\n(IMU at Origin)', fontsize=14, weight='bold')
    
    # Set equal aspect ratio
    max_range = 0.15
    ax.set_xlim([-max_range, max_range])
    ax.set_ylim([-max_range, max_range])
    ax.set_zlim([-max_range, max_range])
    
    # Add legend
    ax.legend(loc='upper left', fontsize=9)
    
    # Add grid
    ax.grid(True, alpha=0.3)
    
    # Set viewing angle
    ax.view_init(elev=20, azim=45)
    
    plt.tight_layout()
    
    # Save or show
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved camera configuration plot to: {save_path}")
    
    plt.show()


def main():
    # # Rectify stereo fisheye video
    # base_path = "/home/max/andrew/recording_newego_6/"
    base_path = "/home/max/andrew/recording_chao/"
    left_video_file = "rgb_left.mp4"
    right_video_file = "rgb_right.mp4"
    # calibration_file = "param.json"
    
    # # Full pathsa
    left_video_path = os.path.join(base_path, left_video_file)
    right_video_path = os.path.join(base_path, right_video_file)
    # calibration_path = os.path.join(base_path, calibration_file)
    
    # Output paths (support .ts or .mp4 input)
    def _rectified_path(name):
        return os.path.splitext(name)[0] + "_rectified.mp4"
    left_output = os.path.join(base_path, _rectified_path(left_video_file))
    right_output = os.path.join(base_path, _rectified_path(right_video_file))

    print("\nLoading stereo calibration parameters...")
    # left camera is the first camera, right camera is the second camera
    with open("/home/max/andrew/chao//left_camera_calibration.json", "r") as f:
        left_intrinsics = json.load(f)
        K_left = np.array(left_intrinsics["K"]).reshape(3, 3)
        D_left = np.array(left_intrinsics["D"])
        
    with open("/home/max/andrew/chao//right_camera_calibration.json", "r") as f:
        right_intrinsics = json.load(f)
        K_right = np.array(right_intrinsics["K"]).reshape(3, 3)
        D_right = np.array(right_intrinsics["D"])
        img_size = (right_intrinsics["width"], right_intrinsics["height"])
    
    # R T is the transformation from the first camera (left) to the second camera (right)
    with open("/home/max/andrew/chao//stereo_calibration.json", "r") as f:
        extrinsics = json.load(f)
        R = np.array(extrinsics["rotation_matrix"])
        T = np.array(extrinsics["translation_vector"])




    # with open("/home/max/andrew/new_ego_forkd_3/left_camera_calibration.json", "r") as f:
    #     left_intrinsics = json.load(f)
    #     K_left = np.array(left_intrinsics["K"]).reshape(3, 3)
    #     D_left = np.array(left_intrinsics["D"])
        
    # with open("/home/max/andrew/new_ego_forkd_3/right_camera_calibration.json", "r") as f:
    #     right_intrinsics = json.load(f)
    #     K_right = np.array(right_intrinsics["K"]).reshape(3, 3)
    #     D_right = np.array(right_intrinsics["D"])
    #     img_size = (right_intrinsics["width"], right_intrinsics["height"])
    
    # # R T is the transformation from the first camera (left) to the second camera (right)
    # with open("/home/max/andrew/new_ego_forkd_3/stereo_calibration.json", "r") as f:
    #     extrinsics = json.load(f)
    #     R = np.array(extrinsics["rotation_matrix"])
    #     T = np.array(extrinsics["translation_vector"])



        
    print(f"Image size: {img_size}")
    print(f"Left camera (cam2) K:\n{K_left}")
    print(f"Left camera (cam2) D: {D_left.T}")
    print(f"Right camera (cam1) K:\n{K_right}")
    print(f"Right camera (cam1) D: {D_right.T}")
    print(f"Rotation R (left to right):\n{R}")
    print(f"Translation T (left to right):\n{T.T}")
    T = T.flatten()
    
    print("\nComputing stereo rectification...")
    map1x, map1y, map2x, map2y, newK, T = stereo_rectify_fisheye(
        K_left, D_left, K_right, D_right, R, T, img_size
    )
    print("newK:", newK)
    print("T:", T)
    print(f"\nRectifying left video: {left_video_path}")
    rectify_video(left_video_path, left_output, map1x, map1y)

    print(f"\nRectifying right video: {right_video_path}")
    rectify_video(right_video_path, right_output, map2x, map2y)

    # Side-by-side video with epipolar lines (same horizontal lines on both rectified views)
    epipolar_output = os.path.join(base_path, "stereo_epipolar_lines.mp4")
    print(f"\nWriting epipolar lines side-by-side video: {epipolar_output}")
    write_epipolar_lines_video(
        left_video_path,
        right_video_path,
        epipolar_output,
        map1x, map1y,
        map2x, map2y,
        num_lines=20,
        line_thickness=2,
    )
    
    print("\nStereo rectification complete!")
    print(f"Right rectified (cam1): {right_output}")
    print(f"Left rectified (cam2): {left_output}")
    print(f"Epipolar lines video: {epipolar_output}")


if __name__ == "__main__":
    main()

# %%
