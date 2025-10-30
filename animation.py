import os
import argparse
import glob
import random
from os.path import join as pjoin
from tqdm import tqdm
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import mpl_toolkits.mplot3d.axes3d as p3

def plot_3d_motion(save_path, kinematic_tree, joints, title, figsize=(10, 10), fps=120, radius=4):
#     matplotlib.use('Agg')

    # Normalize/decide whether to show title
    title_str = '' if title is None else str(title)
    show_title = title_str.strip() != '' and title_str.strip().lower() != 'none'
    title_sp = title_str.split(' ')
    if len(title_sp) > 10:
        title_str = '\n'.join([' '.join(title_sp[:10]), ' '.join(title_sp[10:])])
    def init():
        ax.set_xlim3d([-radius / 2, radius / 2])
        ax.set_ylim3d([0, radius])
        ax.set_zlim3d([0, radius])
        if show_title:
            fig.suptitle(title_str, fontsize=20)
        ax.grid(b=False)

    def plot_xzPlane(minx, maxx, miny, minz, maxz):
        ## Plot a plane XZ
        verts = [
            [minx, miny, minz],
            [minx, miny, maxz],
            [maxx, miny, maxz],
            [maxx, miny, minz]
        ]
        xz_plane = Poly3DCollection([verts])
        xz_plane.set_facecolor((0.5, 0.5, 0.5, 0.5))
        try:
            xz_plane.set_zorder(0)
        except Exception:
            pass
        ax.add_collection3d(xz_plane)

    #         return ax

    # (seq_len, joints_num, 3)
    joints = np.asarray(joints)
    if joints.ndim == 3 and joints.shape[-1] == 3:
        data = joints.copy()
    elif joints.ndim == 2 and joints.shape[-1] % 3 == 0:
        J = joints.shape[-1] // 3
        data = joints.reshape(joints.shape[0], J, 3)
    else:
        data = joints.copy().reshape(len(joints), -1, 3)
    data = np.asarray(data, dtype=np.float32)
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    fig = plt.figure(figsize=figsize)
    try:
        ax = p3.Axes3D(fig, auto_add_to_figure=False)
        fig.add_axes(ax)
    except TypeError:
        ax = p3.Axes3D(fig)
    init()
    MINS = data.min(axis=0).min(axis=0)
    MAXS = data.max(axis=0).max(axis=0)
    colors = ['red', 'blue', 'black', 'red', 'blue',  
              'darkblue', 'darkblue', 'darkblue', 'darkblue', 'darkblue',
             'darkred', 'darkred','darkred','darkred','darkred']
    frame_number = data.shape[0]
    #     print(data.shape)

    height_offset = MINS[1]
    data[:, :, 1] -= height_offset
    trajec = data[:, 0, [0, 2]]
    
    data[..., 0] -= data[:, 0:1, 0]
    data[..., 2] -= data[:, 0:1, 2]

    #     print(trajec.shape)

    def update(index):
        #print(index)
        ax.clear()
        # Per-frame limits based on current points (autoscale-like)
        curr = data[index]
        x_min = float(curr[:, 0].min())
        x_max = float(curr[:, 0].max())
        y_min = float(curr[:, 1].min())
        y_max = float(curr[:, 1].max())
        z_min = float(curr[:, 2].min())
        z_max = float(curr[:, 2].max())
        rx = max(x_max - x_min, 1e-6)
        ry = max(y_max - y_min, 1e-6)
        rz = max(z_max - z_min, 1e-6)
        base = max(rx, ry, rz)
        pad = 0.15 * base
        ax.set_xlim3d([x_min - pad, x_max + pad])
        ax.set_ylim3d([max(0.0, y_min - pad), y_max + pad])
        ax.set_zlim3d([z_min - pad, z_max + pad])
        try:
            ax.set_box_aspect((rx + 2*pad, ry + 2*pad, rz + 2*pad))
        except Exception:
            pass
        ax.view_init(elev=120, azim=-90)
        ax.dist = 7.5
        #         ax =
        plot_xzPlane(MINS[0]-trajec[index, 0], MAXS[0]-trajec[index, 0], 0, MINS[2]-trajec[index, 1], MAXS[2]-trajec[index, 1])
#         ax.scatter(data[index, :22, 0], data[index, :22, 1], data[index, :22, 2], color='black', s=3)
        
        if index > 1:
            ax.plot3D(trajec[:index, 0]-trajec[index, 0], np.zeros_like(trajec[:index, 0]), trajec[:index, 1]-trajec[index, 1], linewidth=1.0,
                      color='blue')
        #             ax = plot_xzPlane(ax, MINS[0], MAXS[0], 0, MINS[2], MAXS[2])
        
        
        for i, (chain, color) in enumerate(zip(kinematic_tree, colors)):
#             print(color)
            if i < 5:
                linewidth = 4.0
            else:
                linewidth = 2.0
            ax.plot3D(data[index, chain, 0], data[index, chain, 1], data[index, chain, 2], linewidth=linewidth, color=color)
        #         print(trajec[:index, 0].shape)

        try:
            ax.set_axis_off()
        except Exception:
            plt.axis('off')
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])

    ani = FuncAnimation(fig, update, frames=frame_number, interval=1000/fps, repeat=False)

    ani.save(save_path, fps=fps)
    plt.close()


def collect_npy_in_dir(src_dir, recursive=False):
    os.makedirs(src_dir, exist_ok=True)
    if recursive:
        return sorted(glob.glob(os.path.join(src_dir, '**', '*.npy'), recursive=True))
    else:
        return sorted([pjoin(src_dir, fn) for fn in os.listdir(src_dir) if fn.lower().endswith('.npy')])


def main():
    parser = argparse.ArgumentParser(description='Randomly visualize motions from a folder of .npy files')
    parser.add_argument('--src-dir', default='./data/HumanML3D/new_joints', help='Directory containing .npy motion files')
    parser.add_argument('--out-dir', default='./data/HumanML3D/animation', help='Output directory for animations')
    parser.add_argument('--num', type=int, default=5, help='Number of files to sample (0 = all)')
    parser.add_argument('--seed', type=int, default=0, help='Random seed for sampling when --num > 0')
    parser.add_argument('--recursive', action='store_true', help='Search .npy files recursively under --src-dir')
    parser.add_argument('--fps', type=int, default=20, help='FPS for output animation')
    args = parser.parse_args()

    kinematic_chain = [[0, 2, 5, 8, 11], [0, 1, 4, 7, 10], [0, 3, 6, 9, 12, 15], [9, 14, 17, 19, 21], [9, 13, 16, 18, 20]]
    os.makedirs(args.out_dir, exist_ok=True)

    all_npy = collect_npy_in_dir(args.src_dir, recursive=args.recursive)
    if args.num and args.num > 0 and len(all_npy) > args.num:
        random.seed(args.seed)
        npy_paths = sorted(random.sample(all_npy, k=args.num))
    else:
        npy_paths = all_npy
    if not npy_paths:
        print(f"[info] No .npy files found in {args.src_dir} (recursive={args.recursive}).")
        return

    for npy_path in tqdm(sorted(npy_paths)):
        try:
            data = np.load(npy_path)
        except Exception as e:
            print(f"[error] Failed to load {npy_path}: {e}")
            continue
        base = os.path.basename(npy_path)
        save_path = pjoin(args.out_dir, base[:-3] + 'mp4')
        # Skip existing to save time
        if os.path.exists(save_path):
            # print(f"[skip] Exists: {save_path}")
            pass
        plot_3d_motion(save_path, kinematic_chain, data, title="None", fps=args.fps, radius=4)


if __name__ == '__main__':
    main()
