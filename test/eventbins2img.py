import os
import os.path as osp
import sys

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.append(BASE_DIR)
plt.switch_backend('TkAgg')
from cacti.utils.event import event as e
'''
        self.skip_inds = {
            'basket_09':[31, 32, 33, 34],
            'may29_rooftop_handheld_02':[17, 70],
            'may29_rooftop_handheld_03':[306],
            'may29_rooftop_handheld_05':[21],
        }
'''
# 原始事件
# EVENT_PATH = [r'H:\LJH\bs_ergb\1_TEST\basket_09\events\000031.npz']
# EVENT_PATH = [r'H:\LJH\bs_ergb\1_TEST\basket_09\events\000032.npz']
# EVENT_PATH = [r'H:\LJH\bs_ergb\1_TEST\basket_09\events\000033.npz']
# EVENT_PATH = [r'H:\LJH\bs_ergb\1_TEST\ball_06\events\000058.npz']
# EVENT_PATH = [r'H:\LJH\bs_ergb\1_TEST\pen_03\events\000035.npz']
# EVENT_PATH = [r'H:\LJH\bs_ergb\1_TEST\basket_09\events\000034.npz']
# EVENT_PATH = [r'H:\LJH\bs_ergb\1_TEST\basket_09\events\000035.npz']
# EVENT_PATH = [r'H:\LJH\bs_ergb\3_TRAINING\may29_rooftop_handheld_02\events\000034.npz']
# EVENT_PATH = [r'H:\LJH\bs_ergb\3_TRAINING\may29_rooftop_handheld_02\events\000034.npz']
# EVENT_PATH = [r'H:\LJH\bs_ergb\3_TRAINING\may29_rooftop_handheld_03\events\000306.npz']
# EVENT_PATH = [r'H:\LJH\bs_ergb\3_TRAINING\may29_rooftop_handheld_05\events\000021.npz']
EVENT_PATH = [r'H:\LJH\bs_ergb\1_TEST\basket_09\events\000031.npz']
IMAGE_HEIGHT = 625
IMAGE_WIDTH = 970
NUM_BINS = 8


def event_sequence_to_rgb_img(event_seq, target_width=IMAGE_WIDTH, target_height=IMAGE_HEIGHT):
    if len(event_seq._features) == 0:
        return np.zeros((target_height, target_width, 3), dtype=np.uint8)

    x_coords = event_seq._features[:, e.X_COLUMN].astype(np.int32)
    y_coords = event_seq._features[:, e.Y_COLUMN].astype(np.int32)
    polarities = event_seq._features[:, e.POLARITY_COLUMN]

    rgb_img = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    valid_mask = (
        (x_coords >= 0)
        & (x_coords < target_width)
        & (y_coords >= 0)
        & (y_coords < target_height)
    )

    pos_mask = valid_mask & (polarities > 0)
    neg_mask = valid_mask & (polarities < 0)

    rgb_img[y_coords[pos_mask], x_coords[pos_mask]] = [255, 0, 0]
    rgb_img[y_coords[neg_mask], x_coords[neg_mask]] = [0, 0, 255]
    return rgb_img


def split_event_sequence_by_bins(event_seq, num_bins):
    if len(event_seq._features) == 0:
        return [event_seq.copy() for _ in range(num_bins)]

    start_time = event_seq.start_time()
    end_time = event_seq.end_time()
    if end_time <= start_time:
        return [event_seq.copy()] + [event_seq.filter_by_mask(np.zeros(len(event_seq), dtype=bool)) for _ in range(num_bins - 1)]

    timestamps = np.linspace(start_time, end_time, num_bins + 1)
    bin_sequences = []
    features = event_seq._features

    for bin_idx in range(num_bins):
        left = timestamps[bin_idx]
        right = timestamps[bin_idx + 1]
        if bin_idx == num_bins - 1:
            mask = (features[:, e.TIMESTAMP_COLUMN] >= left) & (features[:, e.TIMESTAMP_COLUMN] <= right)
        else:
            mask = (features[:, e.TIMESTAMP_COLUMN] >= left) & (features[:, e.TIMESTAMP_COLUMN] < right)
        bin_sequences.append(event_seq.filter_by_mask(mask))

    return bin_sequences


def show_event_bins(event_path=EVENT_PATH, num_bins=NUM_BINS):
    event_seq = e.EventSequence.from_npz_files(event_path, IMAGE_HEIGHT, IMAGE_WIDTH)

    # plt.figure(figsize=(8, 6))
    # plt.imshow(event_sequence_to_rgb_img(event_seq))
    # plt.title("Original Event Image", fontsize=12)
    # plt.axis("off")
    # plt.show()

    bin_sequences = split_event_sequence_by_bins(event_seq, num_bins)
    cols = min(num_bins, 5)
    rows = int(np.ceil(num_bins / cols))
    plt.figure(figsize=(4 * cols, 4 * rows))

    for bin_idx, bin_seq in enumerate(bin_sequences):
        plt.subplot(rows, cols, bin_idx + 1)
        plt.imshow(event_sequence_to_rgb_img(bin_seq))
        plt.title(f"Bin {bin_idx} / events={len(bin_seq)}", fontsize=10)
        plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    show_event_bins(EVENT_PATH, NUM_BINS)