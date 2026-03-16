import argparse
import json
import numpy as np
from PIL import Image
import logging

def get_args():
    parser = argparse.ArgumentParser(description='Generate JSON statistics from predicted mask PNG files')
    parser.add_argument('--input', '-i', metavar='INPUT', nargs='+', help='Filenames of input mask PNG files', required=True)
    parser.add_argument('--output', '-o', metavar='OUTPUT', nargs='+', help='Filenames of output JSON files')
    parser.add_argument('--mask-values', type=int, nargs='+', default=[0, 1, 2], help='List of mask values (e.g., 0 1 2)')
    return parser.parse_args()

def get_output_filenames(args):
    def _generate_name(fn):
        return f'{os.path.splitext(fn)[0]}_stats.json'
    return args.output or list(map(_generate_name, args.input))

def save_mask_stats(mask, mask_values, json_filename):
    """Save statistics of mask classes to a JSON file."""
    stats = {}
    total_pixels = mask.size
    for value in mask_values:
        count = np.sum(mask == value)
        proportion = count / total_pixels if total_pixels > 0 else 0
        stats[f'class_{value}'] = {
            'pixel_count': int(count),
            'proportion': float(proportion)
        }
    with open(json_filename, 'w') as f:
        json.dump(stats, f, indent=4)
    logging.info(f'Mask statistics saved to {json_filename}')

def main():
    args = get_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    in_files = args.input
    out_files = get_output_filenames(args)

    for i, filename in enumerate(in_files):
        logging.info(f'Processing mask {filename} ...')
        mask = np.array(Image.open(filename))
        save_mask_stats(mask, args.mask_values, out_files[i])

if __name__ == '__main__':
    main()