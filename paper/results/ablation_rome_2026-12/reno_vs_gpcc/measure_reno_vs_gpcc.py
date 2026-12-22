"""
Part A (no retraining) of request 7: for an already-trained ON checkpoint, re-derive the
exact integer anchor-position stream conduct_encoding() would produce (mask_anchor filter ->
round(anchor/voxel_size) -> Morton sort, see scene/gaussian_model.py conduct_encoding()), then
encode/decode that same stream with three codecs:
  1. G-PCC (utils/gpcc_utils.compress_gpcc)
  2. RENO, scene-adapted weights (<model_path>/reno_adapted.pt, written by train.py after its
     reno_train_interval fine-tuning loop)
  3. RENO, pretrained-only weights (submodules/reno/model/Ford/ckpt.pt)
Records byte size, N anchors, bits/anchor for each, and verifies exact round-trip decode
(re-sorted by Morton order, matching conduct_decoding()'s own re-sort after GPCC/RENO decode).
Does not touch the checkpoint's own bitstreams/ directory -- everything here is read-only
against the trained model, with any intermediate files written to a throwaway tempdir.
"""
import os
import sys
import json
import time
from argparse import ArgumentParser
from tempfile import TemporaryDirectory

import numpy as np
import torch

REPO_ROOT = "/workspace"
sys.path.insert(0, REPO_ROOT)

from scene import Scene, GaussianModel
from arguments import ModelParams, PipelineParams, OptimizationParams
from utils.gpcc_utils import compress_gpcc, decompress_gpcc, calculate_morton_order
from utils.reno_utils import compress_reno, decompress_reno

RENO_PRETRAINED_CKPT = os.path.join(REPO_ROOT, 'submodules', 'reno', 'model', 'Ford', 'ckpt.pt')


def main():
    parser = ArgumentParser()
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    op = OptimizationParams(parser)
    parser.add_argument("--log2", type=int, default=13)
    parser.add_argument("--log2_2D", type=int, default=15)
    parser.add_argument("--n_features", type=int, default=4)
    parser.add_argument("--plane_fusion", type=str, default='concat')
    parser.add_argument('--use_level_gate', action='store_true', default=True)
    parser.add_argument('--no_use_level_gate', dest='use_level_gate', action='store_false')
    parser.add_argument('--use_anchor_cond_norm', action='store_true', default=True)
    parser.add_argument('--no_use_anchor_cond_norm', dest='use_anchor_cond_norm', action='store_false')
    parser.add_argument('--use_causal_knn', action='store_true', default=True)
    parser.add_argument('--no_use_causal_knn', dest='use_causal_knn', action='store_false')
    parser.add_argument('--causal_knn_K', type=int, default=8)
    parser.add_argument('--causal_knn_hidden_mult', type=int, default=2)
    parser.add_argument('--mlp_grid_hidden_mult', type=int, default=4)
    parser.add_argument('--use_3gmm', action='store_true', default=False)
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    dataset = lp.extract(args)
    is_synthetic_nerf = os.path.exists(os.path.join(dataset.source_path, "transforms_train.json"))

    gaussians = GaussianModel(
        dataset.feat_dim, dataset.n_offsets, dataset.voxel_size,
        dataset.update_depth, dataset.update_init_factor, dataset.update_hierachy_factor,
        dataset.use_feat_bank,
        n_features_per_level=args.n_features, log2_hashmap_size=args.log2, log2_hashmap_size_2D=args.log2_2D,
        plane_fusion=args.plane_fusion, use_level_gate=args.use_level_gate, is_synthetic_nerf=is_synthetic_nerf,
        use_anchor_cond_norm=args.use_anchor_cond_norm, use_causal_knn=args.use_causal_knn,
        causal_knn_K=args.causal_knn_K, causal_knn_hidden_mult=args.causal_knn_hidden_mult,
        mlp_grid_hidden_mult=args.mlp_grid_hidden_mult, use_3gmm=args.use_3gmm,
        use_reno=True, reno_ckpt_path=RENO_PRETRAINED_CKPT,
        decoded_version=True,
    )
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    gaussians.eval()

    reno_adapted_path = os.path.join(dataset.model_path, 'reno_adapted.pt')
    existing_npz = os.path.join(dataset.model_path, 'bitstreams', 'xyz_gpcc.npz')
    existing_npz_size = os.path.getsize(existing_npz) if os.path.exists(existing_npz) else None
    # gaussians.voxel_size stays at whatever --voxel_size the CLI passed (0.0 for BungeeNeRF)
    # because Scene(..., load_iteration=...) restores anchors via load_ply_sparse_gaussian(),
    # which (unlike create_from_pcd(), only run on a from-scratch run) never recomputes/restores
    # self.voxel_size. The real value actually used at training time (when create_from_pcd() DID
    # run and auto-derived it from the point cloud, e.g. 4.3997e-05 for rome) is only preserved in
    # the npz this same checkpoint already wrote during training -- reuse that, exactly as
    # conduct_decoding() itself does (`voxel_size = float(data_dict['voxel_size'])`), instead of
    # gaussians.voxel_size (confirmed independently: this is also why estimate_final_bits_log's
    # "anchor" MB figure for voxel_size=0 datasets is a tiny placeholder that every prior report
    # in this series has had to override with the real bitstreams/xyz_gpcc.npz size).
    assert existing_npz_size is not None, f"{existing_npz} not found -- can't recover the real voxel_size"
    voxel_size = float(np.load(existing_npz, allow_pickle=True)['voxel_size'])

    with torch.no_grad():
        mask_anchor = gaussians.get_mask_anchor.to(torch.bool)[:, 0]
        _anchor = gaussians.get_anchor[mask_anchor]
        _anchor_int = torch.round(_anchor / voxel_size)
        sorted_indices = calculate_morton_order(_anchor_int)
        _anchor_int = _anchor_int[sorted_indices]
        N = _anchor_int.shape[0]

        results = {}
        methods = [
            ('gpcc', None),
            ('reno_adapted', reno_adapted_path),
            ('reno_pretrained', RENO_PRETRAINED_CKPT),
        ]
        with TemporaryDirectory() as tmp:
            for name, ckpt in methods:
                if name == 'reno_adapted' and not os.path.exists(ckpt):
                    results[name] = {'error': f'{ckpt} not found'}
                    continue
                t0 = time.time()
                if name == 'gpcc':
                    strings = compress_gpcc(_anchor_int)
                else:
                    strings = compress_reno(_anchor_int, ckpt_path=ckpt)
                enc_time = time.time() - t0
                npz_path = os.path.join(tmp, f'{name}.npz')
                np.savez_compressed(npz_path, voxel_size=voxel_size, means_strings=strings)
                size_bytes = os.path.getsize(npz_path)

                # round-trip decode, matching conduct_decoding()'s own re-sort after decode
                data_dict = np.load(npz_path, allow_pickle=True)
                means_strings_loaded = data_dict['means_strings'].tobytes()
                t0 = time.time()
                if name == 'gpcc':
                    dec = decompress_gpcc(means_strings_loaded).cuda()
                else:
                    dec = decompress_reno(means_strings_loaded, ckpt_path=ckpt).cuda()
                dec_time = time.time() - t0
                dec_sorted_idx = calculate_morton_order(dec)
                dec = dec[dec_sorted_idx]
                exact_match = bool(torch.equal(dec.to(_anchor_int.dtype), _anchor_int))
                max_abs_diff = float((dec.to(_anchor_int.dtype) - _anchor_int).abs().max().item())

                entry = {
                    'bytes': size_bytes,
                    'N_anchors': N,
                    'bits_per_anchor': size_bytes * 8 / N,
                    'enc_time_sec': enc_time,
                    'dec_time_sec': dec_time,
                    'decode_exact_match': exact_match,
                    'decode_max_abs_diff': max_abs_diff,
                }
                if name == 'reno_adapted' and existing_npz_size is not None:
                    entry['matches_existing_bitstreams_xyz_gpcc_npz'] = (size_bytes == existing_npz_size)
                    entry['existing_bitstreams_xyz_gpcc_npz_bytes'] = existing_npz_size
                results[name] = entry
                print(f"{name}: bytes={size_bytes} bits/anchor={entry['bits_per_anchor']:.4f} "
                      f"exact_match={exact_match}", flush=True)

        out = {
            'model_path': dataset.model_path,
            'N_anchors': N,
            'voxel_size': voxel_size,
            'existing_bitstreams_xyz_gpcc_npz_bytes': existing_npz_size,
            'reno_adapted_pt_exists': os.path.exists(reno_adapted_path),
            'methods': results,
        }
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(args.out_json, 'w') as f:
            json.dump(out, f, indent=2)
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
