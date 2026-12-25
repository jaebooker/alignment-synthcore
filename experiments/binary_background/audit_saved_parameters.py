"""Independently audit saved parameters with NumPy; never train or tune.

Requires omitted world dumps restored from the preservation manifest.
Added during preservation; the frozen runner and protocol stay byte-identical.
"""
import json
from pathlib import Path

import numpy as np
import torch


def main():
    outputs = Path(__file__).resolve().parent / 'outputs'
    records = [json.loads(line) for line in (outputs / 'records.jsonl').read_text().splitlines()]
    assert len(records) == 108
    max_recovery_error = 0.0
    max_reconstruction_error = 0.0
    for row in records:
        world = torch.load(outputs / f"world-{row['seed']}.pt", weights_only=True)
        checkpoint = torch.load(outputs / f"{row['seed']}-{row['amplitude']}-{row['variance']}-{row['method']}.pt", weights_only=True)
        features, coefficients, background = [world[key].numpy() for key in ['F', 'C', 'B']]
        decoder, encoder, bias, decoder_bias, scale = [checkpoint[key].numpy() for key in ['W', 'E', 'be', 'bd', 'scale']]
        similarity = features @ (decoder / np.linalg.norm(decoder, axis=1, keepdims=True)).T
        error = abs(float(similarity.max(axis=1).mean()) - row['mmcs'])
        max_recovery_error = max(max_recovery_error, error)
        assert error < 1e-6
        heldout = (row['amplitude'] * coefficients @ features + row['variance'] ** .5 * background)[4096:]
        pre = (heldout - decoder_bias) @ encoder + bias
        selected = np.argpartition(pre, -2, axis=1)[:, -2:]
        rows = np.arange(len(pre))[:, None]
        codes = np.zeros_like(pre)
        if row['method'] == 'binary':
            codes[rows, selected] = 1
        else:
            codes[rows, selected] = np.maximum(pre[rows, selected], 0)
        if row['method'] != 'topk':
            codes *= scale
        mse = float(np.mean(np.sum((codes @ decoder + decoder_bias - heldout) ** 2, axis=1)))
        error = abs(mse - row['heldout_mse'])
        max_reconstruction_error = max(max_reconstruction_error, error)
        assert error < 1e-4
    report = dict(numpy_decoder_recovery_checks=len(records), max_mmcs_error=max_recovery_error,
                  numpy_heldout_reconstruction_checks=len(records), max_absolute_mse_error=max_reconstruction_error)
    (outputs / 'preservation_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
