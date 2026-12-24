"""Check the pixel-patch tokenizer against a dataset and extend it when it falls short.

A pixel-patch tokenizer stores 2x2 RGB patches; encoding picks the nearest one.
New biomes bring colours and patterns it never stored (snow whites, ice blues),
which then come out wrong however well the model trains. This step measures, per
label combination, the share of pixels the tokenizer cannot reproduce within a
small tolerance. The tokenizer is lossy by design, so the yardstick is the scenes it
was built for (the reference labels): a combination needs help when it is worse than
the worst reference scene by more than the margin. New patches are then learned from
those combinations only, from the TRAIN split (never validation or the fixed test
set). Existing codes keep their meaning; an old patch can only find a closer match.

    python -m tokenizer.auto_extend --manifest dataset/manifest.json --root dataset \
        --tokenizer work/tokenizer_base.pt --out work/tokenizer.pt --report work/run/tokenizer_check.json

The report says whether it extended, and the coverage before and after.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokenizer.pixel_patches import PixelPatchTokenizer


def nearest(points, centers, budget=1 << 24):
    """Index of the nearest centre for each point, in pieces of at most `budget` distances
    (64 MB of floats), however many points and centres there are."""
    norms = centers.square().sum(1); labels = []
    rows = max(1, budget // max(1, len(centers)))
    for part in points.split(rows):
        best = torch.full((len(part),), float('inf'), device=part.device)
        index = torch.zeros(len(part), dtype=torch.long, device=part.device)
        base = part.square().sum(1, keepdim=True)
        for start in range(0, len(centers), budget):
            block = centers[start:start + budget]
            value, where = (base - 2 * part @ block.T + norms[start:start + budget]).min(1)
            better = value < best; best[better] = value[better]; index[better] = where[better] + start
        labels.append(index)
    return torch.cat(labels)


def bad_pixels(patches, codebook, tolerance):
    """(N,12) patches in [0,1] -> (N,4) bool: pixel not reproduced within tolerance/255."""
    recon = codebook[nearest(patches, codebook)]
    diff = (recon - patches).abs().reshape(-1, 3, 4).amax(1)
    return diff > tolerance / 255 + 1e-6


def coverage(groups, codebook, tolerance):
    """groups: {combination: (N,12) patches} -> per-combination bad-pixel share, worst first."""
    rows = []
    for key, patches in groups.items():
        rows.append(dict(combination=key, bad_pixel_fraction=float(bad_pixels(patches, codebook, tolerance).float().mean())))
    rows.sort(key=lambda r: -r['bad_pixel_fraction'])
    return dict(worst=rows[0]['bad_pixel_fraction'] if rows else 0.,
                mean=sum(r['bad_pixel_fraction'] for r in rows) / max(1, len(rows)), combinations=rows)


def extend_codebook(codebook, patches, count, tolerance, seed, iterations=10):
    """Append up to `count` real patches covering what `codebook` misses. Old rows are untouched."""
    missed = patches[bad_pixels(patches, codebook, tolerance).any(1)]
    if not len(missed): return codebook, 0
    generator = torch.Generator().manual_seed(seed)
    k = min(count, len(torch.unique(missed, dim=0)))
    centers = missed[torch.randperm(len(missed), generator=generator)[:k].to(missed.device)].clone()
    for _ in range(iterations):   # k-means on the missed patches only (frequent ones pull harder)
        labels = nearest(missed, centers)
        sums = torch.zeros_like(centers).index_add_(0, labels, missed)
        sizes = torch.bincount(labels, minlength=k)
        moved = sizes > 0
        centers[moved] = sums[moved] / sizes[moved, None]
    # Snap each centre to a real patch so colours stay exact pixel-art values
    # (unique patches only: pixel art repeats, which keeps this small).
    candidates = torch.unique(missed, dim=0)
    snapped = candidates[nearest(centers, candidates)]
    seen = {bytes((row * 255).round().byte().cpu().numpy()) for row in codebook}
    extra = []
    for row in snapped:
        key = bytes((row * 255).round().byte().cpu().numpy())
        if key not in seen: seen.add(key); extra.append(row)
    if not extra: return codebook, 0
    book = torch.cat([codebook, torch.stack(extra)])
    assert torch.equal(book[:len(codebook)], codebook)
    return book, len(extra)


def train_patches(manifest, root, per_combination, seed):
    """Patches of up to `per_combination` train images per label combination."""
    from datasets.compositional_dataset import CompositionalDataset
    data = CompositionalDataset(str(manifest), str(root), 'train')
    by_key = defaultdict(list)
    for index, entry in enumerate(data.entries):
        by_key['/'.join(entry[f] for f in data.condition_fields)].append(index)
    generator = torch.Generator().manual_seed(seed); groups = {}; used = []
    for key, indices in sorted(by_key.items()):
        pick = [indices[i] for i in torch.randperm(len(indices), generator=generator)[:per_combination].tolist()]
        images = torch.stack([data[i][0] for i in pick])
        groups[key] = PixelPatchTokenizer.patches(images).reshape(-1, 12)
        used += [data.entries[i]['filename'] for i in pick]
    return groups, used


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference_rows(rows, reference_labels):
    """Combinations made only of values the base tokenizer was built for."""
    if not reference_labels: return []
    fields = list(reference_labels)
    return [r for r in rows if all(v in reference_labels[f] for f, v in zip(fields, r['combination'].split('/')))]


def run(manifest, root, tokenizer, out, report, max_bad_fraction=0.02, tolerance=4, per_combination=16,
        extend_tokens=1024, max_vocab=4096, seed=731301, allow_extend=True, device=None,
        reference_labels=None, margin=1.25):
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    checkpoint = torch.load(tokenizer, map_location='cpu', weights_only=False)
    if checkpoint.get('model_type') != 'pixel_patch_v1':
        raise SystemExit('Only pixel-patch tokenizers can be checked and extended')
    codebook = checkpoint['codebook'].float().to(device)
    groups, used = train_patches(manifest, root, per_combination, seed)
    groups = {k: v.to(device) for k, v in groups.items()}
    before = coverage(groups, codebook, tolerance)
    reference = reference_rows(before['combinations'], reference_labels)
    baseline = max((r['bad_pixel_fraction'] for r in reference), default=None)
    # The base tokenizer is fine for the scenes it was built for; others must come close to them.
    limit = max(max_bad_fraction, baseline * margin) if baseline is not None else max_bad_fraction
    print(f'Tokenizer check: {len(codebook)} codes; worst combination {before["worst"]:.2%} unreproduced pixels '
          f'({before["combinations"][0]["combination"]}); reference scenes up to '
          f'{"n/a" if baseline is None else f"{baseline:.2%}"}; limit {limit:.2%}', flush=True)
    result = dict(base_sha256=sha(tokenizer), base_vocab=len(codebook), limit=limit, floor=max_bad_fraction,
                  margin=margin, baseline=baseline, reference_combinations=len(reference),
                  tolerance=tolerance, before=before, extended=False, added_tokens=0)
    needed = before['worst'] > limit
    if needed and allow_extend:
        room = min(extend_tokens, max_vocab - len(codebook))
        if room <= 0: raise SystemExit(f'Tokenizer already has {len(codebook)} codes; max_vocab is {max_vocab}')
        # Fit only on the combinations over the limit, so the new codes go where they are needed.
        poor = [r['combination'] for r in before['combinations'] if r['bad_pixel_fraction'] > limit]
        book, added = extend_codebook(codebook, torch.cat([groups[k] for k in poor]), room, tolerance, seed)
        after = coverage(groups, book, tolerance)
        print(f'Extended by {added} codes to {len(book)}; worst combination now {after["worst"]:.2%}', flush=True)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(model_type='pixel_patch_v1', codebook=book.cpu(),
                        config=dict(num_embeddings=len(book), patch_size=2, in_channels=3),
                        fit=dict(parent_sha256=result['base_sha256'], retained_tokens=len(codebook), added_tokens=added,
                                 seed=seed, method='auto_extend_v1', split='train', training_filenames=used,
                                 validation_used=False, test_used=False,
                                 manifest_sha256=sha(manifest))), out)
        result.update(extended=True, added_tokens=added, after=after,
                      warning=None if after['worst'] <= limit else
                      f'Still {after["worst"]:.2%} unreproduced pixels after extending (limit {limit:.2%}); '
                      'raise extend_tokens or check the images')
    else:
        if Path(out).resolve() != Path(tokenizer).resolve(): shutil.copy2(tokenizer, out)
        if needed:
            result['warning'] = f'{before["worst"]:.2%} unreproduced pixels (limit {limit:.2%}) but extending is turned off'
    result.update(sha256=sha(out), vocab_size=len(torch.load(out, map_location='cpu', weights_only=False)['codebook']))
    Path(report).parent.mkdir(parents=True, exist_ok=True)
    Path(report).write_text(json.dumps(result, indent=2))
    if result.get('warning'): print('WARNING:', result['warning'], flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--manifest', required=True); p.add_argument('--root', required=True)
    p.add_argument('--tokenizer', required=True); p.add_argument('--out', required=True)
    p.add_argument('--report', required=True)
    p.add_argument('--max-bad-fraction', type=float, default=0.02, help='Lowest limit, used without reference scenes')
    p.add_argument('--reference-labels', help='JSON {field: [values]} the base tokenizer was built for')
    p.add_argument('--margin', type=float, default=1.25, help='Allowed factor over the worst reference scene')
    p.add_argument('--tolerance', type=int, default=4, help='Allowed channel difference, out of 255')
    p.add_argument('--per-combination', type=int, default=16)
    p.add_argument('--extend-tokens', type=int, default=1024)
    p.add_argument('--max-vocab', type=int, default=4096)
    p.add_argument('--seed', type=int, default=731301)
    p.add_argument('--no-extend', action='store_true')
    a = p.parse_args()
    run(a.manifest, a.root, a.tokenizer, a.out, a.report, a.max_bad_fraction, a.tolerance, a.per_combination,
        a.extend_tokens, a.max_vocab, a.seed, allow_extend=not a.no_extend,
        reference_labels=json.loads(a.reference_labels) if a.reference_labels else None, margin=a.margin)


if __name__ == '__main__':
    main()
