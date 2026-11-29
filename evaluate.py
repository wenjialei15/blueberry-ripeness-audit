"""Calibrate once, then score disjoint image groups and export a static report."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from berries import features, fit, infer, iou, load_examples, proposals, read, split, to_boxes


METHODS = ('color', 'context')
MATCH = 0.5
THRESHOLDS = (0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85)


def select_boxes(boxes, probabilities):
    scores = probabilities[:, 1:].sum(axis=1)
    order = np.argsort(-scores, kind='stable')
    order = order[scores[order] >= min(THRESHOLDS)]
    selected = []
    while len(order):
        index = order[0]
        selected.append(index)
        rest = order[1:]
        overlap = iou(boxes[index:index + 1], boxes[rest])[0]
        order = rest[overlap <= 0.36]
    keep = np.asarray(selected, dtype=int)
    return boxes[keep], probabilities[keep, 2] >= probabilities[keep, 1], scores[keep]


def match(predictions, targets):
    overlaps = iou(predictions, targets)
    result = []
    for row in overlaps:
        index = int(np.argmax(row)) if len(row) else -1
        if index < 0 or row[index] < MATCH:
            result.append(-1)
        else:
            result.append(index)
            overlaps[:, index] = -1
    return np.asarray(result, dtype=int)


def maturity(labels):
    return float(np.mean(labels)) if len(labels) else None


def evaluate_photo(photo, method, threshold):
    boxes, ripe, scores = photo['predictions'][method]
    keep = scores >= threshold
    boxes, ripe, scores = boxes[keep], ripe[keep], scores[keep]
    truth = photo['labels']
    hits = match(boxes, photo['targets'])
    detected = hits >= 0
    detected_truth = truth[hits[detected]]
    totals = np.bincount(truth, minlength=4)
    found = np.bincount(detected_truth, minlength=4)
    correct = np.bincount(detected_truth[(detected_truth >= 2) == ripe[detected]], minlength=4)
    reference = maturity(truth >= 2)
    prediction = maturity(ripe)
    return {'count': int(len(boxes)), 'reference_count': int(len(truth)), 'matched': int(detected.sum()),
            'reference': reference, 'prediction': prediction,
            'error_pp': (prediction - reference) * 100 if prediction is not None else None,
            'reference_by_class': totals.tolist(), 'found_by_class': found.tolist(),
            'correct_by_class': correct.tolist(), 'mean_score': float(scores.mean()) if len(scores) else 0.0,
            'boxes': boxes, 'ripe': ripe}


def f1_threshold(photos, method):
    candidates = []
    for threshold in THRESHOLDS:
        values = [evaluate_photo(photo, method, threshold) for photo in photos]
        matches = sum(value['matched'] for value in values)
        total = sum(value['count'] + value['reference_count'] for value in values)
        candidates.append((2 * matches / total, -threshold))
    return -max(candidates)[1]


def uncertainty(color, context):
    if context['prediction'] is None:
        return 2.0
    disagreement = 1.0 if color['prediction'] is None else abs(color['prediction'] - context['prediction'])
    return disagreement + 0.35 * (1 - context['mean_score']) + 0.25 / np.sqrt(context['count'])


def summary(rows, method):
    values = [row[method] for row in rows]
    errors = [item['error_pp'] for item in values if item['error_pp'] is not None]
    matched = sum(item['matched'] for item in values)
    total = sum(item['reference_count'] for item in values)
    predicted = sum(item['count'] for item in values)
    totals = np.sum([item['reference_by_class'] for item in values], axis=0).tolist()
    found = np.sum([item['found_by_class'] for item in values], axis=0).tolist()
    correct = np.sum([item['correct_by_class'] for item in values], axis=0).tolist()
    return {'images': len(values), 'scored_images': len(errors), 'true_fruits': total, 'detected_fruits': predicted,
            'matched_fruits': matched, 'precision': matched / predicted if predicted else None,
            'recall': matched / total if total else None, 'bias_pp': float(np.mean(errors)) if errors else None,
            'mae_pp': float(np.mean(np.abs(errors))) if errors else None,
            'rmse_pp': float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
            'groups': [{'condition': label, 'total': sum(totals[i] for i in indexes),
                        'matched': sum(found[i] for i in indexes), 'typed': sum(correct[i] for i in indexes)}
                       for label, indexes in (('visible', (0, 2)), ('occluded', (1, 3)))],
            'class_totals': totals, 'class_matches': found, 'class_correct': correct}


def interval(rows):
    grouped = {}
    for row in rows:
        a, b = row['color']['error_pp'], row['context']['error_pp']
        if a is not None and b is not None:
            grouped.setdefault(row['group'], []).append(abs(b) - abs(a))
    rng = np.random.default_rng(136)
    blocks = [v for _, v in sorted(grouped.items())]
    if len(blocks) < 2:
        return None
    sums = np.asarray([sum(block) for block in blocks])
    sizes = np.asarray([len(block) for block in blocks])
    indices = rng.integers(0, len(blocks), size=(2000, len(blocks)))
    deltas = sums[indices].sum(axis=1) / sizes[indices].sum(axis=1)
    return {'delta_pp': float(sums.sum() / sizes.sum()), 'low': float(np.quantile(deltas, 0.025)),
            'high': float(np.quantile(deltas, 0.975)), 'pairs': int(sizes.sum())}


def extract(example, cache):
    from berries import EDGE, RADII

    path = cache / (example.digest + f'-{EDGE}-' + '-'.join(map(str, RADII)) + '-v1.npz')
    image, labels, targets = read(example)
    if path.exists():
        with np.load(path) as stored:
            return image, labels, targets, stored['boxes'], stored['features']
    candidates = proposals(image)
    boxes = to_boxes(candidates)
    x = features(image, candidates)
    np.savez_compressed(path, boxes=boxes, features=x)
    return image, labels, targets, boxes, x


def case_record(photo, result, photos_folder):
    image, _, _ = read(photo['example'])
    identifier = result['id']
    image.save(photos_folder / (identifier + '.jpg'), quality=82, optimize=True)
    return {'id': identifier, 'file': f'cases/{identifier}.jpg', 'width': image.width, 'height': image.height,
            'truth_boxes': np.column_stack((photo['targets'], photo['labels'])).round(2).tolist(),
            'predicted_boxes': np.column_stack((result['context']['boxes'], result['context']['ripe'])).round(2).tolist()}


def run(folder, output, cache):
    cache.mkdir(parents=True, exist_ok=True)
    partitions = split(load_examples(folder))
    manifest = {}
    photos = {'calibration': [], 'test': [], 'source_check': []}
    items = []
    rng = np.random.default_rng(243)
    counter = 0
    models = {}
    true_counts = Counter()
    for partition, groups in partitions.items():
        if partition == 'calibration':
            models = {method: fit(items, full=(method == 'context')) for method in METHODS}
        print(f'{partition}: {len(groups)} groups', flush=True)
        for index, group in enumerate(groups):
            group_id = f'{partition}-{index:03d}'
            for example in group:
                image, labels, targets, boxes, x = extract(example, cache)
                true_counts[partition] += len(labels)
                manifest[example.identifier] = {'split': partition, 'group': group_id, 'sha256': example.digest}
                overlaps = iou(boxes, targets)
                best = overlaps.max(axis=1)
                if partition == 'train':
                    positives = np.where(best >= MATCH)[0]
                    negatives = np.where(best <= 0.25)[0]
                    chosen = rng.choice(negatives, min(len(negatives), max(100, len(positives))), replace=False)
                    labels_by_proposal = 1 + (labels[overlaps[positives].argmax(axis=1)] >= 2).astype(int)
                    items.append((x[np.r_[positives, chosen]], np.r_[labels_by_proposal, np.zeros(len(chosen), dtype=int)]))
                else:
                    centers = (targets[:, :2] + targets[:, 2:]) / 2
                    radii = np.sqrt(np.prod(targets[:, 2:] - targets[:, :2], axis=1)) / 2
                    crop_x = features(image, np.column_stack((centers, radii, np.zeros(len(radii))))) if partition != 'calibration' else None
                    # The controlled diagnostic supplies true boxes and never changes detector predictions.
                    if crop_x is not None:
                        crop_p = infer(models['color'], crop_x)
                        crop_ripeness = crop_p[:, 2] >= crop_p[:, 1]
                    else:
                        crop_ripeness = None
                    photo = {'example': example, 'group': group_id, 'labels': labels, 'targets': targets,
                             'proposals_recall': int((overlaps.max(axis=0) >= MATCH).sum()),
                             'crop_ripeness': crop_ripeness,
                             'predictions': {method: select_boxes(boxes, infer(model, x)) for method, model in models.items()}}
                    photos[partition].append(photo)
                counter += 1
                if counter % 20 == 0:
                    print(f'Processed {counter}/140 images', flush=True)

    thresholds = {method: f1_threshold(photos['calibration'], method) for method in METHODS}

    def score(photo):
        result = {method: evaluate_photo(photo, method, thresholds[method]) for method in METHODS}
        return {'id': photo['example'].identifier, 'group': photo['group'], **result,
                'occluded_share': float(np.mean(photo['labels'] % 2 == 1)),
                'uncertainty': float(uncertainty(result['color'], result['context'])),
                'proposals_recall': photo['proposals_recall']}

    cal = [score(photo) for photo in photos['calibration']]
    cutoff = float(np.quantile([row['uncertainty'] for row in cal], 0.8))
    test = [score(photo) for photo in photos['test']]
    other_source = [score(photo) for photo in photos['source_check']]
    crop_scores = []
    for photo in photos['test']:
        truth = photo['labels'] >= 2
        predicted = photo['crop_ripeness']
        crop_scores.append(float(abs(predicted.mean() - truth.mean()) * 100))
    for row in test:
        row['review'] = row['uncertainty'] > cutoff or row['context']['prediction'] is None
    kept = [row for row in test if not row['review']]
    output.mkdir(parents=True, exist_ok=True)
    photos_folder = output / 'cases'
    photos_folder.mkdir(exist_ok=True)
    valid = [row for row in test if row['context']['error_pp'] is not None]
    examples = [min(valid, key=lambda row: abs(row['context']['error_pp'])),
                max(valid, key=lambda row: abs(row['context']['error_pp'])),
                max(test, key=lambda row: row['uncertainty'])] if valid else []
    by_id = {photo['example'].identifier: photo for photo in photos['test']}
    cases = {row['id']: case_record(by_id[row['id']], row, photos_folder) for row in examples}
    payload = {'schema': 1, 'dataset': 'BlueberryDCM v1', 'source': 'https://doi.org/10.5281/zenodo.14002517',
               'source_images': counter, 'seed': 136, 'iou': MATCH, 'thresholds': thresholds, 'review_cutoff': cutoff,
               'split': {key: {'groups': len(groups), 'images': sum(map(len, groups)), 'fruits': true_counts[key]}
                         for key, groups in partitions.items()},
               'summary': {method: summary(test, method) for method in METHODS}, 'paired': interval(test),
               'source_check': {method: summary(other_source, method) for method in METHODS},
               'after_review': summary(kept, 'context') if kept else None,
               'supplied_boxes_color_mae_pp': float(np.mean(crop_scores)),
               'proposal_oracle_recall': sum(row['proposals_recall'] for row in test) / true_counts['test'],
               'cases': list(cases.values()), 'images': test}
    for row in test:
        for method in METHODS:
            del row[method]['boxes'], row[method]['ripe']
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    (output / 'results.json').write_bytes((data + '\n').encode('utf-8'))
    (output / 'data.js').write_bytes(('const STUDY_DATA = ' + data + ';\n').encode('utf-8'))
    (output.parent / 'split.json').write_bytes((json.dumps(manifest, indent=2) + '\n').encode('utf-8'))
    print(json.dumps({key: payload[key] for key in ('split', 'summary', 'paired', 'after_review')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('.cache/source'))
    parser.add_argument('--output', type=Path, default=Path('docs'))
    parser.add_argument('--cache', type=Path, default=Path('.cache/features'))
    options = parser.parse_args()
    run(options.dataset, options.output, options.cache)
