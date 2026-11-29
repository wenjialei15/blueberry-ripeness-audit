"""Image-only CPU detector for the BlueberryDCM benchmark."""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageFilter


EDGE = 960
RADII = (4, 6, 9, 13, 19, 27, 39, 55)
CLASSES = ('Unblue_visible', 'Unblue_occluded', 'Blue_visible', 'Blue_occluded')


@dataclass(frozen=True)
class Example:
    identifier: str
    image: Path
    signature: int
    digest: str
    annotation: Path


def load_examples(folder):
    images = sorted(path for path in folder.rglob('*') if path.suffix.lower() in ('.jpg', '.jpeg'))
    labels = {path.stem: path for path in folder.rglob('*.xml')}
    examples = []
    for path in images:
        if path.stem not in labels:
            continue
        data = path.read_bytes()
        with Image.open(path) as im:
            tile = np.asarray(im.convert('L').resize((9, 8), Image.Resampling.BILINEAR))
        bits = tile[:, 1:] > tile[:, :-1]
        signature = int.from_bytes(np.packbits(bits).tobytes(), 'big')
        examples.append(Example(path.stem, path, signature, hashlib.sha256(data).hexdigest(), labels[path.stem]))
    if len(examples) != 140 or len({item.identifier for item in examples}) != 140:
        raise ValueError(f'Expected exactly 140 uniquely labelled canopy photos, found {len(examples)}')
    return examples


def split(examples, seed=136):
    parents = list(range(len(examples)))

    def batch(example):
        prefix, serial = re.fullmatch(r'(.*?)(\d+)', example.identifier).groups()
        return prefix, (int(serial) - 1) // 5

    def root(index):
        while parents[index] != index:
            index = parents[index]
        return index

    for i, first in enumerate(examples):
        for j, other in enumerate(examples[:i]):
            hamming = bin(first.signature ^ other.signature).count('1')
            if first.digest == other.digest or hamming <= 4 or batch(first) == batch(other):
                parents[root(i)] = root(j)
    groups = {}
    for i, example in enumerate(examples):
        groups.setdefault(root(i), []).append(example)
    source_check = [group for group in groups.values()
                    if any(item.identifier.startswith('MSU_Josh_') for item in group)]
    groups = [group for group in groups.values() if group not in source_check]
    random.Random(seed).shuffle(groups)
    first = round(len(groups) * 0.60)
    second = round(len(groups) * 0.80)
    return {'train': groups[:first], 'calibration': groups[first:second], 'test': groups[second:],
            'source_check': source_check}


def read(example):
    with Image.open(example.image) as source:
        image = source.convert('RGB')
    original_width, original_height = image.size
    image.thumbnail((EDGE, EDGE), Image.Resampling.LANCZOS)
    width, height = image.size
    root = ET.parse(example.annotation).getroot()
    if (int(root.findtext('size/width')), int(root.findtext('size/height'))) != (original_width, original_height):
        raise ValueError(f'Image and annotation sizes differ: {example.identifier}')
    labels = []
    boxes = []
    for item in root.findall('object'):
        labels.append(CLASSES.index(item.findtext('name')))
        boxes.append([float(item.findtext('bndbox/' + key)) for key in ('xmin', 'ymin', 'xmax', 'ymax')])
    boxes = np.asarray(boxes) * [width / original_width, height / original_height,
                                 width / original_width, height / original_height]
    labels = np.asarray(labels, dtype=int)
    return image, labels, boxes


def peaks(field, distance):
    src = np.pad(field, distance, mode='edge')
    height, width = field.shape
    result = np.ones_like(field, dtype=bool)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (1, -1), (-1, 1)):
        y, x = distance * (dy + 1), distance * (dx + 1)
        result &= field >= src[y:y + height, x:x + width]
    return np.where(result & (field >= 2.0))


def proposals(image):
    rgb = np.asarray(image).astype(np.float32)
    chroma = np.clip(128 + rgb[:, :, 2] - rgb[:, :, 1], 0, 255).astype(np.uint8)
    planes = (image.convert('L'), Image.fromarray(chroma))
    result = []
    for radius in RADII:
        score = np.zeros(chroma.shape, dtype=np.float32)
        for plane in planes:
            inner = np.asarray(plane.filter(ImageFilter.GaussianBlur(radius * 0.43)), dtype=np.float32)
            outer = np.asarray(plane.filter(ImageFilter.GaussianBlur(radius * 0.92)), dtype=np.float32)
            score += np.abs(inner - outer)
        y, x = peaks(score, max(2, radius // 3))
        strengths = score[y, x]
        keep = np.argsort(-strengths, kind='stable')[:560]
        result.append(np.column_stack((x[keep], y[keep], np.full(len(keep), radius), strengths[keep])))
    return np.concatenate(result)


def to_boxes(candidates):
    x, y, radius, _ = candidates.T
    return np.column_stack((x - radius, y - radius, x + radius, y + radius))


def features(image, candidates):
    rgb = np.asarray(image, dtype=np.float32) / 255
    height, width, _ = rgb.shape
    integrals = np.pad(rgb, ((1, 0), (1, 0), (0, 0))).cumsum(axis=0, dtype=np.float64).cumsum(axis=1)
    squared = np.pad(rgb ** 2, ((1, 0), (1, 0), (0, 0))).cumsum(axis=0, dtype=np.float64).cumsum(axis=1)
    x, y, radius, response = candidates.T

    def average(table, scale, dx=0, dy=0):
        xx, yy = x + radius * dx, y + radius * dy
        left = np.clip(np.floor(xx - radius * scale).astype(int), 0, width - 1)
        right = np.clip(np.ceil(xx + radius * scale).astype(int), left + 1, width)
        top = np.clip(np.floor(yy - radius * scale).astype(int), 0, height - 1)
        bottom = np.clip(np.ceil(yy + radius * scale).astype(int), top + 1, height)
        return (table[bottom, right] - table[top, right] - table[bottom, left] + table[top, left]) / (
            ((right - left) * (bottom - top))[:, None])

    center = average(integrals, 0.45)
    body = average(integrals, 0.80)
    region = average(integrals, 1.38)
    variation = np.sqrt(np.maximum(0, average(squared, 0.8) - body ** 2))
    red, green, blue = center.T
    color = np.column_stack((center, body, red - green, blue - green, np.max(center, axis=1) - np.min(center, axis=1)))
    edges = [average(integrals, 0.42, dx, dy) - center for dx, dy in ((0.62, 0), (-0.62, 0), (0, 0.62), (0, -0.62))]
    return np.column_stack((color, center - region, variation, *edges, np.log(radius), response))


def iou(boxes, targets):
    corner = np.maximum(boxes[:, None, :2], targets[None, :, :2])
    end = np.minimum(boxes[:, None, 2:], targets[None, :, 2:])
    intersection = np.prod(np.maximum(0, end - corner), axis=2)
    area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    truth_area = np.prod(targets[:, 2:] - targets[:, :2], axis=1)
    return intersection / np.maximum(1e-12, area[:, None] + truth_area[None, :] - intersection)


def fit(items, full=True):
    x, y = zip(*items)
    x = np.concatenate(x)
    x = x if full else x[:, :9]
    y = np.concatenate(y)
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-6)
    x = np.column_stack((np.ones(len(x)), np.clip((x - mean) / scale, -10, 10)))
    target = np.eye(3)[y]
    weights = np.zeros((x.shape[1], 3))
    momentum = np.zeros_like(weights)
    squares = np.zeros_like(weights)
    for step in range(1, 121):
        values = x @ weights
        probabilities = softmax(values)
        grad = x.T @ (probabilities - target) / len(x) + 0.006 * weights
        momentum = 0.9 * momentum + 0.1 * grad
        squares = 0.99 * squares + 0.01 * grad ** 2
        weights -= 0.035 * (momentum / (1 - 0.9 ** step)) / (np.sqrt(squares / (1 - 0.99 ** step)) + 1e-8)
    return mean, scale, weights


def softmax(values):
    values = np.exp(values - np.max(values, axis=1, keepdims=True))
    return values / np.sum(values, axis=1, keepdims=True)


def infer(model, x):
    mean, scale, weights = model
    x = np.column_stack((np.ones(len(x)), np.clip((x[:, :len(mean)] - mean) / scale, -10, 10)))
    return softmax(x @ weights)
