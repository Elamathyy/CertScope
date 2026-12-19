"""Local document extraction, genuine-only scoring, and evaluation."""

import base64
from collections import Counter
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import random
import re
import subprocess
import warnings
import zipfile

import numpy as np
from PIL import Image, ImageOps
import pypdfium2 as pdfium
from pypdf import PdfReader


MAX_FILE = 20 * 1024 * 1024
MAX_ARCHIVE = 150 * 1024 * 1024
GRID = (6, 8)
Image.MAX_IMAGE_PIXELS = 30_000_000
warnings.simplefilter('error', Image.DecompressionBombWarning)
TERMS = {
    'Tamil Nadu': r'\btamil\s*nadu\b', 'Community Certificate': r'\bcommunity\s+certificat\w*\b',
    'Certificate number': r'\b(?:certificate\s*(?:no|number)|cert\s*no)\b',
    'Permanent address': r'\b(?:permanent\s+)?address\b', 'Taluk': r'\btaluk\b',
    'District': r'\bdistrict\b', 'Revenue authority': r'\b(?:tahsildar|tah[as]+ildar|revenue)\b',
    'Official verification': r'\b(?:tnedistrict|verify\s+certificate|esevai|e-sevai)\b',
    'Signature': r'\b(?:digitally\s+signed|signature|signed\s+by)\b',
    'Government': r'\bgovernment\b', 'Certified that': r'\bcertif(?:ied|y)\s+that\b',
    'Date': r'\b(?:date|dated)\b',
}
REFERENCES = (
    {'id': 'government', 'title': 'Tamil Nadu e-Governance services',
     'url': 'https://madurai.nic.in/e-governance/', 'match': ['Tamil Nadu', 'Government', 'Revenue authority'],
     'detail': 'The district lists the official e-governance services and a link for checking certificate genuineness.'},
    {'id': 'verification', 'title': 'Tamil Nadu e-District certificate verification',
     'url': 'https://tnedistrict.tn.gov.in/mislogin/VerifyCerti.xhtml',
     'match': ['Certificate number', 'Official verification', 'Community Certificate'],
     'detail': 'The official verification page requests a certificate number and mobile number.'},
)
FEATURES = ('vision', 'layout', 'text', 'authentication', 'reference')
WEIGHTS = np.array([.28, .28, .24, .12, .08], dtype=np.float64)


def normalized(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


def archive_files(source, limit=500):
    with zipfile.ZipFile(source) as archive:
        members = [item for item in archive.infolist() if not item.is_dir()]
        if len(members) > limit or sum(entry.file_size for entry in members) > MAX_ARCHIVE:
            raise ValueError(f'The archive must contain at most {limit} files and expand to at most 150 MB.')
        for entry in members:
            suffix = PurePosixPath(entry.filename).suffix.lower()
            if suffix not in {'.pdf', '.jpg', '.jpeg', '.png', '.webp'} or entry.file_size > MAX_FILE:
                yield None, None
            else:
                yield entry.filename, archive.read(entry)


def render_pages(data):
    if len(data) > MAX_FILE:
        raise ValueError('Choose a file up to 20 MB.')
    if data.startswith(b'%PDF'):
        signed = False
        try:
            reader = PdfReader(io.BytesIO(data))
            signed = any(item.get('/FT') == '/Sig' and bool(item.get('/V'))
                         for item in (reader.get_fields() or {}).values())
        except (ValueError, KeyError, TypeError, OSError, RuntimeError):
            pass
        with pdfium.PdfDocument(data) as pdf:
            if not 1 <= len(pdf) <= 12:
                raise ValueError('Choose a PDF with 1 to 12 pages.')
            for number in range(len(pdf)):
                page = pdf[number]
                try:
                    width, height = page.get_size()
                    if min(width, height) < 1:
                        raise ValueError('The PDF page size is invalid.')
                    bitmap = page.render(scale=min(2.4, 1450 / max(width, height)))
                    try:
                        image = bitmap.to_pil().convert('RGB')
                    finally:
                        bitmap.close()
                finally:
                    page.close()
                yield image, signed, number + 1
        return
    with Image.open(io.BytesIO(data)) as original:
        if original.format not in {'JPEG', 'PNG', 'WEBP'}:
            raise ValueError('Choose a PDF, JPG, PNG, or WebP file.')
        image = ImageOps.exif_transpose(original).convert('RGBA')
        backdrop = Image.new('RGBA', image.size, 'white')
        backdrop.alpha_composite(image)
        image = backdrop.convert('RGB')
        image.thumbnail((1450, 1450))
        yield image, False, 1


def find_labels(lines, width, height):
    labels = {}
    text = ' '.join(line[1] for line in lines)
    for name, pattern in TERMS.items():
        for points, line, confidence in lines:
            if re.search(pattern, line, re.I):
                x, y = np.asarray(points, dtype=float).mean(axis=0)
                labels[name] = (x / width, y / height, float(confidence))
                break
        if name not in labels and re.search(pattern, text, re.I):
            labels[name] = (0.5, 0.12, 0.6)
    return labels, text


def is_community(labels, text):
    if 'Community Certificate' in labels:
        return True
    return bool(re.search(r'\b(?:communi\w*|commumty)\b.{0,48}\bcertif\w*', text, re.I)
                or re.search(r'சாதி\s*சான்றிதழ்|சமூகச்?\s*சான்றிதழ்', text))


def regional_features(image):
    gray = ImageOps.autocontrast(image.convert('L'), cutoff=1).resize((360, 480))
    pixels = np.asarray(gray, dtype=np.float32) / 255
    edge_x = np.abs(np.diff(pixels, axis=1, prepend=pixels[:, :1]))
    edge_y = np.abs(np.diff(pixels, axis=0, prepend=pixels[:1, :]))
    def pool(values):
        return values.reshape(GRID[1], 60, GRID[0], 60).mean(axis=(1, 3))
    return np.stack((pool(1 - pixels), pool(pixels < .66), pool(edge_x + edge_y)), axis=-1)


def thumbnail(image):
    preview = image.copy()
    preview.thumbnail((840, 1000))
    buffer = io.BytesIO()
    preview.save(buffer, 'JPEG', quality=84)
    return 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')


@dataclass
class Sample:
    identifier: str
    identity: str
    fingerprint: np.ndarray
    vision: np.ndarray
    region: np.ndarray
    labels: dict
    counts: np.ndarray
    auth: np.ndarray
    reference: np.ndarray
    community: bool
    ocr_lines: int
    page: int
    ratio: float
    preview: str = ''


class Extractor:
    def __init__(self, model_path):
        import onnxruntime as ort
        import zxingcpp

        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self.model = ort.InferenceSession(str(model_path), options, providers=['CPUExecutionProvider'])
        self.input = self.model.get_inputs()[0].name
        self.ocr_process = subprocess.Popen(
            ['powershell.exe', '-NoLogo', '-NoProfile', '-NonInteractive', '-File', str(Path(__file__).with_name('ocr.ps1'))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding='utf-8',
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if self.ocr_process.stdout.readline().strip() != '{"ready":true}':
            raise RuntimeError('Windows OCR could not start. Check the installed Windows OCR languages.')
        self.zxing = zxingcpp

    def recognize(self, image):
        buffer = io.BytesIO()
        image.save(buffer, 'PNG')
        self.ocr_process.stdin.write(base64.b64encode(buffer.getvalue()).decode('ascii') + '\n')
        self.ocr_process.stdin.flush()
        payload = self.ocr_process.stdout.readline()
        if not payload:
            raise RuntimeError('The local OCR process stopped unexpectedly.')
        result = json.loads(payload)
        if 'error' in result:
            raise RuntimeError('Windows OCR could not read this image.')
        return result['rows']

    def extract(self, data, preview=False, allow_unrecognized=False):
        identity = hashlib.sha256(data).hexdigest()
        samples = []
        for image, signed, page in render_pages(data):
            width, height = image.size
            rgb = np.asarray(image)
            lines = self.recognize(image)
            labels, text = find_labels(lines or [], width, height)
            community = is_community(labels, text)
            if not community and not allow_unrecognized:
                continue
            codes = self.zxing.read_barcodes(rgb, formats=self.zxing.BarcodeFormat.QRCode)
            qr = bool(codes)
            # A digest can group copies without retaining the identifier or QR contents.
            number = re.search(r'\b(?:tn[-\s]?)?5\d{8,16}\b', text, re.I)
            identifiers = [item.text for item in codes if item.text]
            dedup = number.group(0).upper().replace(' ', '').replace('-', '') if number else (identifiers[0] if identifiers else '')
            if dedup:
                dedup = hashlib.sha256(dedup.encode()).hexdigest()
            small = np.asarray(image.convert('L').resize((17, 16)), dtype=float)
            fingerprint = (small[:, 1:] > small[:, :-1]).ravel()
            visual_input = np.asarray(image.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32)
            visual_input = (visual_input.transpose(2, 0, 1)[None] / 127.5 - 1).copy()
            vision = self.model.run(None, {self.input: visual_input})[0].reshape(-1)
            if len(vision) != 768:
                raise RuntimeError('The installed ViT must output one 768-dimensional embedding per page.')
            ref = np.array([len(set(entry['match']) & labels.keys()) / len(entry['match']) for entry in REFERENCES])
            count_x = np.zeros(GRID[0], dtype=float)
            count_y = np.zeros(GRID[1], dtype=float)
            for points, _, _ in lines or []:
                x, y = np.asarray(points, dtype=float).mean(axis=0)
                count_x[min(GRID[0] - 1, max(0, int(x / width * GRID[0])))] += 1
                count_y[min(GRID[1] - 1, max(0, int(y / height * GRID[1])))] += 1
            line_count = len(lines or [])
            counts = np.concatenate((count_x, count_y)) / max(1, line_count)
            samples.append(Sample(
                f'{identity[:12]}-{page}', dedup, fingerprint, normalized(vision), regional_features(image),
                labels, counts, np.array([qr, signed, 'Signature' in labels], float), ref,
                community, line_count, page, width / height, thumbnail(image) if preview else '',
            ))
        return samples


def group_samples(samples):
    parents = list(range(len(samples)))

    def root(index):
        while parents[index] != index:
            index = parents[index]
        return index

    for index, sample in enumerate(samples):
        for previous, other in enumerate(samples[:index]):
            same_id = sample.identity and sample.identity == other.identity
            same_visual = (abs(sample.ratio - other.ratio) < .05 and
                           np.count_nonzero(sample.fingerprint != other.fingerprint) <= 7)
            same_file = sample.identifier.split('-')[0] == other.identifier.split('-')[0]
            if same_id or same_file or same_visual:
                parents[root(index)] = root(previous)
    groups = {}
    for index, sample in enumerate(samples):
        groups.setdefault(root(index), []).append(sample)
    return list(groups.values())


class ReferenceModel:
    def __init__(self, training, calibration):
        self.training = training
        self.calibration = calibration
        self.vision_center = normalized(np.mean([item.vision for item in training], axis=0))
        fields = np.array([[float(term in item.labels) for term in TERMS] for item in training])
        self.frequency = dict(zip(TERMS, fields.mean(axis=0)))
        self.positions = {term: np.median([item.labels[term][:2] for item in training if term in item.labels], axis=0)
                          for term in TERMS if self.frequency[term] >= .5}
        self.regions = np.median([item.region for item in training], axis=0)
        self.region_scale = np.maximum(np.median([np.abs(item.region - self.regions) for item in training], axis=0), .035)
        self.layout_center = np.median([item.counts for item in training], axis=0)
        self.ratio = np.median([item.ratio for item in training])
        self.auth_expected = np.mean([item.auth for item in training], axis=0)
        self.ref_expected = np.mean([item.reference for item in training], axis=0)
        raw = np.array([self.raw(item)[0] for item in calibration])
        self.scales = np.maximum(np.quantile(raw, .75, axis=0), np.array([.02, .13, .12, .18, .15]))
        self.variants = {'full': WEIGHTS, 'vision_only': [1, 0, 0, 0, 0], 'ocr_only': [0, 0, 1, 0, 0],
                         'without_authentication': [*WEIGHTS[:3], 0, WEIGHTS[4]],
                         'without_reference': [*WEIGHTS[:4], 0]}
        self.variants = {name: np.asarray(weights) / sum(weights) for name, weights in self.variants.items()}
        self.thresholds = {name: max(.05, float(np.quantile((raw / self.scales) @ weights, .95, method='higher')))
                           for name, weights in self.variants.items()}

    def raw(self, sample):
        vision = max(0., 1 - float(sample.vision @ self.vision_center))
        regions = np.minimum(np.abs(sample.region - self.regions) / self.region_scale, 12).mean(axis=-1)
        outline = float(np.sort(regions, axis=None)[-8:].mean() / 5)
        layout = .64 * outline + .29 * np.abs(sample.counts - self.layout_center).sum() + .07 * abs(sample.ratio - self.ratio)
        expected = [term for term, frequency in self.frequency.items() if frequency >= .55]
        missing = [term for term in expected if term not in sample.labels]
        displacement = [float(np.linalg.norm(np.asarray(sample.labels[term][:2]) - self.positions[term]))
                        for term in expected if term in sample.labels]
        text = .65 * len(missing) / max(1, len(expected)) + .35 * min(1., 4 * sum(displacement) / max(1, len(displacement)))
        auth = float(np.mean(np.maximum(self.auth_expected - sample.auth, 0)))
        reference = float(np.mean(np.maximum(self.ref_expected - sample.reference, 0)))
        return np.array([vision, layout, text, auth, reference]), regions, missing

    def score(self, sample, variant='full'):
        return float((self.raw(sample)[0] / self.scales) @ self.variants[variant])

    def report(self, sample):
        distances, deviations, missing = self.raw(sample)
        scores = distances / self.scales
        total = float(scores @ WEIGHTS)
        boundary = self.thresholds['full']
        regions = []
        for index in np.argsort(deviations.ravel())[::-1][:4]:
            y, x = divmod(int(index), GRID[0])
            strength = float(deviations[y, x])
            regions.append({'x': x / GRID[0], 'y': y / GRID[1], 'w': 1 / GRID[0], 'h': 1 / GRID[1],
                            'strength': round(strength, 2), 'label': f'Row {y + 1}, column {x + 1}'})
        references = sorted((dict(entry, matches=round(float(sample.reference[i]), 2))
                             for i, entry in enumerate(REFERENCES)), key=lambda entry: entry['matches'], reverse=True)
        outcome = 'review' if total > boundary else 'typical'
        if not sample.community or sample.ocr_lines < 4:
            outcome = 'unscorable'
        explanations = {'typical': 'The measured signals are within the range of the local reference set.',
                        'review': 'The measured signals differ from the local reference set. Review the highlighted areas and use official verification.',
                        'unscorable': 'This page could not be identified and read confidently as a Community Certificate.'}
        return {'page': sample.page, 'outcome': outcome, 'score': round(total, 3), 'threshold': round(boundary, 3),
                'explanation': explanations[outcome], 'preview': sample.preview, 'regions': regions,
                'missing': missing, 'ocr_lines': sample.ocr_lines,
                'features': {name: round(float(score), 3) for name, score in zip(FEATURES, scores)},
                'qr': bool(sample.auth[0]), 'signature_field': bool(sample.auth[1]),
                'signature_text': bool(sample.auth[2]), 'references': references}


def train(extractor, source, progress):
    inventory = list(archive_files(source))
    counts = Counter(files=len(inventory))
    samples = []
    for index, (_, data) in enumerate(inventory):
        progress(index + 1, len(inventory))
        if data is None:
            counts['unsupported'] += 1
            continue
        try:
            pages = extractor.extract(data)
        except (ValueError, RuntimeError, OSError, SyntaxError, AssertionError) as exc:
            if '768-dimensional' in str(exc):
                raise
            counts['unreadable'] += 1
            continue
        if not pages:
            counts['unrecognized'] += 1
        else:
            counts['candidate_files'] += 1
            samples.extend(pages)
    counts['candidate_pages'] = len(samples)
    groups = group_samples(samples)
    counts['groups'] = len(groups)
    if len(groups) < 6:
        raise ValueError(f'Only {len(groups)} distinct Community Certificate groups were recognized. At least six are needed for a pilot split.')
    groups.sort(key=lambda group: min(item.identifier for item in group))
    random.Random(417).shuffle(groups)
    held_size = max(1, len(groups) // 5)
    train_groups = groups[2 * held_size:]
    training = [group[0] for group in train_groups]
    calibration = [group[0] for group in groups[:held_size]]
    held = [group[0] for group in groups[held_size:2 * held_size]]
    model = ReferenceModel(training, calibration)
    counts.update(training=len(training), calibration=len(calibration), held_out=len(held))
    flagged = sum(model.score(item) > model.thresholds['full'] for item in held)
    seen = set(item.identifier for item in samples)
    return model, dict(counts), {'held_out': len(held), 'flagged': int(flagged)}, seen, samples


def measure(model, examples):
    rows = []
    for name, threshold in model.thresholds.items():
        scores = [(label, model.score(sample, name)) for label, sample in examples]
        tp = sum(label == 'altered' and score > threshold for label, score in scores)
        fp = sum(label == 'genuine' and score > threshold for label, score in scores)
        fn = sum(label == 'altered' and score <= threshold for label, score in scores)
        tn = sum(label == 'genuine' and score <= threshold for label, score in scores)
        positive = [score for label, score in scores if label == 'altered']
        negative = [score for label, score in scores if label == 'genuine']
        auc = (sum((p > n) + .5 * (p == n) for p in positive for n in negative) /
               (len(positive) * len(negative))) if positive and negative else None
        def fraction(num, den):
            return round(num / den, 4) if den else None
        rows.append({'model': name, 'threshold': round(threshold, 3), 'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
                     'accuracy': fraction(tp + tn, len(scores)), 'precision': fraction(tp, tp + fp),
                     'recall': fraction(tp, tp + fn), 'f1': fraction(2 * tp, 2 * tp + fp + fn),
                     'false_positive_rate': fraction(fp, fp + tn), 'auc': round(float(auc), 4) if auc is not None else None})
    return rows
