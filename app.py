"""Launch the local CertScope app. Documents are processed in memory."""

import argparse
import io
import json
from pathlib import Path
import re
import socket
import sys
from threading import Lock, Thread, Timer
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
from urllib.request import urlopen
import webbrowser

HERE = Path(__file__).resolve().parent
LOCAL_LIBRARIES = HERE / 'resources' / 'lib'
if LOCAL_LIBRARIES.is_dir():
    sys.path.append(str(LOCAL_LIBRARIES))

from engine import Extractor, MAX_ARCHIVE, MAX_FILE, archive_files, group_samples, measure, train


import os
DEFAULT_ARCHIVE = Path(os.environ['CERTSCOPE_ARCHIVE']) if os.environ.get('CERTSCOPE_ARCHIVE') else None
ASSETS = {'/': ('index.html', 'text/html'), '/style.css': ('style.css', 'text/css'), '/ui.js': ('ui.js', 'text/javascript')}


class Application:
    def __init__(self, model_path):
        self.model_path = model_path
        self.extractor = self.model = None
        self.model_lock = Lock()
        self.inference_lock = Lock()
        self.status = {'phase': 'waiting', 'current': 0, 'total': 0, 'counts': {}, 'pilot': {}}
        self.seen = set()
        self.references = ()

    def start_training(self, source):
        with self.model_lock:
            if self.status['phase'] == 'training':
                raise ValueError('Reference preparation is already running.')
            self.status = {**self.status, 'phase': 'training', 'current': 0, 'total': 0, 'error': ''}
        Thread(target=self._train, args=(source,), daemon=True).start()

    def _train(self, source):
        start = time.perf_counter()
        try:
            with self.inference_lock:
                if self.extractor is None:
                    self.extractor = Extractor(self.model_path)
                def progress(current, total):
                    with self.model_lock:
                        self.status.update(current=current, total=total)
                model, counts, pilot, seen, references = train(self.extractor, source, progress)
                with self.model_lock:
                    self.model, self.seen, self.references = model, seen, references
                    self.status = {'phase': 'ready', 'current': counts['files'], 'total': counts['files'],
                                   'counts': counts, 'pilot': pilot, 'seconds': round(time.perf_counter() - start, 1)}
        except Exception as exc:
            detail = str(exc) if isinstance(exc, ValueError) else f'Could not prepare references ({type(exc).__name__}). See the local console.'
            print(f'Training error: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
            with self.model_lock:
                self.status = {**self.status, 'phase': 'error', 'error': detail}

    def ready_model(self):
        with self.model_lock:
            if self.status['phase'] != 'ready':
                raise ValueError('Wait for the genuine reference set to finish preparing.')
            return self.model, self.seen, self.references

    def check(self, data):
        with self.inference_lock:
            model, seen, _ = self.ready_model()
            start = time.perf_counter()
            pages = self.extractor.extract(data, preview=True, allow_unrecognized=True)
            reports = [model.report(sample) for sample in pages]
        return {'pages': reports, 'seconds': round(time.perf_counter() - start, 2),
                'included_in_reference_archive': any(item.identifier in seen for item in pages),
                'outcome': next((label for label in ('review', 'unscorable', 'typical') if any(item['outcome'] == label for item in reports)), 'unscorable')}

    def evaluate(self, data):
        outer = []
        dropped = {'unlabeled': 0, 'unreadable_or_unrecognized': 0, 'reference_overlap': 0,
                   'duplicate': 0, 'conflicting_labels': 0}
        with self.inference_lock:
            model, _, references = self.ready_model()
            start = time.perf_counter()
            for file, payload in archive_files(io.BytesIO(data), limit=200):
                if payload is None or not (match := re.match(r'^(genuine|altered)[/\\]', file, re.I)):
                    dropped['unlabeled'] += 1
                    continue
                try:
                    pages = self.extractor.extract(payload, allow_unrecognized=True)
                except (ValueError, OSError, RuntimeError, SyntaxError, AssertionError):
                    pages = []
                if not pages:
                    dropped['unreadable_or_unrecognized'] += 1
                    continue
                label = match.group(1).lower()
                # Score one readable Community Certificate page per document.
                readable = [item for item in pages if item.community and item.ocr_lines >= 4]
                if readable:
                    outer.append((label, max(readable, key=model.score)))
                else:
                    dropped['unreadable_or_unrecognized'] += 1
            unique, labels, documents = [], {}, {}
            for label, sample in outer:
                labels.setdefault(sample.identifier, []).append(label)
                documents[sample.identifier] = sample
            outcomes = {}
            for identifier, values in labels.items():
                if len(set(values)) > 1:
                    dropped['conflicting_labels'] += len(values)
                else:
                    outcomes[identifier] = values[0]
                    dropped['duplicate'] += len(values) - 1
            reference_ids = {item.identifier for item in references}
            new_ids = set(outcomes) - reference_ids
            groups = group_samples([*references, *[documents[key] for key in sorted(new_ids)]])
            for group in groups:
                candidates = {sample.identifier: sample for sample in group if sample.identifier in new_ids}
                if not candidates:
                    continue
                if any(sample.identifier in reference_ids for sample in group):
                    dropped['reference_overlap'] += len(candidates)
                    continue
                for label in ('genuine', 'altered'):
                    matching = [sample for key, sample in candidates.items() if outcomes[key] == label]
                    if matching:
                        unique.append((label, matching[0]))
                        dropped['duplicate'] += len(matching) - 1
            dropped['reference_overlap'] += len(outcomes.keys() & reference_ids)
            if not unique:
                raise ValueError('No independent labeled files were usable. Use genuine/ and altered/ folders containing held-out Community Certificates.')
            results = measure(model, unique)
        return {'models': results, 'genuine': sum(label == 'genuine' for label, _ in unique),
                'altered': sum(label == 'altered' for label, _ in unique), 'excluded': dropped,
                'seconds': round(time.perf_counter() - start, 2)}


class Request(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def allowed_host(self):
        return self.headers.get('Host', '').lower() in {f'localhost:{self.server.server_port}', f'127.0.0.1:{self.server.server_port}'}

    def send_content(self, data, content_type, status=200):
        self.send_response(status)
        self.send_header('Content-Type', content_type + '; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
        self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_json(self, payload, status=200):
        self.send_content(json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf8'), 'application/json', status)

    def do_GET(self):
        if not self.allowed_host():
            self.send_json({'error': 'Use the local application address.'}, 403)
            return
        path = urlsplit(self.path).path
        if path == '/api/status':
            with self.server.app.model_lock:
                self.send_json(self.server.app.status.copy())
        elif path in ASSETS:
            name, kind = ASSETS[path]
            self.send_content((HERE / name).read_bytes(), kind)
        else:
            self.send_json({'error': 'Page not found.'}, 404)

    def do_POST(self):
        path = urlsplit(self.path).path
        if not self.allowed_host() or self.headers.get('Origin') != f'http://{self.headers.get("Host")}' or self.headers.get('X-CertScope') != 'local':
            self.send_json({'error': 'Open the app at its local address.'}, 403)
            return
        if path not in {'/api/check', '/api/references', '/api/evaluate'}:
            self.send_json({'error': 'Page not found.'}, 404)
            return
        try:
            limit = MAX_FILE if path == '/api/check' else MAX_ARCHIVE
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= limit:
                raise ValueError(f'Choose a nonempty file up to {limit // (1024 ** 2)} MB.')
            self.connection.settimeout(90)
            blob = self.rfile.read(size)
            if len(blob) != size:
                raise ValueError('The upload was interrupted.')
            if path == '/api/references':
                self.server.app.start_training(io.BytesIO(blob))
                self.send_json({'phase': 'training'}, HTTPStatus.ACCEPTED)
            else:
                operation = self.server.app.check if path == '/api/check' else self.server.app.evaluate
                self.send_json(operation(blob))
        except (ValueError, OSError, SyntaxError, RuntimeError) as exc:
            message = str(exc) if isinstance(exc, ValueError) else 'The file could not be read. Check that it opens normally and try again.'
            self.send_json({'error': message}, 400)
        except Exception as exc:
            print(f'Processing error: {type(exc).__name__}', file=sys.stderr, flush=True)
            self.send_json({'error': 'Local processing failed. Open the launcher console for details.'}, 500)


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument('--model', type=Path, default=HERE / 'resources' / 'vit-features.onnx')
    parser.add_argument('--port', type=int, default=8767)
    parser.add_argument('--no-browser', action='store_true')
    opts = parser.parse_args()
    if opts.model == HERE / 'resources' / 'vit-features.onnx' and not opts.model.is_file():
        from prepare_model import ensure_model
        ensure_model()
    app = Application(opts.model)
    try:
        server = LocalServer(('127.0.0.1', opts.port), Request)
    except OSError as startup_error:
        url = f'http://127.0.0.1:{opts.port}/'
        try:
            with urlopen(url, timeout=2) as response:
                active_app = b'<title>CertScope | Certificate Screening</title>' in response.read(12_000)
        except OSError:
            active_app = False
        if not active_app:
            raise startup_error
        print(f'CertScope is already running locally at {url}.')
        if not opts.no_browser:
            webbrowser.open(url)
        return
    with server:
        server.app = app
        url = f'http://127.0.0.1:{server.server_port}/'
        print(f'CertScope is running locally at {url}. Press Ctrl+C to stop.', flush=True)
        if opts.archive and opts.archive.is_file():
            app.start_training(opts.archive)
        if not opts.no_browser:
            Timer(.2, webbrowser.open, args=(url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print('\nCertScope stopped.')


if __name__ == '__main__':
    main()

