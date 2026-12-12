import io
import tempfile
import unittest
from pathlib import Path
from urllib.parse import quote

from .visualizer import make_handler


class DownloadTests(unittest.TestCase):
    def request(self, root, value):
        raw = f"GET /api/download?file={quote(value, safe='')} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n".encode()
        class Socket:
            response = bytearray()
            def makefile(self, *args):
                return io.BytesIO(raw)
            def sendall(self, data):
                self.response.extend(data)
        socket = Socket()
        make_handler(root)(socket, ("127.0.0.1", 1234), None)
        head, _, body = bytes(socket.response).partition(b"\r\n\r\n")
        lines = head.decode().split("\r\n")
        return int(lines[0].split()[1]), dict(line.split(": ", 1) for line in lines[1:]), body

    def test_selected_file_download_preserves_bytes_and_unicode_filename(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selected = root / 'раунд 50.jsonl'
            content = b'{"turnNo":1}\n' * 20000
            selected.write_bytes(content)
            (root / 'other.jsonl').write_text('other')
            status, headers, body = self.request(root, str(selected))
            self.assertEqual(status, 200)
            self.assertEqual(body, content)
            self.assertEqual(int(headers['Content-Length']), len(content))
            self.assertIn(quote(selected.name), headers['Content-Disposition'])
            self.assertTrue(headers['Content-Disposition'].startswith('attachment;'))

    def test_download_rejects_outside_files_and_symlinks_and_requires_jsonl(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'logs';root.mkdir()
            outside = Path(directory) / 'secret.jsonl';outside.write_text('secret')
            (root / 'link.jsonl').symlink_to(outside)
            (root / 'runtime.log').write_text('runtime')
            for path in (outside, root / 'link.jsonl', root / 'runtime.log', root):
                self.assertEqual(self.request(root, str(path))[0], 403)
            self.assertEqual(self.request(root, str(root / 'missing.jsonl'))[0], 404)
            self.assertEqual(self.request(root, '')[0], 400)
