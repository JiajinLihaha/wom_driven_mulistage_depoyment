"""Previous control writer, retained only to reproduce its Windows path failure.

This standard-library fixture is independent of historical experiment outputs.
The write_json function is copied exactly from the original failed worker.
"""
import json
import os
from pathlib import Path
import time
import uuid


def write_json(path, value):
    path = Path(path)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    temp = path.with_name(f'{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    temp.write_text(text, encoding='utf-8')
    deadline = time.monotonic() + 5.0
    delay = 0.05
    while True:
        try:
            os.replace(temp, path)
            return
        except OSError as error:
            # Windows readers/antivirus may briefly deny an atomic replacement.
            # Keep the old target intact; never fall back to an in-place write.
            remaining = deadline - time.monotonic()
            if getattr(error, 'winerror', None) not in (5, 32, 33) or remaining <= 0:
                error.add_note(f'Atomic JSON replacement failed; staged JSON retained at: {temp}')
                raise
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, 0.5)
