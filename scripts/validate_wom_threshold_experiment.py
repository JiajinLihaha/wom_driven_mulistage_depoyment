"""Capture finite regression acceptance before an expensive threshold batch."""
from __future__ import annotations
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid

ROOT=Path(__file__).resolve().parents[1]


def main():
    directory=ROOT/'standard_experiment/wom_threshold_experiment'/('validation_'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:4])
    directory.mkdir(parents=True,exist_ok=False)
    command=[sys.executable,'-B','-m','unittest','discover','-s','tests','-v']
    env=os.environ.copy();env.update(PYTHONIOENCODING='utf-8',PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1')
    with (directory/'full_regression.log').open('x',encoding='utf-8') as log:
        run=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1200)
    text=(directory/'full_regression.log').read_text('utf-8')
    counts=re.findall(r'Ran (\d+) tests? in ([\d.]+)s',text)
    files=['run_wom_threshold_experiment.py','scripts/analyze_wom_threshold_experiment.py',
           'scripts/monitor_wom_threshold_experiment.py','tests/test_wom_threshold_experiment.py','tests/test_wom_threshold_micro.py']
    receipt={'passed':run.returncode==0 and re.search(r'(?m)^OK\s*$',text) is not None, 'returncode':run.returncode,
             'command':command,'test_count':int(counts[-1][0]) if counts else None,
             'elapsed_seconds':float(counts[-1][1]) if counts else None,
             'skip_mentions':len(re.findall(r'\.\.\. skipped',text)),
             'source_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files},
             'scientific_full_training_started':False,'at_utc':dt.datetime.now(dt.timezone.utc).isoformat()}
    (directory/'validation_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'directory':str(directory),**receipt},ensure_ascii=False))
    return run.returncode


if __name__=='__main__':raise SystemExit(main())
