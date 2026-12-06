"""Durable supervisor for the authorized 30-minute wing search."""
import json,os,subprocess,sys
from pathlib import Path
from datetime import datetime,timezone
out=Path(__file__).resolve().parent
job=json.loads((out/'job.json').read_text())
job.update(phase='running',supervisor_pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat())
with (out/'run.log').open('a') as log:
    process=subprocess.Popen(job['command'],cwd=job['cwd'],env={**os.environ,'MPLBACKEND':'Agg','MPLCONFIGDIR':'/private/tmp/pedalplane-mpl'},stdout=log,stderr=subprocess.STDOUT)
    job['solver_pid']=process.pid
    (out/'job.json').write_text(json.dumps(job,indent=2)+'\n')
    code=process.wait()
job.update(phase='completed' if code==0 else 'failed',exit_code=code,finished_utc=datetime.now(timezone.utc).isoformat())
(out/'job.json').write_text(json.dumps(job,indent=2)+'\n')
