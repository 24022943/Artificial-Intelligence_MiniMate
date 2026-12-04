"""Request telemetry, dual-sink persistence and reproducible latency reports."""
import csv
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter
from contextlib import contextmanager

METRICS = ('asr_ms','classifier_ms','dispatch_ms','persistence_ms','tts_ms','total_ms')
FIELDS = ('request_id','created_at','source','input_text','input_audio','predicted_intent',
          'confidence','intent','route','routing_reason','action','device_state','session_state',
          'status','error_stage','error_code','error_message',*METRICS,'playback_ms','recording_ms')

@contextmanager
def measure(timings, key):
    started = perf_counter()
    try:
        yield
    finally:
        timings[key] = (perf_counter()-started)*1000

def make_record(*, request_id, created_at, source, text, response=None, timings=None,
                error=None, trace=None, input_audio=None, session_state=None):
    response, timings, trace = response or {}, timings or {}, trace or {}
    record = dict.fromkeys(FIELDS)
    record.update(request_id=request_id,created_at=created_at,source=source,
                  input_text=text,input_audio=input_audio,status='error' if error else 'ok')
    for key in ('predicted_intent','confidence','intent','route','routing_reason','action','device_state','session_state'):
        record[key] = response.get(key,trace.get(key))
    record['session_state'] = record['session_state'] or session_state
    if error:
        record.update(error_stage=error.get('stage'),error_code=error.get('code'),error_message=error.get('message'))
        record['device_state'] = 'clarification' if error.get('code') in ('no_speech','empty_text') else 'error'
    for name in METRICS+('playback_ms','recording_ms'):
        value = timings.get(name)
        record[name] = round(value,3) if value is not None else None
    record['response_json'] = json.dumps(response,ensure_ascii=False)
    return record

class Telemetry:
    def __init__(self, store=None, jsonl_path=None):
        self.store = store
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None

    def record(self, record):
        """Try both sinks even if one fails; return failures without rerunning a task."""
        failures = []
        if self.store:
            try:
                self.store.save_telemetry(record)
            except Exception as error:
                failures.append({'sink':'sqlite','message':str(error)})
        if self.jsonl_path:
            try:
                self.jsonl_path.parent.mkdir(parents=True,exist_ok=True)
                with self.jsonl_path.open('a',encoding='utf-8') as handle:
                    handle.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
            except Exception as error:
                failures.append({'sink':'jsonl','message':str(error)})
        return failures

def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]

def export_csv(records, path):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    # BOM lets Excel on Windows read Vietnamese without guessing the code page.
    with path.open('w',encoding='utf-8-sig',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=FIELDS,extrasaction='ignore')
        writer.writeheader()
        for record in records:
            row = {key:record.get(key) for key in FIELDS}
            # Avoid treating user input as an Excel formula on opening the report.
            for key,value in row.items():
                if isinstance(value,str) and value.lstrip().startswith(('=','+','-','@')):
                    row[key] = "'"+value
            writer.writerow(row)
    return path

def latency_statistics(records, *, include_errors=False, source=None, route=None):
    """P95 uses nearest rank (ceil(.95*N)), no NumPy dependency."""
    selected = [r for r in records if (not source or r.get('source')==source)
                and (not route or r.get('route')==route)]
    measured = [r for r in selected if include_errors or r.get('status')=='ok']
    result = {'requests':len(selected),'errors':sum(r.get('status')=='error' for r in selected),
              'measured_requests':len(measured),'include_errors':include_errors,
              'p95_method':'nearest_rank','metrics':{}}
    for metric in METRICS:
        values = sorted(float(r[metric]) for r in measured if isinstance(r.get(metric),(float,int))
                        and math.isfinite(r[metric]) and r[metric]>=0)
        result['metrics'][metric] = {'count':len(values),
            'mean':round(mean(values),3) if values else None,
            'p95':round(values[math.ceil(.95*len(values))-1],3) if values else None}
    return result

def main():
    import argparse
    from .storage import SQLiteStore
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description='Export MINIMATE telemetry and mean/P95 latency')
    parser.add_argument('--db',type=Path,default=root/'data'/'minimate.db')
    parser.add_argument('--jsonl',type=Path,help='Read JSONL instead of SQLite')
    parser.add_argument('--csv',type=Path,default=root/'logs'/'technical_logs.csv')
    parser.add_argument('--source',choices=('voice','wav','text'))
    parser.add_argument('--route')
    parser.add_argument('--include-errors',action='store_true')
    args = parser.parse_args()
    if args.jsonl:
        records = read_jsonl(args.jsonl)
    else:
        if not args.db.is_file():
            parser.error(f'Database not found: {args.db}')
        store = SQLiteStore(args.db)
        try:
            records = store.telemetry_records()
        finally:
            store.close()
    records = [r for r in records if (not args.source or r.get('source')==args.source)
               and (not args.route or r.get('route')==args.route)]
    export_csv(records,args.csv)
    report = latency_statistics(records,include_errors=args.include_errors)
    args.csv.with_suffix('.stats.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print(f'CSV: {args.csv}')

if __name__ == '__main__':
    main()
