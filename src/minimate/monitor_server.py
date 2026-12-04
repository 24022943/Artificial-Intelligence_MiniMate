"""Local monitoring server for MINIMATE Joint v3 (Zipformer ASR + hf_joint_v3 + Piper TTS)."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from queue import Queue, Empty
import sqlite3
from threading import Thread, RLock, Event
from time import monotonic
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, UploadFile, WebSocket
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .pipeline import build_pipeline
from .telemetry import latency_statistics, export_csv
from .scheduler import ReminderScheduler, speak_notification

ROOT = Path(__file__).resolve().parents[2]
WEB = Path(__file__).parent / 'web'


class TextInput(BaseModel):
    text: str = Field(min_length=1, max_length=8000)


class Settings(BaseModel):
    tts_enabled: bool


class MonitorRuntime:
    def __init__(self, root, factory=build_pipeline):
        self.root, self.factory = Path(root), factory
        self.commands, self.lock, self.closed = Queue(), RLock(), Event()
        self.pipeline = None
        self.clients = set()
        self.last_result = None
        self.scheduler = None
        self.alarms = Queue()
        self.data = dict(
            ready=False, busy=False, recording=False, tts_enabled=True,
            device_state='processing', request_id=None, error=None, session=None, reminders=[], notifications=[],
            engines={
                'classifier': {'name': 'hf_joint_v3 (3-Head ONNX INT8)', 'status': 'loading'},
                'asr': {'name': 'Zipformer-30M-RNNT-6000h INT8 + Hotwords · sherpa-onnx', 'status': 'on_demand'},
                'tts': {'name': 'Piper vi_VN-vais1000-medium ONNX · piper-tts', 'status': 'on_demand'},
            },
        )

    def start(self, loop):
        self.loop = loop
        self.thread = Thread(target=self.work, name='minimate-monitor-worker', daemon=False)
        self.thread.start()

    def snapshot(self):
        with self.lock:
            result = deepcopy(self.data)
            result.update(server_time=datetime.now().astimezone().isoformat(), last_result=self.last_result)
            return result

    def publish(self, kind, data):
        def deliver():
            for client in tuple(self.clients):
                if client.full():
                    client.get_nowait()
                client.put_nowait({'type': kind, 'data': data})
        if not self.loop.is_closed():
            self.loop.call_soon_threadsafe(deliver)

    def broadcast(self):
        self.publish('snapshot', self.snapshot())

    def on_state(self, request_id, state):
        with self.lock:
            self.data.update(device_state=state, request_id=request_id)
        if self.pipeline:
            self.refresh_business()
            trace = self.pipeline._trace
            if trace.get('predicted_intent'):
                self.publish('progress', dict(request_id=request_id, **trace))
        self.broadcast()

    def refresh_business(self):
        manager = self.pipeline.manager
        manager.refresh_session()
        session = manager.session
        end = session.deadline()
        session_data = dict(
            state=session.state.value, duration_minutes=session.duration_minutes,
            session_id=session.session_id, remaining_seconds=session.remaining_seconds_at(datetime.now()),
            started_at=session.started_at.astimezone().isoformat() if session.started_at else None,
            ends_at=end.astimezone().isoformat() if end else None,
        )
        reminders = manager.store.upcoming_reminders()[:20] if manager.store else []
        with self.lock:
            self.data.update(
                session=session_data,
                reminders=reminders,
                notifications=sorted(
                    manager.store.recent_notifications() + manager.store.recent_session_events(),
                    key=lambda e: e['created_at'],
                    reverse=True,
                )[:30] if manager.store else [],
            )

    def on_alarm(self, event):
        with self.lock:
            self.data['notifications'] = [event] + [e for e in self.data['notifications'] if e['id'] != event['id']][:29]
        if event.get('kind') == 'session_completed':
            with self.lock:
                if self.data['session'] and self.data['session'].get('session_id') == event['session_id']:
                    self.data['session'].update(state='completed', remaining_seconds=0)
        self.publish('alarm', event)
        self.broadcast()
        if event['status'] == 'pending':
            self.alarms.put(event)

    def alarm_state(self, state):
        with self.lock:
            self.data['device_state'] = state
        self.broadcast()

    def reserve(self, kind):
        with self.lock:
            if not self.data['ready']:
                raise HTTPException(503, self.data['error'] or 'Đang nạp model, vui lòng chờ.')
            if self.data['busy']:
                raise HTTPException(409, 'Đang xử lý một yêu cầu. Vui lòng chờ.')
            if self.data['recording'] and kind != 'stop':
                raise HTTPException(409, 'Hãy dừng ghi âm trước khi gửi yêu cầu khác.')
            if kind == 'stop' and not self.data['recording']:
                raise HTTPException(409, 'Chưa bắt đầu ghi âm.')
            self.data['busy'] = True
            self.data['error'] = None
        self.broadcast()

    def submit(self, kind, value=None):
        self.reserve(kind)
        self.commands.put((kind, value))
        return {'accepted': True}

    def work(self):
        try:
            self.pipeline = self.factory(self.root, on_state=self.on_state)
            self.pipeline.on_input = lambda request_id, source, text: self.publish(
                'input', dict(request_id=request_id, source=source, text=text)
            )
            with self.lock:
                self.data['ready'] = True
                self.data['device_state'] = 'idle'
                self.data['engines']['classifier']['status'] = 'ready'
                clf_name = getattr(self.pipeline.manager.classifier, 'engine_name', None)
                if isinstance(clf_name, str) and clf_name:
                    self.data['engines']['classifier']['name'] = clf_name
                asr_name = getattr(self.pipeline.asr, 'engine_name', None)
                if isinstance(asr_name, str) and asr_name:
                    self.data['engines']['asr']['name'] = asr_name
                tts_name = getattr(self.pipeline.tts, 'engine_name', None)
                if isinstance(tts_name, str) and tts_name:
                    self.data['engines']['tts']['name'] = tts_name
            self.refresh_business()
            self.broadcast()
            if self.pipeline.manager.store.database_path != ':memory:':
                self.scheduler = ReminderScheduler(
                    self.pipeline.manager.store.database_path, self.on_alarm,
                    lambda error: self.publish('notice', {'error': 'Bộ nhắc lịch: ' + error}),
                    live_since=self.pipeline.manager.runtime_started_at,
                )
                self.scheduler.start()
            recording_at = None
            last_tick = 0
            while not self.closed.is_set():
                try:
                    kind, value = self.commands.get(timeout=.2)
                except Empty:
                    with self.lock:
                        can_alarm = not self.data['busy'] and recording_at is None
                        alarm = self.alarms.get_nowait() if can_alarm and not self.alarms.empty() else None
                        if alarm:
                            self.data['busy'] = True
                    if alarm:
                        kind, value = 'alarm', alarm
                    elif recording_at is not None and monotonic() - recording_at >= 60:
                        with self.lock:
                            if self.data['busy']:
                                continue
                            self.data['busy'] = True
                        kind, value = 'stop', None
                    else:
                        if monotonic() - last_tick >= 1:
                            self.refresh_business()
                            self.broadcast()
                            last_tick = monotonic()
                        continue
                if kind == 'close':
                    break
                result = None
                with self.lock:
                    muted = not self.data['tts_enabled']
                try:
                    if kind == 'alarm':
                        error = speak_notification(self.pipeline, value, self.scheduler, muted=muted, on_state=self.alarm_state)
                        if error:
                            self.publish('notice', {'error': 'Không đọc được lời nhắc: ' + error})
                    elif kind == 'start':
                        result = self.pipeline.start_recording()
                        if result is None:
                            recording_at = monotonic()
                    elif kind == 'stop':
                        recording_at = None
                        result = self.pipeline.stop_recording(muted=muted)
                    elif kind == 'wav':
                        result = self.pipeline.process_wav(value, muted=muted)
                    else:
                        result = self.pipeline.process_text(value, muted=muted)
                    if result is not None:
                        with self.lock:
                            self.last_result = result.to_dict()
                            self.data['error'] = result.error or (result.telemetry_errors or None)
                        self.publish('result', result.to_dict())
                except Exception as error:
                    with self.lock:
                        self.data.update(error=str(error), device_state='error')
                    self.publish('notice', {'error': str(error)})
                finally:
                    if kind == 'wav' and value:
                        Path(value).unlink(missing_ok=True)
                    with self.lock:
                        self.data.update(busy=False, recording=recording_at is not None)
                        if result and result.error:
                            self.data['device_state'] = result.telemetry.get('device_state', 'error')
                        elif result and result.response:
                            self.data['device_state'] = 'clarification' if result.response['device_state'] == 'clarification' else 'idle'
                        if getattr(self.pipeline.asr, 'model', None) is not None:
                            self.data['engines']['asr']['status'] = 'ready'
                        if getattr(self.pipeline.tts, '_model', None) is not None:
                            self.data['engines']['tts']['status'] = 'ready'
                    self.refresh_business()
                    self.broadcast()
        except Exception as error:
            with self.lock:
                self.data.update(ready=False, busy=False, error=str(error), device_state='error')
            self.broadcast()
        finally:
            if self.scheduler:
                self.scheduler.stop()
            if self.pipeline:
                try:
                    self.pipeline.close()
                except Exception:
                    pass

    def stop(self):
        self.closed.set()
        self.commands.put(('close', None))
        self.thread.join()

    def records(self, intent=None, source=None, status=None):
        path = self.root / 'data' / 'minimate.db'
        if not path.is_file():
            return []
        with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=5) as connection:
            connection.row_factory = sqlite3.Row
            columns = {r['name'] for r in connection.execute('PRAGMA table_info(technical_logs)')}
            if 'request_id' not in columns:
                return []
            clauses, values = ['request_id IS NOT NULL'], []
            for key, value in (('intent', intent), ('source', source), ('status', status)):
                if value:
                    clauses.append(key + '=?')
                    values.append(value)
            rows = connection.execute('SELECT * FROM technical_logs WHERE ' + ' AND '.join(clauses) + ' ORDER BY id DESC', values)
            return [{k: r[k] for k in r.keys() if k != 'id'} for r in rows]


def create_app(root=ROOT, pipeline_factory=build_pipeline):
    runtime = MonitorRuntime(root, pipeline_factory)

    @asynccontextmanager
    async def lifespan(app):
        runtime.start(asyncio.get_running_loop())
        yield
        await asyncio.to_thread(runtime.stop)

    app = FastAPI(title='MINIMATE Joint v3 Monitor', lifespan=lifespan)
    app.state.runtime = runtime
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=['127.0.0.1', 'localhost', 'testserver'])

    @app.middleware('http')
    async def local_origin(request: Request, call_next):
        origin = request.headers.get('origin')
        if request.method not in ('GET', 'HEAD', 'OPTIONS') and origin and origin.rstrip('/') != str(request.base_url).rstrip('/'):
            return Response('Origin không hợp lệ', status_code=403)
        return await call_next(request)

    @app.get('/')
    def index():
        return FileResponse(WEB / 'index.html', headers={'Cache-Control': 'no-store'})

    @app.get('/api/snapshot')
    def snapshot():
        return runtime.snapshot()

    @app.post('/api/text', status_code=202)
    def text(body: TextInput):
        if not body.text.strip():
            raise HTTPException(422, 'Vui lòng nhập nội dung.')
        return runtime.submit('text', body.text)

    @app.post('/api/record/start', status_code=202)
    def start_recording():
        return runtime.submit('start')

    @app.post('/api/record/stop', status_code=202)
    def stop_recording():
        return runtime.submit('stop')

    @app.post('/api/settings')
    def settings(body: Settings):
        with runtime.lock:
            runtime.data['tts_enabled'] = body.tts_enabled
        runtime.broadcast()
        return {'tts_enabled': body.tts_enabled}

    @app.post('/api/wav', status_code=202)
    async def wav(file: UploadFile):
        if not file.filename or Path(file.filename).suffix.lower() != '.wav':
            raise HTTPException(422, 'Hãy chọn file .wav.')
        runtime.reserve('wav')
        path = runtime.root / 'data' / 'monitor_uploads' / (uuid4().hex + '.wav')
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            size = 0
            with path.open('wb') as output:
                while chunk := await file.read(65536):
                    size += len(chunk)
                    if size > 20 * 1024 * 1024:
                        raise HTTPException(413, 'WAV tối đa 20 MB và 60 giây.')
                    output.write(chunk)
            if not size:
                raise HTTPException(422, 'File WAV rỗng.')
            runtime.commands.put(('wav', path))
            return {'accepted': True}
        except Exception:
            path.unlink(missing_ok=True)
            with runtime.lock:
                runtime.data['busy'] = False
            runtime.broadcast()
            raise
        finally:
            await file.close()

    @app.get('/api/history')
    async def history(intent: str | None = None, source: str | None = None, status: str | None = None, limit: int = 50, offset: int = 0):
        if not 1 <= limit <= 200 or offset < 0:
            raise HTTPException(422, 'Phân trang không hợp lệ.')
        rows = await asyncio.to_thread(runtime.records, intent, source, status)
        return {'records': rows[offset:offset + limit], 'total': len(rows), 'stats': latency_statistics(rows)}

    @app.get('/api/export.csv')
    async def csv_export(intent: str | None = None, source: str | None = None, status: str | None = None):
        rows = await asyncio.to_thread(runtime.records, intent, source, status)
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            path = export_csv(rows, Path(folder) / 'report.csv')
            content = path.read_bytes()
        return Response(content, media_type='text/csv; charset=utf-8', headers={'Content-Disposition': 'attachment; filename="minimate_technical_logs.csv"'})

    @app.websocket('/ws')
    async def websocket(ws: WebSocket):
        origin = ws.headers.get('origin')
        if origin and origin.rstrip('/') not in ('http://' + ws.headers.get('host', ''), 'https://' + ws.headers.get('host', '')):
            await ws.close(code=1008)
            return
        await ws.accept()
        queue = asyncio.Queue(maxsize=64)
        runtime.clients.add(queue)

        async def sender():
            await ws.send_json({'type': 'snapshot', 'data': runtime.snapshot()})
            while True:
                await ws.send_json(await queue.get())

        async def receiver():
            while True:
                await ws.receive_text()

        tasks = [asyncio.create_task(sender()), asyncio.create_task(receiver())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            runtime.clients.discard(queue)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    app.mount('/static', StaticFiles(directory=WEB), name='static')
    return app


def main():
    import argparse
    import socket
    import webbrowser
    import uvicorn
    parser = argparse.ArgumentParser(description='MINIMATE Joint v3 Offline Monitor Server')
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--tts', choices=('piper', 'null'), default=None)
    parser.add_argument('--open-browser', action='store_true')
    args = parser.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(('127.0.0.1', args.port))
        sock.listen(128)
    except OSError:
        sock.close()
        parser.exit(1, f'Cổng {args.port} đang được sử dụng. Đóng server cũ hoặc dùng --port khác.\n')

    factory = (lambda root, on_state: build_pipeline(root, on_state=on_state, tts_engine=args.tts)) if args.tts else build_pipeline
    app = create_app(args.root, factory)
    server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=args.port, log_level='info'))
    if args.open_browser:
        def open_when_ready():
            import time
            while not server.started and not server.should_exit:
                time.sleep(.1)
            if server.started:
                webbrowser.open(f'http://127.0.0.1:{args.port}')
        Thread(target=open_when_ready, daemon=True).start()
    server.run(sockets=[sock])


if __name__ == '__main__':
    main()
