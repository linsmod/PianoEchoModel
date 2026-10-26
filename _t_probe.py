import urllib.request, time, json, threading

seen_frames = [0]
note_frames = []
def reader():
    r = urllib.request.urlopen('http://127.0.0.1:8080/api/stream', timeout=20)
    t0 = time.time()
    while time.time() - t0 < 15:
        line = r.readline()
        if not line:
            break
        if line.startswith(b'data:'):
            seen_frames[0] += 1
            s = line[5:].decode('utf-8', 'replace').strip()
            try:
                f = json.loads(s)
            except Exception:
                continue
            nbp = f.get('notes_by_port') or {}
            if nbp or f.get('log'):
                note_frames.append((round(time.time()-t0,1), dict(nbp),
                                    [(e.get('port'), e.get('on'), e.get('note')) for e in (f.get('log') or [])][:4]))

t = threading.Thread(target=reader); t.start()
state_hits = []
for i in range(30):
    j = json.load(urllib.request.urlopen('http://127.0.0.1:8080/api/state', timeout=3))
    abp = j.get('active_by_port', {})
    if abp:
        state_hits.append((round(i*0.5,1), dict(abp)))
    time.sleep(0.5)
t.join()
print('SSE frames total:', seen_frames[0])
print('state active_by_port hits:', state_hits if state_hits else 'NONE')
print('SSE note/log frames:', note_frames[:8] if note_frames else 'NONE')
