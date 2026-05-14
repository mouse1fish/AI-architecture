import psutil
m = psutil.virtual_memory()
print(f"Total: {m.total/1024**3:.1f}GB, Available: {m.available/1024**3:.1f}GB, Used: {m.percent}%")
print()
procs = []
for p in psutil.process_iter(['pid', 'name', 'memory_info']):
    try:
        mem = p.info.get('memory_info')
        if mem:
            procs.append((p.info['pid'], p.info['name'], mem.rss / 1024**2))
    except:
        pass
procs.sort(key=lambda x: -x[2])
for pid, name, mem in procs[:20]:
    print(f"PID:{pid:6d}  {name:35s}  {mem:8.0f}MB")
