import sys, os, time, socket
sys.frozen = True
sys.executable = r'F:\trae--aidamoxing\dist\STW-TA-3DGS.exe'
sys.path.insert(0, r'F:\trae--aidamoxing')
os.chdir(r'F:\trae--aidamoxing')

from launcher import start_llm_server

result = start_llm_server(r'F:\trae--aidamoxing')
print(f"start_llm_server returned: {result}")

time.sleep(2)
s = socket.socket()
r = s.connect_ex(('localhost', 8080))
s.close()
print(f"LLM (8080): {'LISTENING' if r==0 else 'NOT READY'}")

if r == 0:
    import urllib.request, json
    resp = urllib.request.urlopen('http://localhost:8080/api/status')
    data = json.loads(resp.read())
    print(f"Status: {data}")
