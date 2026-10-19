import subprocess
import sys
import threading
from training.desktop_service import make_server
class Fixture:
    info={'ready':True,'model':'protocol-test-fixture'}
server=make_server(Fixture(),54329)
worker=threading.Thread(target=server.serve_forever,daemon=True)
worker.start()
try:
    result=subprocess.run([sys.argv[1]],timeout=15)
finally:
    server.shutdown();server.server_close();worker.join()
sys.exit(result.returncode)
