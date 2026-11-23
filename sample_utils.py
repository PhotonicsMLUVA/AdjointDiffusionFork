import os, json, re, urllib.request
import ipykernel
from jupyter_server import serverapp

def get_notebook_name():
    ns = get_ipython().user_ns
    # VS Code
    if '__vsc_ipynb_file__' in ns:
        return os.path.splitext(os.path.basename(ns['__vsc_ipynb_file__']))[0]
    # Jupyter Lab / Notebook: match this kernel's ID against the server's sessions
    kernel_id = re.search(r'kernel-(.+)\.json', ipykernel.get_connection_file()).group(1)
    for srv in serverapp.list_running_servers():
        url = f"{srv['url']}api/sessions?token={srv.get('token', '')}"
        for s in json.load(urllib.request.urlopen(url)):
            if s['kernel']['id'] == kernel_id:
                return os.path.splitext(os.path.basename(s['path']))[0]
    # fallback
    return os.path.splitext(os.path.basename(ns.get('__session__', '')))[0]
