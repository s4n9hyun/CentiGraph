#!/usr/bin/env python3
"""Browse / download files from a TCIA Faspex 5 public package link without a browser.

Implements the same public-link OAuth flow as IBM `ascli faspex5` (stdlib only), then calls
`ascp` (IBM Aspera Transfer SDK) with the returned transfer token + Aspera public bypass keys.

  python3 tcia_faspex.py [--link URL] ls  /CRC_TMA_A_hyperstacks/bestFocus
  python3 tcia_faspex.py [--link URL] get DEST_DIR /path/in/pkg/a.tif /path/in/pkg/b.txt ...
  python3 tcia_faspex.py [--link URL] get DEST_DIR @list.txt      (one package path per line)

Default link = CRC_FFPE-CODEX_CellNeighs (Schurch 2020) package 644.
Env: ASCP (path to ascp), ASPERA_KEYS (dir with aspera_bypass_{rsa,dsa}.pem), RATE (default 500m).
"""
import base64, http.client, json, os, subprocess, sys, urllib.parse, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ASCP = os.environ.get('ASCP', os.path.join(HERE, 'ibm-aspera-transfer-sdk-linux-amd64-1.1.9/bin/ascp'))
KEYS = os.environ.get('ASPERA_KEYS', os.path.join(HERE, 'keys'))
RATE = os.environ.get('RATE', '500m')
DEFAULT_LINK = ('https://faspex.cancerimagingarchive.net/aspera/faspex/public/package?context='
                'eyJyZXNvdXJjZSI6InBhY2thZ2VzIiwidHlwZSI6ImV4dGVybmFsX2Rvd25sb2FkX3BhY2thZ2UiLCJpZCI6IjY0NCIsInBhc3Nj'
                'b2RlIjoiNzUyYjQ1ZThkYjVmN2RlZTJlMjBiNjgwZjEzNmZhM2MyNDUzNjY5MyIsInBhY2thZ2VfaWQiOiI2NDQiLCJlbWFpbCI6'
                'ImhlbHBAY2FuY2VyaW1hZ2luZ2FyY2hpdmUubmV0In0=')


class Faspex:
    def __init__(self, link):
        u = urllib.parse.urlparse(link)
        self.host = u.netloc
        self.ctx = urllib.parse.parse_qs(u.query)['context'][0]
        self.pkg = json.loads(base64.b64decode(self.ctx))['package_id']
        cfg = urllib.request.urlopen('https://%s/aspera/faspex/config.js' % self.host, timeout=60).read().decode()
        self.client_id = cfg.split("client_id:")[1].split("'")[1]
        self.redirect = cfg.split("redirect_uri:")[1].split("'")[1]
        self.tok = self._token()

    def _token(self):
        c = http.client.HTTPSConnection(self.host, timeout=60)
        q = urllib.parse.urlencode(dict(response_type='code', state=self.ctx, client_id=self.client_id,
                                        redirect_uri=self.redirect))
        c.request('GET', '/aspera/faspex/auth/authorize_public_link?' + q)
        r = c.getresponse(); r.read()
        info = urllib.parse.parse_qs(urllib.parse.urlparse(r.getheader('Location') or '').query)
        if 'code' not in info:
            sys.exit('public link authorization failed: %s %s' % (r.status, info))
        body = urllib.parse.urlencode(dict(grant_type='authorization_code', code=info['code'][0],
                                           redirect_uri=self.redirect, client_id=self.client_id))
        c = http.client.HTTPSConnection(self.host, timeout=60)
        c.request('POST', '/aspera/faspex/auth/token', body,
                  {'Content-Type': 'application/x-www-form-urlencoded', 'Accept': 'application/json'})
        return json.loads(c.getresponse().read())['access_token']

    def api(self, method, path, body=None, query=None):
        url = 'https://%s/aspera/faspex/api/v5/%s' % (self.host, path)
        if query:
            url += '?' + urllib.parse.urlencode(query)
        req = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(),
                                     headers={'Authorization': 'Bearer ' + self.tok,
                                              'Content-Type': 'application/json', 'Accept': 'application/json'})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read()), r.headers

    def ls(self, path):
        items, q = [], {'per_page': 500}
        while True:
            d, h = self.api('POST', 'packages/%s/files/received/page' % self.pkg,
                            {'path': path, 'filters': {'basenames': []}}, q)
            items += d['items']
            t = h.get('X-Aspera-Next-Iteration-Token')
            if not t:
                return items
            q['iteration_token'] = t

    def get(self, dest, paths):
        ts, _ = self.api('POST', 'packages/%s/transfer_spec/download' % self.pkg,
                         {'paths': [{'path': p} for p in paths]}, {'type': 'received', 'transfer_type': 'connect'})
        os.makedirs(dest, exist_ok=True)
        env = dict(os.environ, ASPERA_SCP_TOKEN=ts['token'], ASPERA_SCP_COOKIE=ts.get('cookie', ''))
        # Package paths are flattened: every file lands directly in dest/. -k 2 = resume (sparse checksum).
        cmd = [ASCP, '-i', os.path.join(KEYS, 'aspera_bypass_rsa.pem'), '-i', os.path.join(KEYS, 'aspera_bypass_dsa.pem'),
               '-P', str(ts.get('ssh_port', 33001)), '-O', str(ts.get('fasp_port', 33001)), '-l', RATE,
               '--policy=fair', '-c', 'aes128', '-k', '2', '--user', ts['remote_user'], '--host', ts['remote_host'],
               '--mode', 'recv'] + [p['source'] for p in ts['paths']] + [dest]
        return subprocess.call(cmd, env=env)


def main(argv):
    link = DEFAULT_LINK
    if argv[:1] == ['--link']:
        link, argv = argv[1], argv[2:]
    f = Faspex(link)
    if argv[0] == 'ls':
        for i in f.ls(argv[1] if len(argv) > 1 else '/'):
            print('%s\t%s\t%s' % (i['type'], i.get('size', ''), i['path']))
    elif argv[0] == 'get':
        dest, paths = argv[1], argv[2:]
        if len(paths) == 1 and paths[0].startswith('@'):
            paths = [l.strip() for l in open(paths[0][1:]) if l.strip()]
        sys.exit(f.get(dest, paths))
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    main(sys.argv[1:])
