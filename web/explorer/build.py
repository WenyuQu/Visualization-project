"""Build the all-in-one ULMvis web demo. No network or third-party modules."""
from base64 import b64decode, b64encode
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / 'explorer.html'
DIGEST = '413b96addc46a161bf61c3eaf63dd70f465016324c6d18f85737e569079e0227'
MARKER = 'id="encoded" type="application/octet-stream">'


def extract(page):
    if page.count(MARKER) != 1:
        raise ValueError('Expected one embedded LUM1 dataset in explorer.html.')
    encoded = page.split(MARKER)[1].split('</script>', 1)[0]
    return b64decode(encoded, validate=True)


def render(data):
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError('Unexpected dataset. Rebuild from Zenodo 10204813, tracks_001.mat.')
    template = (ROOT / 'viewer.html').read_text(encoding='utf-8')
    for token, path in [('/*STYLE*/', 'viewer.css'), ('/*APP*/', 'viewer.js')]:
        if template.count(token) != 1:
            raise ValueError(f'Missing or repeated template marker {token}')
        template = template.replace(token, (ROOT / path).read_text(encoding='utf-8'))
    if template.count('TRACKS_BASE64') != 1:
        raise ValueError('Missing or repeated data marker')
    return template.replace('TRACKS_BASE64', b64encode(data).decode('ascii'))


if __name__ == '__main__':
    local = ROOT / 'tracks.bin'
    try:
        data = local.read_bytes() if local.exists() else extract(DEMO.read_text(encoding='utf-8'))
        page = render(data)
        temporary = DEMO.with_suffix('.html.tmp')
        temporary.write_text(page, encoding='utf-8', newline='\n')
        temporary.replace(DEMO)
        print('Built explorer.html')
    except (ValueError, OSError) as error:
        raise SystemExit(f'Build failed. {error}') from None
