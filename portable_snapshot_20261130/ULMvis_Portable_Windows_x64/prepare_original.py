"""Prepare the original, unchanged stable trajectory pipeline in the new copy only."""
from bootstrap import ROOT
import json
from ulmvis.app.config import preset, ProjectConfig, validate
from ulmvis.data.preprocess import preprocess
from ulmvis.app.workflows import analyse, simulate

def main():
    tracks = ROOT / 'tracks'
    tracks.mkdir(exist_ok=True)
    target = tracks / 'tracks_001.mat'
    if not target.exists():
        raise FileNotFoundError(f'请将原始 MAT 文件放入软件的数据目录：{tracks}')
    values = preset('stable')
    values['data']['sources'] = ['tracks']
    values['data']['source_file'] = 'tracks/tracks_001.mat'
    validate(values)
    config = ProjectConfig(ROOT, values)
    saved_config = ROOT / 'desktop_config.json'
    if saved_config.exists():
        if json.loads(saved_config.read_text(encoding='utf-8')) != values:
            raise ValueError('Existing desktop configuration differs; refusing to overwrite it.')
    else:
        config.save(saved_config)
    stages = [('preprocess', config.path('dataset')), ('analyse', config.path('analysis')), ('flow', config.path('scene'))]
    for name, destination in stages:
        if (destination/'manifest.json').exists():
            print('Already prepared:', name, flush=True)
            continue
        if destination.exists():
            raise RuntimeError(f'Incomplete stage retained for diagnosis: {destination}')
        print('Starting original stage:', name, flush=True)
        if name == 'preprocess':
            result = preprocess(ROOT, values['data'], destination, actual_config=values)
        elif name == 'analyse':
            result = analyse(config, config.path('dataset'), destination)
        else:
            result = simulate(config, config.path('analysis'), destination)
        print(json.dumps(result, ensure_ascii=False, default=str), flush=True)

if __name__ == '__main__':
    main()

