"""Restore the recorded evaluator in a fresh directory without changing model code.

Inside the original container, after restoring:
    export W=/workspace/Drive-JEPA/exp/<new_evaluation>
    source "$W/tools/environment.sh"
    python -u "$W/tools/pipeline.py"

Checkpoint, frozen source, config and dataset locations are recorded in the snapshot.
The output directory must not already exist. This command does not start evaluation.
"""
import argparse
import hashlib
import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--navsim-repo', type=Path, required=True)
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    manifest = json.loads((source/'evaluation_provenance.json').read_text())
    commit = manifest['official_navsim_commit']
    actual = subprocess.check_output(
        ['git', '-C', str(args.navsim_repo), 'rev-parse', commit+'^{commit}'], text=True).strip()
    if actual != commit:
        raise ValueError('Official NAVSIM commit mismatch')
    archive = subprocess.check_output(['git', '-C', str(args.navsim_repo), 'archive', commit])
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    official = out/'official'
    official.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive)) as tf:
        tf.extractall(official)
    shutil.copytree(source/'evaluation_snapshot', out/'tools')
    for name, expected in manifest['official_tool_sha256'].items():
        path = out/'tools'/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Official World4Scorer tool changed: '+name)
        if name.startswith('score_one_stage_'):
            shutil.copy2(path, official/'navsim/planning/script'/name)
    env = out/'tools/environment.sh'
    lines = env.read_text().splitlines()
    # Keep the archived script intact; only the restored run gets an overridable W.
    index = next(i for i, line in enumerate(lines) if line.startswith('export W='))
    lines[index] = 'export W="${W:?Set W to the restored evaluation directory}"'
    env.write_text('\n'.join(lines)+'\n')
    shutil.copy2(source/'evaluation_provenance.json', out/'manifest.json')
    print('Restored official evaluator and recorded tools:', out)
    print('Set W, source tools/environment.sh, then run tools/pipeline.py in the project container.')


if __name__ == '__main__':
    main()
