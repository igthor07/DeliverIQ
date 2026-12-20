import subprocess,sys
from train import run
subprocess.run([sys.executable,'reference/replay.py'],check=True)
run('full')
subprocess.run([sys.executable,'-m','pytest','-q'],check=True)
from pathlib import Path
for nb in sorted(Path('notebooks').glob('*.ipynb')):
    subprocess.run(['jupyter','nbconvert','--to','notebook','--execute','--inplace','--ExecutePreprocessor.timeout=240',str(nb)],check=True)
print('Reports, notebooks, tests and submissions complete.')
