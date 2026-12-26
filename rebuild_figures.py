from pathlib import Path
import os
import subprocess
import sys
import tempfile
import zipfile
import shutil

root = Path(__file__).resolve().parent
dest = root / 'rebuilt'
dest.mkdir(exist_ok=True)
os.environ['MPLBACKEND'] = 'Agg'

def run(path):
    print('Rendering', path.name, flush=True)
    subprocess.run([sys.executable, '-B', '-X', 'utf8', str(path)], cwd=path.parent, check=True)

with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    data = work / 'source_data'
    figs = work / 'figures'
    figs.mkdir()
    shutil.copytree(root / 'source_data', data, ignore=shutil.ignore_patterns('spatial_panels.zip'))
    panels = data / 'panels'
    pdf = panels / 'pdf'
    pdf.mkdir(exist_ok=True)
    run(data / 'ensemble.py')
    for stem in ['RG_entropy_panels', 'fig9', 'figS11', 'figS12', 'figS13', 'figS1', 'figS2', 'figS3', 'raw_timeseries']:
        run(panels / 'plots' / ('plot_' + stem + '.py'))
    run(panels / 'grid.py')
    run(panels / 'flow_panels.py')
    for name in ['fig2','figS1','figS2','figS3','figS12','figS13','figS16']:
        shutil.copyfile(pdf / (name+'.pdf'), figs / (name+'.pdf'))
    with zipfile.ZipFile(data/'spatial_panels.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ['flow3','flow4','flow6','fig9','figS11']:
            z.write(pdf/(name+'.pdf'),name+'.pdf')
    for archive,script,folder,output in [('spectra_and_projections','emt','figures','signed'), ('heat_budgets','letter','artwork','persistence')]:
        task = work / archive
        with zipfile.ZipFile(data / (archive + '.zip')) as z:
            z.extractall(task)
        run(task / 'source_data' / (script + '.py'))
        shutil.copyfile(task / folder / (output+'.pdf'), figs / (output+'.pdf'))
    for script in ['weights_check','scan','comparison_checks','plates']:
        run(data / (script+'.py'))
    expected = set(['closure.pdf', 'conversion.pdf', 'coverage_only.pdf', 'dispersion.pdf', 'fig1.pdf', 'fig2.pdf', 'figRG.pdf', 'figS1.pdf', 'figS10.pdf', 'figS12.pdf', 'figS13.pdf', 'figS16.pdf', 'figS2.pdf', 'figS3.pdf', 'figS5.pdf', 'figS6.pdf', 'fluctuation.pdf', 'heat.pdf', 'matched_fields.pdf', 'metric.pdf', 'modes_balance.pdf', 'onset.pdf', 'persistence.pdf', 'scan.pdf', 'selection.pdf', 'signed.pdf', 'transport_full.pdf', 'weak.pdf'])
    assert len(expected)==28 and not (expected - {p.name for p in figs.glob('*.pdf')}), expected - {p.name for p in figs.glob('*.pdf')}
    for name in sorted(expected):
        shutil.copyfile(figs/name, dest/name)
    print('Rebuilt',len(expected),'PDF assets in', dest)
