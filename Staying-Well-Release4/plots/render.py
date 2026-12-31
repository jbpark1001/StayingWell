"""Make manuscript Figures 1–5 and Supplementary Figure S1 from the saved tables."""
import argparse
import csv
import json
from pathlib import Path
from build_submission_figures import configure, plt, read
from build_results_section_figures import selection_figure
from build_composite_bar_figure import build as course
from build_figure3_updated import adversity_and_sensitivity
from build_within_history_bar_figure import build as history
import correlations

def write_data(tables, out):
    ideation = 'Past-month suicidal ideation'
    lifetime = 'Lifetime suicidal thoughts and behaviours'
    depression = 'Depressive symptoms'
    contrast = 'Ideation minus depression'
    matched = 'Distribution-matched depression'
    pearson = [r for r in read(tables, '03_h1_specificity.csv') if r['sample']=='all']
    ordinal = read(tables, '03b_h1_robustness.csv')
    rows = [
        ('A', ideation, next(r for r in pearson if r['pair']=='suicide (current ideation) vs functional')),
        ('A', lifetime, next(r for r in pearson if r['pair']=='suicide (lifetime) vs functional')),
        ('A', depression, next(r for r in pearson if r['pair']=='depression vs functional')),
        ('A', contrast, next(r for r in pearson if r['test'].startswith('H1 primary contrast')))]
    for label, pair in [(ideation, 'suicide vs functional'), (depression, 'depression vs functional'),
                        (contrast, 'contrast: suicide minus depression')]:
        rows.append(('B', label, next(r for r in ordinal if r['analysis'].startswith('(a)') and r['pair']==pair)))
    rows.append(('B', matched, next(r for r in ordinal if r['analysis'].startswith('(c)') and
                                    r['analysis'].endswith('probability-scale residuals'))))
    with (out/'figure-4-data.csv').open('w', newline='', encoding='utf8') as stream:
        w = csv.writer(stream)
        w.writerow('panel measure estimate lower_95CI upper_95CI p n'.split())
        for panel, label, r in rows:
            # The matching range describes random tie breaks. It is not a confidence interval.
            lo, hi = ('','') if label == matched else (r['lo'],r['hi'])
            w.writerow([panel, label, r['est'], lo, hi, r['p'], r['n']])
    predictors = [
        ('lonely_emotional', 'Emotional loneliness'), ('lonely_social', 'Social loneliness'),
        ('pleasure_anticipatory', 'Anticipatory pleasure'), ('sleep_quality', 'Sleep quality'),
        ('neg_asociality', 'Asociality'), ('iq', 'Estimated IQ'), ('emotion_recognition', 'Emotion recognition'),
        ('cognition_composite', 'Cognitive composite'), ('education_years', 'Education (years)')]
    source = {(r['outcome'],r['predictor']):r for r in read(tables, '04_h1_correlates.csv')}
    with (out/'figure-s1-data.csv').open('w', newline='', encoding='utf8') as stream:
        w = csv.writer(stream)
        w.writerow('predictor model n beta lower_95CI upper_95CI p q'.split())
        for key, label in predictors:
            for model, outcome in [('Network', 'suicide resilience'),
                                   ('Network + depression residual', 'suicide-specific (beyond depression resilience)')]:
                r = source[outcome, key]
                w.writerow([label, model, int(float(r['n'])), r['est'], r['lo'], r['hi'], r['p'], r['q_fdr']])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Completed analysis output directory')
    parser.add_argument('--tiff', action='store_true', help='Also export LZW-compressed TIFFs')
    parser.add_argument('--legacy-behaviour',action='store_true',help='Audit the two behaviour rows using the old visit sort')
    args = parser.parse_args()
    if json.loads((args.run/'run.json').read_text(encoding='utf8'))['quick']:
        parser.error('Use a full run to generate figures.')
    tables = args.run/'tables'
    out = args.run/('figures-legacy' if args.legacy_behaviour else 'figures')
    out.mkdir(exist_ok=True)
    configure()
    plt.rcParams.update({k:'black' for k in ('text.color','axes.labelcolor','axes.edgecolor','xtick.color','ytick.color')})
    write_data(tables, out)
    for i, fig in [(1,selection_figure(tables,with_outcomes=True,release='4.0')),
                   (2,course(tables)), (3,adversity_and_sensitivity(tables,legacy=args.legacy_behaviour)),
                   (5,history(tables))]:
        fig.savefig(out/f'Figure-{i}.pdf')
        fig.savefig(out/f'Figure-{i}.png',dpi=300)
        if args.tiff:
            fig.savefig(out/f'Figure-{i}.tiff',dpi=800,pil_kwargs={'compression':'tiff_lzw'})
        plt.close(fig)
    correlations.ROOT = out
    correlations.TIFF = args.tiff
    plt.rcParams.update({'font.size':8,'axes.labelsize':8,'xtick.labelsize':8,'axes.linewidth':.65})
    correlations.main()
    correlations.supplement()
    print('Saved Figures 1–5 and Supplementary Figure S1.')
if __name__=='__main__':
    main()
