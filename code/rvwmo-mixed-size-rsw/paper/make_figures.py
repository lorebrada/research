"""Draw the paper's figures, and the same figures with a title for the post.

Run from this folder after make_tables.py: python3 make_figures.py
Writes fig_new1.png and fig_results.png (paper) and fig_new1_post.png and
fig_results_post.png (post), all at 6.4 in wide.
"""
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
RES = HERE.parent / 'results'
WIDTH = 6.4

PPO = '#222222'
RF = '#0072B2'
RULE_L = '#7A7A7A'
CLOSE = '#D55E00'


def style():
    plt.rcParams.update({
        'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
        'legend.fontsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'legend.frameon': False, 'axes.titlelocation': 'left',
        'savefig.dpi': 400, 'savefig.bbox': 'tight', 'pdf.fonttype': 42,
    })


# ----------------------------------------------------------------------
# Figure 1: the execution of NEW-1
X0, X1 = 0.10, 0.50
EVENTS = {
    # name: (x, y, text)
    'a': (X0, 0.70, '(a) lw x       \u2192 1'),
    'b': (X0, 0.53, '(b) fence rw,rw'),
    'c': (X0, 0.36, '(c) sw y[0..3] \u2190 1'),
    'd': (X1, 0.90, '(d) ld y[0..7] \u2192 1, 4..7 initial'),
    'e': (X1, 0.72, '(e) lw y[4..7] \u2192 0, initial'),
    'f': (X1, 0.54, '(f) sw z[0..3] \u2190 (e) + 1'),
    'g': (X1, 0.36, '(g) lw z[0..3] \u2192 1, from (f)'),
    'h': (X1, 0.18, '(h) sw x \u2190 1, address from (g)'),
}
BOX_W = {'a': 0.24, 'b': 0.24, 'c': 0.24}
BOX_H = 0.088


def bw(name):
    return BOX_W.get(name, 0.37)


def box(ax, name):
    x, y, text = EVENTS[name]
    w = bw(name)
    ax.add_patch(FancyBboxPatch((x - w / 2, y - BOX_H / 2), w, BOX_H,
                                boxstyle='round,pad=0.004,rounding_size=0.012',
                                linewidth=0.8, edgecolor='#444444', facecolor='white', zorder=3))
    ax.text(x - w / 2 + 0.012, y, text, ha='left', va='center', family='monospace',
            fontsize=7, zorder=4, color='#444444' if name == 'b' else 'black')


def edge(name, side):
    x, y, _ = EVENTS[name]
    return (x + bw(name) / 2, y) if side == 'right' else (x - bw(name) / 2, y)


def arc(ax, src, dst, side, rad, color, ls='-', lw=1.0, label=None):
    p0, p1 = edge(src, side), edge(dst, side)
    a = FancyArrowPatch(p0, p1, connectionstyle='arc3,rad=%.3f' % rad,
                        arrowstyle='-|>', mutation_scale=8, color=color, linestyle=ls,
                        linewidth=lw, shrinkA=1.5, shrinkB=1.5, zorder=2)
    ax.add_patch(a)
    if label:
        # the apex of matplotlib's arc3 curve, computed in display coordinates
        t = ax.transData
        (x0, y0), (x1, y1) = t.transform(p0), t.transform(p1)
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        ax_, ay_ = mx + 0.5 * rad * (y1 - y0), my - 0.5 * rad * (x1 - x0)
        lx, ly = t.inverted().transform((ax_, ay_))
        ax.text(lx, ly, label, color=color, fontsize=7, ha='center', va='center', zorder=5,
                bbox=dict(boxstyle='round,pad=0.12', facecolor='white', edgecolor='none'))


def straight(ax, src, dst, color, label, t):
    left_to_right = EVENTS[src][0] < EVENTS[dst][0]
    p0 = edge(src, 'right' if left_to_right else 'left')
    p1 = edge(dst, 'left' if left_to_right else 'right')
    a = FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=8, color=color, linewidth=1.0,
                        shrinkA=1.5, shrinkB=1.5, zorder=2)
    ax.add_patch(a)
    lx, ly = p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])
    ax.text(lx, ly, label, color=color, fontsize=7, ha='center', va='center', zorder=4,
            bbox=dict(boxstyle='square,pad=0.12', facecolor='white', edgecolor='none'))


def fig_new1(title=None, out='fig_new1.png'):
    style()
    fig, ax = plt.subplots(figsize=(WIDTH - 0.22, 2.9))
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.12)
    ax.set_xlim(-0.10, 1.03)
    ax.set_ylim(0.10, 1.0)
    ax.axis('off')
    ax.text(X0 - bw('a') / 2, 0.985, 'Hart 0', fontsize=9, ha='left', va='center')
    ax.text(X1 - bw('d') / 2, 0.985, 'Hart 1', fontsize=9, ha='left', va='center')
    for n in EVENTS:
        box(ax, n)
    right = X1 + bw('d') / 2
    # preserved program order, labelled by rule
    arc(ax, 'a', 'c', 'left', 0.55, PPO, label='4')
    arc(ax, 'e', 'f', 'right', -0.70, PPO, label='10')
    arc(ax, 'e', 'g', 'right', -0.95, PPO, label='12')
    arc(ax, 'g', 'h', 'right', -0.70, PPO, label='9')
    # rule L and the edge that closes the cycle
    arc(ax, 'd', 'f', 'right', -1.45, RULE_L, ls=(0, (4, 2)), label='rule L')
    arc(ax, 'd', 'h', 'right', -1.25, CLOSE, ls=(0, (1.2, 1.4)), lw=1.6, label='needed')
    # reads-from across harts
    straight(ax, 'h', 'a', RF, 'rf', 0.22)
    straight(ax, 'c', 'd', RF, 'rf', 0.78)
    handles = [Line2D([], [], color=PPO, lw=1.0, label='preserved program order (rule)'),
               Line2D([], [], color=RF, lw=1.0, label='reads from'),
               Line2D([], [], color=RULE_L, lw=1.0, ls=(0, (4, 2)), label='added by rule L'),
               Line2D([], [], color=CLOSE, lw=1.6, ls=(0, (1.2, 1.4)),
                      label='forced by the operational model')]
    fig.legend(handles=handles, loc='lower center', ncols=2, bbox_to_anchor=(0.5, -0.02),
               handlelength=2.2, columnspacing=2.0)
    if title:
        fig.text(0.0, 1.06, title, fontsize=9, ha='left', va='bottom')
    fig.savefig(HERE / out)
    return fig


# ----------------------------------------------------------------------
# Figure 2: disagreement with the operational model
def load(kind):
    p = RES / ('search-%s.jsonl' % kind)
    fh = open(p) if p.exists() else gzip.open(str(p) + '.gz', 'rt')
    return [json.loads(l) for l in fh]


def fig_results(title=None, out='fig_results.png'):
    style()
    F, K, R = load('family'), load('family4'), load('random')
    models = [('ax', 'RVWMO'), ('axL', '+ rule L (manual)'), ('axP', '+ rule P (paths)'),
              ('axS', '+ rule C (closure)')]

    def n(recs, x):
        return sum(1 for r in recs if set(r['sets'][x]) != set(r['sets']['opM']))

    amo_tests = [r for r in R if set(r['sets']['opMx']) != set(r['sets']['opM'])]
    rest = [r for r in R if set(r['sets']['opMx']) == set(r['sets']['opM'])]
    segs = [('family F', '#4C72B0', None, lambda x: n(F, x)),
            ('family K', '#9DB5D9', None, lambda x: n(K, x)),
            ('random', '#5A5A5A', None, lambda x: n(rest, x)),
            ('random, AMO commit', 'white', '////', lambda x: n(amo_tests, x))]
    fig, ax = plt.subplots(figsize=(WIDTH - 0.12, 2.25), layout='constrained')
    ys = list(range(len(models)))[::-1]
    total_max = 0
    for (key, lab), y in zip(models, ys):
        left = 0
        for name, col, hatch, fn in segs:
            v = fn(key)
            if v:
                ax.barh(y, v, left=left, height=0.56, color=col, edgecolor='#333333',
                        linewidth=0.6, hatch=hatch)
            left += v
        total_max = max(total_max, left)
        ax.text(left + 18, y, '{:,}'.format(left), va='center', ha='left', fontsize=8)
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for _, lab in models], fontsize=8)
    ax.set_xlim(0, total_max * 1.12)
    ax.set_ylim(-0.6, len(models) - 0.4)
    ax.set_xlabel('tests whose final states differ from the operational model')
    ax.tick_params(axis='y', length=0)
    handles = [Patch(facecolor=c, edgecolor='#333333', hatch=h, linewidth=0.6, label=nm)
               for nm, c, h, _ in segs]
    fig.legend(handles=handles, loc='outside lower center', ncols=4, columnspacing=1.4)
    if title:
        ax.set_title(title, fontsize=9, loc='left')
    fig.savefig(HERE / out)
    return fig


POST_TITLES = {
    'new1': 'Rule L orders (d) before (f), but only an edge from (d) to (h) closes the cycle',
    'results': 'Only the closure rule leaves no mixed-size disagreement',
}

if __name__ == '__main__':
    for f in (fig_new1(), fig_new1(POST_TITLES['new1'], 'fig_new1_post.png'),
              fig_results(), fig_results(POST_TITLES['results'], 'fig_results_post.png')):
        plt.close(f)
