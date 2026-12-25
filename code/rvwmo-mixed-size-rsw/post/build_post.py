"""Assemble the post (post/index.html) from its parts, the paper's numbers and its figures.

Numbers come from ../paper/numbers.tex and ../paper/summary.json (make_tables.py), charts from
../paper/fig_*_post.png (make_figures.py), embedded as base64 so that the page is one file.
The script fails if the page contains an em or en dash, or a placeholder that was not filled.
"""
import base64
import html
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent / 'paper'


def macros():
    out = {}
    for line in (PAPER / 'numbers.tex').read_text().splitlines():
        m = re.match(r'\\newcommand\{\\(\w+)\}\{(.*)\}$', line)
        if m:
            out[m.group(1)] = m.group(2).replace('{,}', ',')
    return out


def fig(name, alt, caption):
    data = base64.b64encode((PAPER / ('%s.png' % name)).read_bytes()).decode()
    src = 'data:image/png;base64,' + data
    return ('<figure><img id="%s" src="%s" alt="%s"><figcaption>%s</figcaption>'
            '<div class="figtools"><button data-copy="%s" onclick="copyImg(\'%s\')">Copy image</button>'
            '<a href="%s" download="%s.png">Download PNG</a></div></figure>'
            % (name, src, html.escape(alt), caption, name, name, src, name))


def table(head, rows, caption, cls=''):
    th = ''.join('<th>%s</th>' % h for h in head)
    body = ''.join('<tr>' + ''.join('<td>%s</td>' % c for c in r) + '</tr>' for r in rows)
    return ('<div class="tablewrap"><table class="%s"><thead><tr>%s</tr></thead><tbody>%s</tbody></table></div>'
            '<div class="tcap">%s</div>' % (cls, th, body, caption))


def main():
    mac = macros()
    S = json.load(open(PAPER / 'summary.json'))
    N, D, F = S['N'], S['D'], S['R_fix']
    n = lambda x: '{:,}'.format(x)
    names = {'F': 'Structured family', 'K': 'Two mixed-size pairs', 'R': 'Random'}
    rows = [[names[k], n(N[k]), n(D[k + ':ax']), n(D[k + ':axL']), n(D[k + ':axP']), n(D[k + ':axS']),
             n(D[k + ':opR'])] for k in ['F', 'K', 'R']]
    rows.append(['Random, AMO commit relaxed', n(N['R']), n(F['ax']), n(F['axL']), n(F['axP']), n(F['axS']), ''])
    t_results = table(['Tests', 'Number', 'RVWMO', 'Manual\'s rule', 'Paths', 'Closure', 'rmem 2021'], rows,
                      'Number of tests on which a model allows a different set of final states from the '
                      'operational machine (2018 semantics). The last column compares the 2021 machine with '
                      'the 2018 one. The last row compares with a machine in which a store may commit before '
                      'an older AMO has read its data register.')
    dossier = [
        ['The manual\'s rule misses NEW-1, also iterated', 'A',
         'Explicit global order for the axioms; argument over the machine\'s transitions; both models agree'],
        ['Following paths misses NEW-2', 'A', 'Same kind of proof; both models agree'],
        ['The closure rule changes nothing when overlapping accesses have equal footprints', 'A',
         'Proof by moving loads; no change on any of the %s official tests that the checker handles'
         % mac['ValAxCompared']],
        ['The machine enforces the closure rule', 'B',
         'Rule-by-rule argument; no counterexample in %s generated tests' % mac['NAll']],
        ['The closure rule matches the machine on mixed-size tests', 'M',
         'Identical sets of final states on all %s generated tests, apart from the %s AMO tests'
         % (mac['NAll'], mac['RAmo'])],
        ['The machine forbids AMO-1', 'B',
         'Commit condition 10 of the appendix, the Sail AMO, rmem\'s commit check; our machine'],
        ['rmem since 2021 allows the manual\'s third test', 'B',
         'rmem commits 9ffc32f and 32ee498; our reimplementation of both versions'],
        ['Our models match the reference tools', 'M',
         '%s tests against herd\'s recorded results, %s against rmem\'s' % (mac['ValAxSame'], mac['ValFlatMSame'])],
    ]
    t_dossier = table(['Claim', 'Status', 'How it is checked'], dossier, '', cls='dossier')

    page = (HERE / 'template_head.html').read_text() + (HERE / 'body.html').read_text() + \
        (HERE / 'template_tail.html').read_text()
    page = page.replace('{{FIG_NEW1}}', fig(
        'fig_new1_post', 'Execution diagram of NEW-1 with its edges of preserved program order and reads-from',
        'NEW-1. The 4-byte load (e) reads the upper bytes of y from the initial state, as the 8-byte load (d) '
        'does. The manual\'s rule adds only the edge from (d) to (f); the cycle through (h), (a), (c) and (d) '
        'closes only with an edge from (d) to (h), which the operational machine enforces.'))
    page = page.replace('{{FIG_RESULTS}}', fig(
        'fig_results_post', 'Number of generated tests on which each axiomatic variant disagrees with the machine',
        'Tests whose final states differ between each version of the axioms and the operational machine, by '
        'family. Hatched: random tests explained by the AMO commit condition, which no mixed-size rule can fix.'))
    page = page.replace('{{TABLE_RESULTS}}', t_results).replace('{{TABLE_DOSSIER}}', t_dossier)
    for k, v in mac.items():
        page = page.replace('{' + k + '}', v)
    body = re.sub(r'<(table|pre|ol|figure|script|style|header)[\s\S]*?</\1>', ' ', page)
    body = re.sub(r'<[^>]+>', ' ', re.search(r'<main>([\s\S]*)</main>', body).group(1))
    words = len(html.unescape(body).split())
    page = page.replace('{{READING}}', str(round(words / 238)))
    left = re.findall(r'\{\{?[A-Za-z]+\}?\}', page)
    if left:
        raise SystemExit('unfilled placeholders: %s' % sorted(set(left)))
    text = html.unescape(re.sub(r'<[^>]+>', ' ', page))
    if '\u2014' in page or '\u2013' in page or '\u2014' in text or '\u2013' in text:
        raise SystemExit('em or en dash in the page')
    (HERE / 'index.html').write_text(page)
    print('post/index.html: %d words of body, %d min, %.2f MB' % (words, round(words / 238), len(page) / 1e6))


if __name__ == '__main__':
    main()
