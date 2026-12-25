"""Generate README.md, papers.bib and the site from papers.toml.

    python tools/build.py              # write README.md and papers.bib
    python tools/build.py --check      # fail if they are out of date, or a file is missing
    python tools/build.py --site _site # also build the site into _site/
"""

from __future__ import annotations

import html
import shutil
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "https://github.com/lorebrada/research"
SITE = "https://lorebrada.github.io/research/"
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]

INTRO = (
    "Papers I've written with Lorenzo Tettamanti on the theory of serving LLMs and on the RISC-V "
    "memory model. Each one takes an open question, from a recent paper or a specification, and "
    "answers it, with proofs and with code that checks "
    "the numbers. We wrote them outside any university and nobody has refereed them yet, so please "
    "read them as preprints. If you find a mistake, open an issue or write to me at "
    "lorenzolollobrada@gmail.com."
)


def load() -> list[dict]:
    with open(ROOT / "papers.toml", "rb") as fh:
        papers = tomllib.load(fh)["paper"]
    for p in papers:
        for key in ("id", "title", "authors", "date", "date_text", "pages", "bibkey", "summary", "abstract", "figure_alt"):
            if key not in p:
                raise SystemExit(f"{p.get('id', '?')}: missing {key}")
        p["summary"] = " ".join(p["summary"].split())
        p["abstract"] = " ".join(p["abstract"].split())
        p["pdf"] = f"papers/{p['id']}.pdf"
        p["figure"] = f"assets/fig-{p['id']}.png"
        for path in (p["pdf"], p["figure"]) + ((p["code"],) if "code" in p else ()):
            if not (ROOT / path).exists():
                raise SystemExit(f"{p['id']}: {path} does not exist")
    papers.sort(key=lambda p: p["date"], reverse=True)
    return papers


def authors_text(authors: list[str]) -> str:
    return authors[0] if len(authors) == 1 else ", ".join(authors[:-1]) + " and " + authors[-1]


def bibtex(p: dict) -> str:
    year, month = p["date"][:4], MONTHS[int(p["date"][5:7]) - 1]
    title = p["title"].replace("LLM", "{LLM}").replace("KV", "{KV}").replace("NP", "{NP}")
    return (
        f"@misc{{{p['bibkey']},\n"
        f"  author = {{{' and '.join(_bib_name(a) for a in p['authors'])}}},\n"
        f"  title  = {{{title}}},\n"
        f"  year   = {{{year}}},\n"
        f"  month  = {month},\n"
        f"  note   = {{Preprint, {p['pages']} pages}},\n"
        f"  url    = {{{REPO}/blob/main/{p['pdf']}}}\n"
        f"}}"
    )


def _bib_name(name: str) -> str:
    first, last = name.rsplit(" ", 1)
    return f"{last}, {first}"


def readme(papers: list[dict]) -> str:
    out = [
        "# Research",
        "",
        INTRO,
        "",
        f"[![checks]({REPO}/actions/workflows/checks.yml/badge.svg)]({REPO}/actions/workflows/checks.yml)"
        f" &nbsp; The same list as a page: [lorebrada.github.io/research]({SITE})",
    ]
    for p in papers:
        links = [f"[PDF]({p['pdf']})", "[BibTeX](#citing)"]
        if "code" in p:
            links.append(f"[code]({p['code']})")
        out += [
            "",
            "---",
            "",
            f"### [{p['title']}]({p['pdf']})",
            "",
            f"{authors_text(p['authors'])} · {p['date_text']} · {p['pages']} pages · " + " · ".join(links),
            "",
            f'<a href="{p["pdf"]}"><img src="{p["figure"]}" alt="{html.escape(p["figure_alt"])}"></a>',
            "",
            p["summary"],
        ]
    out += [
        "",
        "---",
        "",
        "## Citing",
        "",
        "```bibtex",
        "\n\n".join(bibtex(p) for p in papers),
        "```",
        "",
    ]
    return "\n".join(out)


def site(papers: list[dict], dest: Path) -> None:
    template = (ROOT / "tools" / "site_template.html").read_text()
    cards = []
    for p in papers:
        e = html.escape
        code = f'<a class="btn" href="{REPO}/tree/main/{p["code"]}">Code</a>' if "code" in p else ""
        cards.append(f"""
  <article id="{p['id']}">
    <a class="figure" href="{p['pdf']}"><img src="{p['figure']}" alt="{e(p['figure_alt'])}" loading="lazy"></a>
    <h2><a href="{p['pdf']}">{e(p['title'])}</a></h2>
    <p class="meta">{e(authors_text(p['authors']))} · {e(p['date_text'])} · {p['pages']} pages · preprint, not yet refereed</p>
    <p class="summary">{e(p['summary'])}</p>
    <div class="actions">
      <a class="btn primary" href="{p['pdf']}">PDF</a>
      <button class="btn" type="button" data-toggle="abs-{p['id']}" aria-expanded="false">Abstract</button>
      <button class="btn" type="button" data-toggle="bib-{p['id']}" aria-expanded="false">BibTeX</button>
      {code}
    </div>
    <div class="panel" id="abs-{p['id']}" hidden><p>{e(p['abstract'])}</p></div>
    <div class="panel" id="bib-{p['id']}" hidden><pre>{e(bibtex(p))}</pre><button class="btn copy" type="button">Copy</button></div>
  </article>""")
    page = (
        template.replace("{{INTRO}}", html.escape(INTRO).replace(
            "lorenzolollobrada@gmail.com", '<a href="mailto:lorenzolollobrada@gmail.com">lorenzolollobrada@gmail.com</a>'))
        .replace("{{CARDS}}", "\n".join(cards))
        .replace("{{COUNT}}", str(len(papers)))
    )
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "papers").mkdir(parents=True)
    (dest / "assets").mkdir()
    (dest / "index.html").write_text(page)
    for p in papers:
        shutil.copy(ROOT / p["pdf"], dest / p["pdf"])
        shutil.copy(ROOT / p["figure"], dest / p["figure"])


def main(argv: list[str]) -> int:
    papers = load()
    files = {ROOT / "README.md": readme(papers), ROOT / "papers.bib": "\n\n".join(bibtex(p) for p in papers) + "\n"}
    if "--check" in argv:
        stale = [path.name for path, text in files.items() if not path.exists() or path.read_text() != text]
        if stale:
            print("out of date: " + ", ".join(stale) + " (run python tools/build.py)")
            return 1
        print(f"{len(papers)} papers, README.md and papers.bib up to date")
    else:
        for path, text in files.items():
            path.write_text(text)
        print(f"wrote README.md and papers.bib for {len(papers)} papers")
    if "--site" in argv:
        dest = Path(argv[argv.index("--site") + 1])
        site(papers, dest)
        print(f"site written to {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
