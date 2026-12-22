# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Chin-Yun Yu's personal academic site (https://iamycy.github.io), a Jekyll site built on the [Academic Pages](https://github.com/academicpages/academicpages.github.io) template (itself derived from Minimal Mistakes).
It is built with Jekyll 4 and deployed to GitHub Pages by the `.github/workflows/jekyll.yml` Actions workflow; there is no test suite or linter.

## Branches and remotes

- `deploy`: the site's real content (posts, publications, talks, CV, config).
  Work here.
- The `upstream` remote is the template (`academicpages/academicpages.github.io`).
  Sync it with `scripts/sync-upstream.sh`, which first runs `git pull` for the current branch, then merges `upstream/master` into it.
  For the paths listed in its `PERSONAL` array (config, about/CV pages, navigation, analytics, and the content collections), it always keeps our version, and it drops upstream's sample files there.
  Don't use a plain `git merge upstream/master`: it conflicts on those files and silently adds sample publications to the site.
  If another customised file starts conflicting, add it to `PERSONAL`.
  A path we deleted can go in `PERSONAL` too, and it stays deleted (e.g. `.github/workflows/scrape_talks.yml`, the template's talk-map scraper, which this site doesn't use: `talkmap_link: false`).
  Before committing, the script lists the upstream commits that touch theme files (JS, SCSS, layouts, includes, `package.json`, `Gemfile`) with a diffstat, and asks for confirmation.
  Answering no aborts the merge.
  Run it from an interactive terminal; otherwise it leaves the merge uncommitted.
  Read that list: upstream changes theme behaviour without conflicts (e.g. removing FitVids broke the music page's video embeds).
  Run `bundle install` after a sync in case the `Gemfile` changed.
- Deployment: `.github/workflows/jekyll.yml` minifies the JS, builds the site and deploys it on every push to `deploy`.
  The repository's Settings > Pages > Source must be "GitHub Actions".
  The older "Deploy from a branch" build cannot build this site, because its Jekyll 3 Sass compiler rejects the theme's `math.div`.
  Upstream's copy of the workflow triggers on `master`; ours must stay on `deploy`.

## Commands

```bash
bundle install                                # Ruby deps (Gemfile.lock is gitignored)
bundle exec jekyll serve -l -H localhost      # preview at localhost:4000 with live reload
bundle exec jekyll build                      # one-off build into _site/
docker compose up                             # same, in Docker (uses _config.yml,_config_docker.yml)
```

- `--future` also renders future-dated posts.
  `_config.yml` has `future: false`, so `_posts/2199-01-01-future-post.md` is hidden on purpose.
- `npm run build:js` generates `assets/js/main.min.js` from `assets/js/_main.js`, `theme.js` and the plugins (needs `npm install`).
  The file is gitignored and the deploy workflow builds its own copy.
  For a local preview, run this once in a fresh clone and again after a sync or an edit to the theme JS; without the file, the theme toggle, menu, Mermaid and Plotly don't work.
  The source JS is excluded from the Jekyll build, so only the minified file ships.

## Content model

Content is driven by Jekyll collections declared in `_config.yml` (`publications`, `talks`, `teaching`, `portfolio`, `music`).
Per-collection layout defaults are set there too: `talks` uses the `talk` layout and everything else uses `single`.
Each collection is listed by a page in `_pages/` (such as `publications.html` or `talks.html`), and the header menu is `_data/navigation.yml`.

- **Publications** (`_publications/YYYY-M-D-slug.md`): front matter has `collection: publications`, `category` (one of `books`, `manuscripts`, `conferences`, which map to headings via `publication_category` in `_config.yml`), `permalink`, `date`, `venue`, `paperurl` and `citation` (HTML-escaped).
  The abstract is the body.
- **Talks** (`_talks/`): `collection: talks`, `type`, `venue`, `date`, `location`, `permalink`.
  YouTube embeds are raw `<iframe>`s in the body.
- **Posts** (`_posts/YYYY-MM-DD-slug.md`): set an explicit `permalink: /posts/YYYY/MM/DD/slug/` and `tags`.
  Images for a post go in `images/<slug>/`.
  Downloadable files go in `files/`.
- **Music** is a single hand-written page (`_pages/music.md`), not a `_music/` directory.
- `markdown_generator/` has notebooks and scripts for generating publication and talk markdown from TSV or BibTeX.
  They are optional.

## Generated pages and release data

- **Demos** (`_pages/demos.md`, `/demos/`) lists every publication that has `demo_links` (a list of `label` and `url`) and `demo_summary` in its front matter.
  Add those two fields to a publication to show it there.
- **Software Updates** (`_pages/releases.md`, `/software/`) renders `_data/releases.json`.
  Don't edit that file by hand: `scripts/update_releases.py` generates it from PyPI and GitHub releases.
  Add packages to `PACKAGES` in the script.
  Run it locally with `python3 scripts/update_releases.py`; set `GITHUB_TOKEN` if GitHub rate-limits it.
- `.github/workflows/releases.yml` runs the script weekly.
  If the data changed, the bot commits to `deploy` and starts the deploy workflow itself, because its push doesn't trigger it.
  Pull before pushing.
- Release notes are untrusted text (PR titles included), so render them only with the `release_notes` filter from `_plugins/release_notes.rb`, never `markdownify`.
  The filter shows raw HTML as text, drops unsafe link schemes, links bare URLs and handles GitHub math and alerts.
  It also splits `<` into its own element, because `jemoji` re-reads text containing an emoji as HTML.
  Restart `jekyll serve` after editing a plugin.
- The CV page embeds the PDF that the separate `cv` repository publishes at https://yoyolicoris.github.io/cv/cv.pdf.

## Math and rendering

MathJax 4 is loaded on every page from `_includes/footer/custom.html`.
Kramdown processes the markdown first, so inline math in posts is written `\\(...\\)` (double backslash) and display math as `$$ ... $$` on its own lines.
Follow the existing posts' style.

The theme JS (`assets/js/_main.js`) renders fenced ` ```mermaid ` blocks as diagrams and ` ```plotly ` blocks (JSON with `data` and `layout`) as interactive charts.
It loads each library from a CDN only on pages that use it, and redraws Plotly charts when the light/dark theme changes.

Site-wide head and analytics customisations go in `_includes/head/custom.html` and `_includes/analytics-providers/custom.html` (Google Analytics, `provider: "custom"`), not in the theme's core includes.
Styles are SCSS in `_sass/`.
Put site-specific style overrides in `_sass/_custom.scss` (imported last from `assets/css/main.scss` and listed in `PERSONAL`), not in the theme's own SCSS files.
It currently makes YouTube iframes responsive, because upstream removed FitVids (#3151).
The `width="16" height="9"` embeds in `_pages/music.md` rely on this rule.
It also sets the release note heading sizes and the Software Updates pager, which switches pages with CSS only.

## Generated / ignored

`_site/`, `.sass-cache/`, `vendor/`, `.bundle/`, `node_modules/` and `Gemfile.lock` are build artifacts and gitignored.
Don't edit `_site/`.
