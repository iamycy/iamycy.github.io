---
layout: archive
title: "Software Updates"
permalink: /software/
author_profile: true
---

Releases of my PyPI packages, newest first.

{% comment %}
The data comes from scripts/update_releases.py.
Release notes are untrusted, so the release_notes filter (_plugins/release_notes.rb) renders them; it also demotes their headings, gives them no ids, and links bare URLs as GitHub does.
mathjax_ignore stops MathJax, which has its own link commands, from reading them.
The outer div keeps kramdown from parsing the rendered notes a second time.
Every page of releases is in this one document, and _sass/_custom.scss shows one at a time.
{% endcomment %}
{% assign per_page = 10 %}
{% assign page_count = site.data.releases.size | plus: per_page | minus: 1 | divided_by: per_page %}
<div class="releases">
{% for n in (1..page_count) %}
{% assign skipped = n | minus: 1 | times: per_page %}
<section class="releases__page" id="page-{{ n }}">
{% for release in site.data.releases limit: per_page offset: skipped %}
<article>
<h2><a href="{{ release.url | escape }}">{{ release.package }} {{ release.version | escape }}</a></h2>
<p>{{ release.date }}</p>
{% if release.notes.size > 0 %}
<details class="release-notes mathjax_ignore">
<summary>Release notes</summary>
{{ release.notes | release_notes: release.package }}
</details>
{% endif %}
</article>
{% endfor %}
<nav class="releases__pager" aria-label="Pages">Page:
{% for m in (1..page_count) %}{% if m == n %}<strong>{{ m }}</strong>{% else %}<a href="#page-{{ m }}">{{ m }}</a>{% endif %} {% endfor %}
</nav>
</section>
{% endfor %}
</div>
