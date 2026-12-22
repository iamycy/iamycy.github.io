---
layout: archive
title: "Demos"
permalink: /demos/
author_profile: true
---

{% include base_path %}

Audio examples and interactive demos for my papers, newest first.

{% comment %}Lists every publication that has demo_links in its front matter.{% endcomment %}
{% for post in site.publications reversed %}
{% unless post.demo_links %}{% continue %}{% endunless %}
<h2>{{ post.title }}</h2>
<p><i>{{ post.venue }}</i>, {{ post.date | date: "%Y" }}.<br>{{ post.demo_summary }}</p>
<p>{% for link in post.demo_links %}<a href="{{ link.url }}">{% if link.url contains "huggingface.co/" %}<span aria-hidden="true">🤗</span> {% elsif link.url contains "github.com/" %}<i class="fab fa-github" aria-hidden="true"></i> {% endif %}{{ link.label }}</a> · {% endfor %}<a href="{{ base_path }}{{ post.url }}">Paper details</a></p>
{% endfor %}
