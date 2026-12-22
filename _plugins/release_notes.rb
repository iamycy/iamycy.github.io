# frozen_string_literal: true

# The "release_notes" Liquid filter, which renders untrusted release notes
# like the rest of the site's Markdown, but without letting them add markup,
# and with the parts of GitHub's Markdown that release notes use.

require "cgi"
require "kramdown-parser-gfm"

module Kramdown
  module Parser
    # GFM with raw HTML, attribute lists, {::...} extensions, footnotes,
    # abbreviations and math left as literal text.
    class ReleaseNotes < GFM
      # Attribute lists at the start of list items bypass the parsers below.
      LIST_ITEM_IAL = /(?!)/.freeze
      LIST_ITEM_IAL_CHECK = /^\s*?\n/.freeze
      TASK_BOX = /\A\s*\[[ x]\]\s+/i.freeze
      # A bare URL, maybe with balanced parentheses.
      BARE_URL = %r{https?://(?:[^\s<>()\[\]`]|\([^\s<>()\[\]`]*\))+}.freeze
      OWNERS = %w[yoyolicoris yoyololicon].freeze # the current name and the old one

      define_parser(:bare_url, BARE_URL, "https?://")
      define_parser(:github_math, /\$`([^`]+)`\$/, "\\$`")

      def initialize(source, options)
        super
        @span_parsers.unshift(:bare_url, :github_math)
      end

      # Taking the URL whole keeps a "_" in it from starting emphasis.
      def parse_bare_url
        url = @src.matched.sub(/[.,;:!?*_'"]+\z/, "")
        @src.pos += url.bytesize
        inside_link = [@tree, *@stack.map(&:first)].any? { |el| %i[a img].include?(el&.type) }
        return add_text(url) if inside_link

        link = Element.new(:a, nil, { "href" => url })
        add_text(link_label(url), link)
        @tree.children << link
      end

      # GitHub's $`...`$ math is shown as code.
      def parse_github_math
        @src.pos += @src.matched_size
        @tree.children << Element.new(:codespan, @src[1], nil, codespan_delimiter: "`")
      end

      # The parsers stay registered, as the table parser asks for span HTML by name.
      def refuse_block
        false
      end
      alias parse_block_html refuse_block
      alias parse_block_extensions refuse_block
      alias parse_footnote_definition refuse_block
      alias parse_abbrev_definition refuse_block
      alias parse_block_math refuse_block

      def take_literally
        add_text(@src.getch)
      end
      alias parse_span_html take_literally
      alias parse_span_extensions take_literally
      alias parse_footnote_marker take_literally
      alias parse_inline_math take_literally

      # "[^1]: text" would otherwise become a link definition and vanish.
      def parse_link_definition
        @src[1].start_with?("^") ? false : super
      end

      # GFM adds task list checkboxes as raw HTML, so build them as elements.
      def parse_list
        Kramdown.instance_method(:parse_list).bind(self).call
        list = @tree.children.reverse.find { |child| %i[ul ol].include?(child.type) }
        list.children.each do |item|
          paragraph = item.children.first
          next unless paragraph&.type == :p
          next unless (box = paragraph.children.first.value.slice!(TASK_BOX))

          attr = { "type" => "checkbox", "class" => "task-list-item-checkbox", "disabled" => "disabled" }
          attr["checked"] = "checked" if box.match?(/x/i)
          paragraph.children.unshift(Element.new(:html_element, "input", attr, category: :span))
          item.attr["class"] = "task-list-item"
          list.attr["class"] = "task-list"
        end
        true
      end

      private

      # Shortens pull request, issue and compare URLs the way GitHub displays them.
      def link_label(url)
        case url
        when %r{\Ahttps://github\.com/([^/]+)/([^/]+)/(?:pull|issues)/(\d+)\z}
          owner, repo, number = Regexp.last_match.captures
          ours = OWNERS.include?(owner.downcase) && repo.casecmp?(@options[:release_package])
          "#{"#{owner}/#{repo}" unless ours}##{number}"
        when %r{\Ahttps://github\.com/[^/]+/[^/]+/compare/([^/?#]+)\z}
          Regexp.last_match(1).sub("...", "…") # as the site's typography writes it
        else
          url
        end
      end
    end
  end
end

module Kramdown
  module Converter
    # jemoji re-reads each text node containing an emoji as HTML, so a literal "<"
    # there would become a tag again. Giving every "<" its own node prevents that.
    class ReleaseNotesHtml < Html
      LESS_THAN = "<span>&lt;</span>"

      def convert_text(el, _indent)
        # Unlike Html, escape every "&", so that no reference can stand for "<".
        escape_html(el.value).gsub("&lt;", LESS_THAN)
      end

      def convert_entity(el, indent)
        el.value.char == "<" ? LESS_THAN : super
      end
    end
  end
end

module Jekyll
  module ReleaseNotesRenderer
    # Anything else, header ids included, is dropped.
    ALLOWED_ATTRIBUTES = {
      a: %w[href title],
      img: %w[src alt title],
      codeblock: %w[class],
      html_element: %w[type class disabled checked],
      ul: %w[class],
      li: %w[class],
    }.freeze
    URL_ATTRIBUTES = { a: "href", img: "src" }.freeze
    SAFE_SCHEMES = %w[http https mailto].freeze
    # Code blocks in these languages are turned into diagrams by assets/js/_main.js.
    SCRIPT_RENDERED = %w[mermaid plotly].freeze
    # Keeps note headings below the entry title.
    HEADING_LEVELS = { 1 => 3, 2 => 3, 3 => 4 }.freeze
    # The first line of a GitHub alert, after its ">".
    ALERT = /\A\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\][ \t]*(?=\n|\z)/i.freeze

    class << self
      def render(markdown, package, site_config)
        # Fills in the site's kramdown settings the way Jekyll does.
        Jekyll::Converters::Markdown::KramdownParser.new(site_config)
        options = Kramdown::Options.merge(site_config["kramdown"].merge("auto_ids" => false))
        options[:release_package] = package.to_s
        root, = Kramdown::Parser::ReleaseNotes.parse(markdown, options)
        clean(root)
        Kramdown::Converter::ReleaseNotesHtml.convert(root, options).first
      end

      private

      def clean(element, inside_link = false)
        inside_link ||= element.type == :a
        element.attr.select! { |name, _| ALLOWED_ATTRIBUTES.fetch(element.type, []).include?(name) }
        case element.type
        when :header
          level = element.options[:level]
          element.options[:level] = HEADING_LEVELS.fetch(level, level)
        when :codeblock
          clean_language(element)
        when :blockquote
          label_alert(element)
        end

        element.children = element.children.flat_map do |child|
          clean(child, inside_link)
          next child.children if child.type == :a && inside_link

          name = URL_ATTRIBUTES[child.type]
          next child unless name

          if (url = safe_url(child.attr[name]))
            child.attr[name] = url
            child
          elsif child.type == :a
            child.children # keep the link text only
          else
            Kramdown::Element.new(:text, child.attr["alt"].to_s)
          end
        end
      end

      # "> [!NOTE]" becomes a bold "Note:".
      def label_alert(quote)
        paragraph = quote.children.first
        text = paragraph.children.first if paragraph&.type == :p
        return unless text&.type == :text && (alert = ALERT.match(text.value))
        # The tag must be alone on its line.
        return if alert.post_match.empty? && ![nil, :br].include?(paragraph.children[1]&.type)

        label = Kramdown::Element.new(:strong)
        label.children << Kramdown::Element.new(:text, "#{alert[1].capitalize}:")
        text.value = alert.post_match
        paragraph.children.unshift(label)
      end

      def clean_language(element)
        return unless (language = element.options[:lang])

        language = language[/\A[^?]*/] # no Rouge lexer options
        if SCRIPT_RENDERED.include?(language)
          element.options.delete(:lang)
          element.attr.delete("class")
        else
          element.options[:lang] = language
        end
      end

      # The URL to write out, or nil if its scheme is not allowed.
      # Every "&" is escaped, so the browser reads exactly the string checked here.
      def safe_url(value)
        url = CGI.unescapeHTML(value.to_s)
        # Browsers skip leading controls and spaces, and tabs and newlines anywhere.
        compact = url.delete("\t\n\r").sub(/\A[\x00-\x20]+/, "")
        scheme = compact[/\A([a-z][a-z0-9+.\-]*):/i, 1]
        return if scheme && !SAFE_SCHEMES.include?(scheme.downcase)

        url.gsub("&", "&amp;")
      end
    end
  end

  module ReleaseNotesFilter
    # Takes the notes as an array of lines, and the package whose "#123" links need no prefix.
    def release_notes(lines, package)
      ReleaseNotesRenderer.render(Array(lines).join("\n"), package, @context.registers[:site].config)
    end
  end
end

Liquid::Template.register_filter(Jekyll::ReleaseNotesFilter)
