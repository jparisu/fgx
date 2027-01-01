"use strict";

/* Minimal Python syntax highlighter: comments, strings, numbers, keywords, calls. */
FGX.highlight = (function () {
  const KEYWORDS = new Set([
    "and", "as", "class", "def", "elif", "else", "except", "False", "for", "from", "if",
    "import", "in", "is", "lambda", "None", "not", "or", "raise", "return", "True", "try", "with",
  ]);
  const TOKEN = new RegExp(
    [
      "(#[^\\n]*)", // 1 comment
      '("""[\\s\\S]*?"""|\'\'\'[\\s\\S]*?\'\'\'|"(?:\\\\.|[^"\\\\\\n])*"|\'(?:\\\\.|[^\'\\\\\\n])*\')', // 2 string
      "\\b(\\d+(?:\\.\\d+)?(?:e[+-]?\\d+)?)\\b", // 3 number
      "\\b([A-Za-z_]\\w*)(?=\\()", // 4 call
      "\\b([A-Za-z_]\\w*)\\b", // 5 word
    ].join("|"),
    "g"
  );

  return function highlight(source) {
    const esc = FGX.ui.escape;
    let html = "";
    let last = 0;
    source.replace(TOKEN, function (match, com, str, num, call, word, offset) {
      html += esc(source.slice(last, offset));
      last = offset + match.length;
      if (com) html += `<span class="tok-com">${esc(com)}</span>`;
      else if (str) html += `<span class="tok-str">${esc(str)}</span>`;
      else if (num) html += `<span class="tok-num">${esc(num)}</span>`;
      else if (call) html += KEYWORDS.has(call) ? `<span class="tok-kw">${call}</span>` : `<span class="tok-fn">${call}</span>`;
      else if (word && KEYWORDS.has(word)) html += `<span class="tok-kw">${word}</span>`;
      else html += esc(match);
      return match;
    });
    return html + esc(source.slice(last));
  };
})();
