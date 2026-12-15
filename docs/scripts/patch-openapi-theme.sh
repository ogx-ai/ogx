#!/bin/bash
# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

# Patches for docusaurus-theme-openapi-docs to support multiple SDK code
# samples (OpenAI, Anthropic, Google) as separate language tabs.
#
# Each patch rewrites the compiled theme JS (postinstall). Patches 1-4 are
# REQUIRED: the shipped site crashes without them (most notably patch 1 —
# without the variants guard, endpoints that only carry SDK code samples
# crash with "can't access property 'map', e.variants is undefined").
# Patches 5-6 target an older code shape (the defaultLang logic) that the
# 5.2.0 theme replaced with resolveOuterLanguageFromPersistedTab, which
# already falls back safely; they apply only if that older shape is present.
#
# The script exits non-zero when a required patch cannot be applied, so a
# future theme bump that changes the anchor text fails the build instead of
# silently shipping an unpatched theme (the old script printed "Patched"
# even when its string replace matched nothing).

SNIPPETS="node_modules/docusaurus-theme-openapi-docs/lib/theme/ApiExplorer/CodeSnippets/index.js"
TABS="node_modules/docusaurus-theme-openapi-docs/lib/theme/ApiExplorer/CodeTabs/index.js"
[ ! -f "$SNIPPETS" ] && exit 0

SNIPPETS="$SNIPPETS" TABS="$TABS" python3 << 'PYEOF'
import os
import sys

snippets_path = os.environ["SNIPPETS"]
tabs_path = os.environ["TABS"]

def load(path):
    with open(path) as f:
        return f.read()

def save(path, content):
    with open(path, "w") as f:
        f.write(content)

def patch(path, name, old, new, marker, required):
    content = load(path)
    if marker in content:
        print(f"already patched: {name}")
        return
    if old not in content:
        msg = f"anchor not found: {name}"
        if required:
            print(f"ERROR: {msg} (required patch) — theme code shape changed?")
            sys.exit(1)
        print(f"SKIP: {msg} (optional, older code shape)")
        return
    content = content.replace(old, new)
    if marker not in content:
        print(f"ERROR: {name} applied but marker missing")
        sys.exit(1)
    save(path, content)
    print(f"patched: {name}")

S = snippets_path
T = tabs_path

# 1. REQUIRED. Guard the generated-snippets (variants) section: skip when the
#    language has no postman variants (custom SDK tabs only). Without this,
#    lang.variants.map crashes on endpoints that only have SDK code samples.
patch(S, "variants guard",
"""          !(hideGeneratedSnippets && lang.samples?.length) &&
            react_1.default.createElement(
              CodeTabs_1.default,""",
"""          !(hideGeneratedSnippets && lang.samples?.length) &&
            !!lang.variants &&
            react_1.default.createElement(
              CodeTabs_1.default,""",
"!!lang.variants &&",
required=True)

# 2. REQUIRED. Hide language tabs that have no content (no x-codeSamples and
#    no postman variants). Custom SDK tabs only appear on endpoints that
#    include their code samples.
patch(S, "hide empty language tabs",
"      mergedLangs.map((lang) => {",
"      mergedLangs.filter((lang) => lang.samples || (lang.variants && lang.variants.length > 0)).map((lang) => {",
".filter((lang) => lang.samples",
required=True)

# 3. REQUIRED. Fix CodeTabs crash when clicking a language tab without
#    postman variants. The click handler assumes all languages have a
#    variants array, which is not true for custom entries.
patch(T, "tab click guard",
"""        newLanguage = languageSet.filter(
          (lang) => lang.language === newTabValue
        )[0];
        action.setSelectedVariant(newLanguage.variants[0].toLowerCase());
        action.setSelectedSample(newLanguage.sample);""",
"""        newLanguage = languageSet.filter(
          (lang) => lang.language === newTabValue
        )[0];
        if (newLanguage.variants) { action.setSelectedVariant(newLanguage.variants[0].toLowerCase()); }
        action.setSelectedSample(newLanguage.sample);""",
"if (newLanguage.variants)",
required=True)

# 4. REQUIRED. When a language tab has exactly one code sample, render the
#    code block directly instead of wrapping it in a redundant inner tab.
patch(S, "single sample shortcut",
"""          lang.samples &&
            react_1.default.createElement(
              CodeTabs_1.default,
              {
                className: "openapi-tabs__code-container-inner",""",
"""          lang.samples && lang.samples.length === 1 &&
            react_1.default.createElement(
              ApiCodeBlock_1.default,
              {
                language: lang.highlight,
                className: "openapi-explorer__code-block",
                showLineNumbers: true,
              },
              codeSampleCodeText
            ),
          lang.samples && lang.samples.length > 1 &&
            react_1.default.createElement(
              CodeTabs_1.default,
              {
                className: "openapi-tabs__code-container-inner",""",
"lang.samples.length === 1",
required=True)

# 5. OPTIONAL. defaultValue picks the first visible tab. The 5.2.0 theme
#    replaced the defaultLang logic with resolveOuterLanguageFromPersistedTab
#    (safe fallback to langs[0]), so the anchor is normally absent.
patch(S, "defaultValue first visible tab (optional)",
"defaultValue: defaultLang[0]?.language ?? mergedLangs[0].language,",
"defaultValue: defaultLang[0]?.language ?? (mergedLangs.find((l) => l.samples || (l.variants && l.variants.length > 0)) || mergedLangs[0])?.language,",
"mergedLangs.find((l) => l.samples",
required=False)

# 6. OPTIONAL. Initial language state picks the first visible language.
#    Same situation as patch 5 in the 5.2.0 theme.
patch(S, "initial language first visible tab (optional)",
"""  const [language, setLanguage] = (0, react_1.useState)(() => {
    // Return first index if only 1 user-defined language exists
    if (mergedLangs.length === 1) {
      return mergedLangs[0];
    }
    // Fall back to language in localStorage or first user-defined language
    return defaultLang[0] ?? mergedLangs[0];
  });""",
"""  const _firstVisible = mergedLangs.find((l) => l.samples || (l.variants && l.variants.length > 0)) || mergedLangs[0];
  const [language, setLanguage] = (0, react_1.useState)(() => {
    // Return first index if only 1 user-defined language exists
    if (mergedLangs.length === 1) {
      return mergedLangs[0];
    }
    // Fall back to language in localStorage or first visible language
    return defaultLang[0] ?? _firstVisible;
  });""",
"_firstVisible",
required=False)

print("patch-openapi-theme: done")
PYEOF
