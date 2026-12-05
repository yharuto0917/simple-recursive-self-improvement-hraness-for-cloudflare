package cli

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"sort"
	"strings"
	"unicode/utf8"

	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/api"
)

const (
	// RegistryBeginMarker marks the start of the CLI-managed block in src/tools/registry.ts.
	RegistryBeginMarker = "// BEGIN GENERATED STATIC TOOLS"
	// RegistryEndMarker marks the end of the CLI-managed block in src/tools/registry.ts.
	RegistryEndMarker = "// END GENERATED STATIC TOOLS"

	// SourceCodeHashPrefix is embedded as line 1 of generated src/tools/<toolName>.ts files
	// so `tools mark-graduated` verifies the exact locally graduated code hash instead of trusting remote state.
	SourceCodeHashPrefix = "// Source-Code-Hash: "

	biomeLineWidth = 100
)

// TestGenOptions controls regression test generation for `cf-rsi-harness tools graduate`.
type TestGenOptions struct {
	// IncludeSamples opts into embedding recorded DO invocation samples (with secret/PII filtering).
	// Default false omits live task data and emits safe synthetic/contract tests instead.
	IncludeSamples bool
}

// TestGenStats reports counts of generated, skipped, and redacted samples during test generation.
type TestGenStats struct {
	IncludedSamples int
	SkippedSamples  int
	RedactedSamples int
	UsesCtxInputs   bool
	SyntheticTest   bool
}

type forbiddenCodeRule struct {
	label string
	re    *regexp.Regexp
}

var (
	exportRunFuncRegex        = regexp.MustCompile(`\bexport\s+(async\s+)?function\s+run\s*\(([^)]*)\)`)
	jsIdentifierKeyRegex      = regexp.MustCompile(`\A[A-Za-z_$][A-Za-z0-9_$]*\z`)
	registryImportLineRe      = regexp.MustCompile(`^\s*import\s+\{\s*[A-Za-z_$][A-Za-z0-9_$]*\s*\}\s+from\s+"\.\/([a-z0-9][a-z0-9_-]{0,47})";\s*$`)
	registryPropertyLineRe    = regexp.MustCompile(`^\s*(?:"([a-z0-9][a-z0-9_-]{0,47})"|([a-z0-9][a-z0-9_-]{0,47}))\s*:\s*staticTool_[A-Za-z0-9_]+\s*,?\s*$`)
	dotInputsRegex            = regexp.MustCompile(`\.inputs\b`)
	inputsIdentRegex          = regexp.MustCompile(`\binputs\b`)
	restIdentRegex            = regexp.MustCompile(`\.\.\.\s*([A-Za-z_$][A-Za-z0-9_$]*)`)
	suppressionDirectiveRegex = regexp.MustCompile(`(?i)@(?:ts-ignore|ts-expect-error|ts-nocheck)\b|\bbiome-ignore\b`)
	unicodeEscapeInCodeRegex  = regexp.MustCompile(`\\u(?:[0-9a-fA-F]{4}|\{[0-9a-fA-F]+\})`)
	importTokenRegex          = regexp.MustCompile(`\bimport\b`)
	reExportRegex             = regexp.MustCompile(`\bexport\s+(?:\*(?:\s+as\s+[A-Za-z_$][A-Za-z0-9_$]*)?|\{[^}]*\})\s*from\b`)
	computedCallRegex         = regexp.MustCompile(`\]\s*(?:\?\.\s*)?(?:\(|` + "`" + `)`)
	closingParenCallRegex     = regexp.MustCompile(`\]\s*(?:\)\s*)+(?:\?\.\s*)?(?:\(|` + "`" + `)`)
	forbiddenProtoCodeRegex   = regexp.MustCompile(`\b(?:constructor|__proto__|prototype|__defineGetter__|__defineSetter__|__lookupGetter__|__lookupSetter__)\b`)
	forbiddenObjectMetaRegex  = regexp.MustCompile(`\bObject\s*\??\.\s*(?:defineProperty|defineProperties|setPrototypeOf|getPrototypeOf|getOwnPropertyDescriptor|getOwnPropertyDescriptors)\b`)

	// Go-side defense-in-depth forbidden globals & keywords (checked when not preceded by `.`).
	forbiddenUnqualifiedRules = []forbiddenCodeRule{
		{label: "globalThis", re: regexp.MustCompile(`\bglobalThis\b`)},
		{label: "process", re: regexp.MustCompile(`\bprocess\b`)},
		{label: "eval", re: regexp.MustCompile(`\beval\b`)},
		{label: "Function", re: regexp.MustCompile(`\bFunction\b`)},
		{label: "require", re: regexp.MustCompile(`\brequire\b`)},
		{label: "fetch", re: regexp.MustCompile(`\bfetch\b`)},
		{label: "WebSocket", re: regexp.MustCompile(`\bWebSocket\b`)},
		{label: "Reflect", re: regexp.MustCompile(`\bReflect\b`)},
		{label: "Proxy", re: regexp.MustCompile(`\bProxy\b`)},
		{label: "Buffer", re: regexp.MustCompile(`\bBuffer\b`)},
		{label: "window", re: regexp.MustCompile(`\bwindow\b`)},
		{label: "self", re: regexp.MustCompile(`\bself\b`)},
		{label: "global", re: regexp.MustCompile(`\bglobal\b`)},
		{label: "setTimeout", re: regexp.MustCompile(`\bsetTimeout\b`)},
		{label: "setInterval", re: regexp.MustCompile(`\bsetInterval\b`)},
		{label: "arguments", re: regexp.MustCompile(`\barguments\b`)},
		{label: "with", re: regexp.MustCompile(`\bwith\b`)},
		{label: "debugger", re: regexp.MustCompile(`\bdebugger\b`)},
		{label: "class", re: regexp.MustCompile(`\bclass\b`)},
	}

	forbiddenProtoProps = map[string]struct{}{
		"constructor":      {},
		"__proto__":        {},
		"prototype":        {},
		"__defineGetter__": {},
		"__defineSetter__": {},
		"__lookupGetter__": {},
		"__lookupSetter__": {},
	}

	jsNonExprEndKeywords = map[string]bool{
		"return": true, "throw": true, "case": true, "in": true,
		"instanceof": true, "typeof": true, "void": true, "delete": true,
		"new": true, "of": true, "await": true, "yield": true,
		"else": true, "do": true, "export": true, "default": true,
	}

	parseToolArgsReservedIdents = []string{
		"raw", "toRecord", "parseToolArgs", "runCustomTool",
		"Array", "Object", "Number", "String", "Boolean", "JSON",
		"Math", "Date", "Map", "Set", "RegExp", "Promise",
		"Error", "TypeError", "RangeError", "SyntaxError",
		"BigInt", "Intl", "TextEncoder", "TextDecoder", "URL", "URLSearchParams",
		"undefined", "NaN", "Infinity", "console",
		"item", "value", "out", "k", "v", "arguments", "eval",
	}

	// Secret and PII patterns scanned before embedding recorded DO samples (--include-samples).
	sensitiveDataPatterns = []*regexp.Regexp{
		regexp.MustCompile(`-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----`),
		regexp.MustCompile(`\bAIza[0-9A-Za-z_-]{35}\b`),
		regexp.MustCompile(`\bsk-[A-Za-z0-9_-]{20,}\b`),
		regexp.MustCompile(`\bghp_[A-Za-z0-9]{30,}\b`),
		regexp.MustCompile(`\bgithub_pat_[A-Za-z0-9_]{20,}\b`),
		regexp.MustCompile(`(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{20,}\b`),
		regexp.MustCompile(`\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b`),
	}

	jsReservedWords = map[string]struct{}{
		"break": {}, "case": {}, "catch": {}, "class": {}, "const": {}, "continue": {},
		"debugger": {}, "default": {}, "delete": {}, "do": {}, "else": {}, "enum": {},
		"export": {}, "extends": {}, "false": {}, "finally": {}, "for": {}, "function": {},
		"if": {}, "implements": {}, "import": {}, "in": {}, "instanceof": {}, "interface": {},
		"let": {}, "new": {}, "null": {}, "package": {}, "private": {}, "protected": {},
		"public": {}, "return": {}, "static": {}, "super": {}, "switch": {}, "this": {},
		"throw": {}, "true": {}, "try": {}, "typeof": {}, "var": {}, "void": {},
		"while": {}, "with": {}, "yield": {}, "raw": {},
	}
)

// StaticToolIdentifier produces a deterministic, bijective, valid TypeScript identifier for toolName.
// Escaping "_" -> "__" and "-" -> "_d_" prevents collisions (e.g. "a-b" vs "a_b" vs "a_d_b"),
// avoids leading digits ("2fa"), and avoids reserved JS keywords ("default").
func StaticToolIdentifier(toolName string) string {
	var b strings.Builder
	b.WriteString("staticTool_")
	for i := 0; i < len(toolName); i++ {
		switch toolName[i] {
		case '_':
			b.WriteString("__")
		case '-':
			b.WriteString("_d_")
		default:
			b.WriteByte(toolName[i])
		}
	}
	return b.String()
}

// ValidateGeneratedToolCode runs Go-side defense-in-depth safety checks against suppression directives,
// forbidden globals/keywords, prototype-escape tokens/strings, imports/re-exports, Unicode identifier
// escapes, computed calls, and Object meta-programming methods while ignoring comments and normal string literals.
func ValidateGeneratedToolCode(code string) error {
	if strings.TrimSpace(code) == "" {
		return errors.New("custom tool code must not be empty")
	}
	if suppressionDirectiveRegex.MatchString(code) {
		return errors.New("custom tool code contains forbidden token or directive: @ts-ignore/@ts-expect-error/@ts-nocheck/biome-ignore directive")
	}

	lexRes, err := lexJSForValidation(code)
	if err != nil {
		return fmt.Errorf("custom tool code failed lexical validation: %w", err)
	}
	stripped := lexRes.strippedCode

	if unicodeEscapeInCodeRegex.MatchString(stripped) {
		return errors.New("custom tool code contains forbidden token or directive: Unicode escape in identifier/code")
	}
	if hasUnqualifiedToken(stripped, importTokenRegex) {
		return errors.New("custom tool code contains forbidden token or directive: import")
	}
	if reExportRegex.MatchString(stripped) {
		return errors.New("custom tool code contains forbidden token or directive: re-export from external module")
	}
	if computedCallRegex.MatchString(stripped) || hasParenthesizedComputedCall(stripped) {
		return errors.New("custom tool code contains forbidden token or directive: computed member call")
	}
	if m := forbiddenProtoCodeRegex.FindString(stripped); m != "" {
		return fmt.Errorf("custom tool code contains forbidden token or directive: %s", m)
	}
	if hasUnqualifiedToken(stripped, forbiddenObjectMetaRegex) {
		return errors.New("custom tool code contains forbidden token or directive: Object meta-programming method")
	}
	for _, rule := range forbiddenUnqualifiedRules {
		if hasUnqualifiedToken(stripped, rule.re) {
			return fmt.Errorf("custom tool code contains forbidden token or directive: %s", rule.label)
		}
	}
	for _, lit := range lexRes.stringLiterals {
		if _, forbidden := forbiddenProtoProps[lit]; forbidden {
			return fmt.Errorf("custom tool code contains forbidden prototype property string literal: %q", lit)
		}
	}
	return nil
}

type jsLexResult struct {
	strippedCode   string
	stringLiterals []string
}

// lexJSForValidation strips JS comments, string bodies, template quasi bodies, and regex bodies
// (while preserving `${...}` template expression interiors) and collects decoded string/template literals.
func lexJSForValidation(code string) (jsLexResult, error) {
	var out strings.Builder
	out.Grow(len(code))
	var literals []string
	var templateBraceDepths []int
	prevCanEndExpr := false

	i := 0
	n := len(code)
	for i < n {
		ch := code[i]

		// Line comment: // ...
		if ch == '/' && i+1 < n && code[i+1] == '/' {
			out.WriteByte(' ')
			i += 2
			for i < n && code[i] != '\n' {
				i++
			}
			if i < n && code[i] == '\n' {
				out.WriteByte('\n')
				i++
			}
			continue
		}

		// Block comment: /* ... */
		if ch == '/' && i+1 < n && code[i+1] == '*' {
			i += 2
			closed := false
			hasNewline := false
			for i+1 < n {
				if code[i] == '\n' {
					hasNewline = true
				}
				if code[i] == '*' && code[i+1] == '/' {
					i += 2
					closed = true
					break
				}
				i++
			}
			if !closed {
				return jsLexResult{}, errors.New("unterminated block comment")
			}
			if hasNewline {
				out.WriteByte('\n')
			} else {
				out.WriteByte(' ')
			}
			continue
		}

		// Single or double quoted string literal
		if ch == '"' || ch == '\'' {
			quote := ch
			start := i + 1
			i++
			closed := false
			for i < n {
				c := code[i]
				if c == '\\' {
					if i+1 < n {
						if code[i+1] == '\r' && i+2 < n && code[i+2] == '\n' {
							i += 3
						} else {
							i += 2
						}
						continue
					}
					break
				}
				if c == '\n' || c == '\r' {
					break
				}
				if c == quote {
					literals = append(literals, decodeJSString(code[start:i]))
					i++
					closed = true
					break
				}
				i++
			}
			if !closed {
				return jsLexResult{}, errors.New("unterminated string literal")
			}
			out.WriteString(`""`)
			prevCanEndExpr = true
			continue
		}

		// Template literal start: `...`
		if ch == '`' {
			out.WriteByte('`')
			nextIdx, hitExpr, decoded, err := scanTemplateQuasi(code, i+1)
			if err != nil {
				return jsLexResult{}, err
			}
			literals = append(literals, decoded)
			if hitExpr {
				out.WriteString("${")
				templateBraceDepths = append(templateBraceDepths, 0)
				prevCanEndExpr = false
			} else {
				out.WriteByte('`')
				prevCanEndExpr = true
			}
			i = nextIdx
			continue
		}

		// Regex literal vs division operator
		if ch == '/' && !prevCanEndExpr {
			if nextIdx, flags, ok := scanRegexLiteral(code, i); ok {
				out.WriteString("/_/")
				out.WriteString(flags)
				i = nextIdx
				prevCanEndExpr = true
				continue
			}
		}

		// Template interpolation brace tracking
		if ch == '{' {
			out.WriteByte('{')
			if len(templateBraceDepths) > 0 {
				templateBraceDepths[len(templateBraceDepths)-1]++
			}
			prevCanEndExpr = false
			i++
			continue
		}
		if ch == '}' {
			if len(templateBraceDepths) > 0 {
				top := len(templateBraceDepths) - 1
				if templateBraceDepths[top] == 0 {
					templateBraceDepths = templateBraceDepths[:top]
					out.WriteByte('}')
					nextIdx, hitExpr, decoded, err := scanTemplateQuasi(code, i+1)
					if err != nil {
						return jsLexResult{}, err
					}
					literals = append(literals, decoded)
					if hitExpr {
						out.WriteString("${")
						templateBraceDepths = append(templateBraceDepths, 0)
						prevCanEndExpr = false
					} else {
						out.WriteByte('`')
						prevCanEndExpr = true
					}
					i = nextIdx
					continue
				}
				templateBraceDepths[top]--
				out.WriteByte('}')
				prevCanEndExpr = true
				i++
				continue
			}
			out.WriteByte('}')
			// Fail-closed: treat `/` after `}` as division so `{} / evil() / 1` cannot spoof a regex literal.
			prevCanEndExpr = true
			i++
			continue
		}

		// Whitespace is transparent to expression-end state.
		if ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' {
			out.WriteByte(ch)
			i++
			continue
		}

		// Identifier or keyword (keeping Unicode escapes intact for later detection)
		if isJSIdentStart(ch) {
			start := i
			i++
			for i < n && isJSIdentContinue(code[i]) {
				i++
			}
			ident := code[start:i]
			out.WriteString(ident)
			prevCanEndExpr = !jsNonExprEndKeywords[ident]
			continue
		}

		// Numeric literal
		if ch >= '0' && ch <= '9' {
			start := i
			i++
			for i < n && (isJSIdentContinue(code[i]) || code[i] == '.') {
				if (code[i] == 'e' || code[i] == 'E') && i+1 < n && (code[i+1] == '+' || code[i+1] == '-') {
					i += 2
					continue
				}
				i++
			}
			out.WriteString(code[start:i])
			prevCanEndExpr = true
			continue
		}

		// Postfix/prefix ++ and --
		if (ch == '+' || ch == '-') && i+1 < n && code[i+1] == ch {
			out.WriteByte(ch)
			out.WriteByte(ch)
			prevCanEndExpr = true
			i += 2
			continue
		}

		// Other punctuation / operators
		out.WriteByte(ch)
		switch ch {
		case ')', ']':
			prevCanEndExpr = true
		default:
			prevCanEndExpr = false
		}
		i++
	}

	if len(templateBraceDepths) > 0 {
		return jsLexResult{}, errors.New("unterminated template expression")
	}

	return jsLexResult{
		strippedCode:   out.String(),
		stringLiterals: literals,
	}, nil
}

func scanTemplateQuasi(code string, start int) (nextIdx int, hitExpr bool, decoded string, err error) {
	i := start
	n := len(code)
	for i < n {
		c := code[i]
		if c == '\\' {
			if i+1 < n {
				i += 2
				continue
			}
			return 0, false, "", errors.New("unterminated template literal")
		}
		if c == '`' {
			return i + 1, false, decodeJSString(code[start:i]), nil
		}
		if c == '$' && i+1 < n && code[i+1] == '{' {
			return i + 2, true, decodeJSString(code[start:i]), nil
		}
		i++
	}
	return 0, false, "", errors.New("unterminated template literal")
}

func scanRegexLiteral(code string, start int) (nextIdx int, flags string, ok bool) {
	i := start + 1
	n := len(code)
	inClass := false
	for i < n {
		c := code[i]
		if c == '\n' || c == '\r' {
			return 0, "", false
		}
		if c == '\\' {
			if i+1 >= n || code[i+1] == '\n' || code[i+1] == '\r' {
				return 0, "", false
			}
			i += 2
			continue
		}
		if c == '[' {
			inClass = true
			i++
			continue
		}
		if c == ']' {
			inClass = false
			i++
			continue
		}
		if c == '/' && !inClass {
			flagStart := i + 1
			j := flagStart
			for j < n && ((code[j] >= 'a' && code[j] <= 'z') || (code[j] >= 'A' && code[j] <= 'Z')) {
				j++
			}
			return j, code[flagStart:j], true
		}
		i++
	}
	return 0, "", false
}

func isJSIdentStart(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '$'
}

func isJSIdentContinue(c byte) bool {
	return isJSIdentStart(c) || (c >= '0' && c <= '9')
}

func decodeJSString(raw string) string {
	if !strings.ContainsRune(raw, '\\') {
		return raw
	}
	var b strings.Builder
	b.Grow(len(raw))
	for i := 0; i < len(raw); i++ {
		if raw[i] != '\\' || i+1 >= len(raw) {
			b.WriteByte(raw[i])
			continue
		}
		i++
		switch raw[i] {
		case 'n':
			b.WriteByte('\n')
		case 'r':
			b.WriteByte('\r')
		case 't':
			b.WriteByte('\t')
		case 'b':
			b.WriteByte('\b')
		case 'f':
			b.WriteByte('\f')
		case 'v':
			b.WriteByte('\v')
		case '0':
			b.WriteByte(0)
		case '\n':
			// Line continuation: drop backslash + LF
		case '\r':
			// Line continuation: drop backslash + CR(LF)
			if i+1 < len(raw) && raw[i+1] == '\n' {
				i++
			}
		case 'x':
			if i+2 < len(raw) {
				if v, ok := parseHexUint(raw[i+1 : i+3]); ok {
					b.WriteRune(rune(v))
					i += 2
					continue
				}
			}
			b.WriteByte('x')
		case 'u':
			if i+1 < len(raw) && raw[i+1] == '{' {
				if closeRel := strings.IndexByte(raw[i+2:], '}'); closeRel > 0 {
					hexPart := raw[i+2 : i+2+closeRel]
					if v, ok := parseHexUint(hexPart); ok && v <= utf8.MaxRune {
						b.WriteRune(rune(v))
						i += 2 + closeRel
						continue
					}
				}
			} else if i+4 < len(raw) {
				if v, ok := parseHexUint(raw[i+1 : i+5]); ok {
					b.WriteRune(rune(v))
					i += 4
					continue
				}
			}
			b.WriteByte('u')
		default:
			b.WriteByte(raw[i])
		}
	}
	return b.String()
}

func parseHexUint(s string) (uint32, bool) {
	if len(s) == 0 || len(s) > 8 {
		return 0, false
	}
	var val uint32
	for i := 0; i < len(s); i++ {
		c := s[i]
		var d uint32
		switch {
		case c >= '0' && c <= '9':
			d = uint32(c - '0')
		case c >= 'a' && c <= 'f':
			d = uint32(c-'a') + 10
		case c >= 'A' && c <= 'F':
			d = uint32(c-'A') + 10
		default:
			return 0, false
		}
		val = (val << 4) | d
	}
	return val, true
}

func hasParenthesizedComputedCall(stripped string) bool {
	locs := closingParenCallRegex.FindAllStringIndex(stripped, -1)
	for _, loc := range locs {
		// Find the last `)` before the `(` / `` ` `` / `?.` at the end of the match.
		closeIdx := -1
		for i := loc[1] - 1; i >= loc[0]; i-- {
			if stripped[i] == ')' {
				closeIdx = i
				break
			}
		}
		if closeIdx < 0 {
			continue
		}
		// Walk backward to the matching `(`.
		depth := 0
		openIdx := -1
		for i := closeIdx; i >= 0; i-- {
			switch stripped[i] {
			case ')':
				depth++
			case '(':
				depth--
				if depth == 0 {
					openIdx = i
				}
			}
			if openIdx >= 0 {
				break
			}
		}
		if openIdx < 0 {
			continue
		}
		// Inspect the token immediately before `(`: if it's a normal identifier (e.g. `fn(arr[0])(x)`),
		// this was a function call argument list; otherwise (grouping/sequence expression or keyword
		// like `return(obj[k])()`), it is a parenthesized computed call.
		j := openIdx - 1
		for j >= 0 && (stripped[j] == ' ' || stripped[j] == '\t' || stripped[j] == '\n' || stripped[j] == '\r') {
			j--
		}
		if j < 0 || !isJSIdentContinue(stripped[j]) {
			return true
		}
		wordEnd := j + 1
		for j >= 0 && isJSIdentContinue(stripped[j]) {
			j--
		}
		word := stripped[j+1 : wordEnd]
		if jsNonExprEndKeywords[word] {
			return true
		}
	}
	return false
}

func hasUnqualifiedToken(stripped string, re *regexp.Regexp) bool {
	matches := re.FindAllStringIndex(stripped, -1)
	for _, loc := range matches {
		if !isPrecededByDot(stripped, loc[0]) {
			return true
		}
	}
	return false
}

func isPrecededByDot(s string, idx int) bool {
	i := idx - 1
	for i >= 0 && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r') {
		i--
	}
	if i < 0 || s[i] != '.' {
		return false
	}
	// Spread syntax `...ident` ends with '.', but is NOT a member property access.
	if i >= 2 && s[i-1] == '.' && s[i-2] == '.' {
		return false
	}
	return true
}

// ExtractSourceCodeHash reads the `// Source-Code-Hash: <64-hex>` header embedded in a generated
// `src/tools/<toolName>.ts` file.
func ExtractSourceCodeHash(content string) (string, error) {
	normalized := strings.ReplaceAll(content, "\r\n", "\n")
	lines := strings.Split(normalized, "\n")
	maxScan := len(lines)
	if maxScan > 10 {
		maxScan = 10
	}
	for i := 0; i < maxScan; i++ {
		trimmed := strings.TrimSpace(lines[i])
		if strings.HasPrefix(trimmed, SourceCodeHashPrefix) {
			hash := strings.TrimSpace(strings.TrimPrefix(trimmed, SourceCodeHashPrefix))
			if err := api.ValidateCodeHash(hash); err != nil {
				return "", fmt.Errorf("invalid %q header: %w", SourceCodeHashPrefix, err)
			}
			return hash, nil
		}
	}
	return "", fmt.Errorf("missing %q header", strings.TrimSpace(SourceCodeHashPrefix))
}

// ToolUsesCtxInputs reports whether custom tool JS references `ctx.inputs` (or uses its 2nd `ctx` parameter).
// Comments, string literals, and an unused `ctx` parameter in `export function run(args, ctx)` return false.
func ToolUsesCtxInputs(code string) bool {
	stripped := code
	if lexRes, err := lexJSForValidation(code); err == nil {
		stripped = lexRes.strippedCode
	}

	loc := exportRunFuncRegex.FindStringSubmatchIndex(stripped)
	if loc == nil {
		return dotInputsRegex.MatchString(stripped)
	}

	rawParams := stripped[loc[4]:loc[5]]
	afterSig := stripped[loc[1]:]
	body := extractRunFunctionBody(afterSig)

	if dotInputsRegex.MatchString(body) {
		return true
	}

	params := splitTopLevelParams(rawParams)
	if len(params) < 2 {
		return false
	}

	p1 := extractParamBinding(params[1])
	if strings.HasPrefix(p1, "{") {
		if inputsIdentRegex.MatchString(p1) {
			return true
		}
		if m := restIdentRegex.FindStringSubmatch(p1); m != nil {
			restRe := regexp.MustCompile(`\b` + regexp.QuoteMeta(m[1]) + `\b`)
			if hasUnqualifiedToken(body, restRe) {
				return true
			}
		}
		return false
	}

	if jsIdentifierKeyRegex.MatchString(p1) {
		identRe := regexp.MustCompile(`\b` + regexp.QuoteMeta(p1) + `\b`)
		if hasUnqualifiedToken(body, identRe) {
			return true
		}
	}
	return false
}

func extractRunFunctionBody(afterSig string) string {
	trimmed := strings.TrimLeft(afterSig, " \t\r\n")
	if !strings.HasPrefix(trimmed, "{") {
		// Explicit TS return type annotation or unusual formatting; inspect everything after `)`.
		return afterSig
	}
	depth := 0
	for i := 0; i < len(trimmed); i++ {
		switch trimmed[i] {
		case '{':
			depth++
		case '}':
			depth--
			if depth == 0 {
				return trimmed[:i+1]
			}
		}
	}
	return trimmed
}

func extractParamBinding(param string) string {
	trimmed := strings.TrimSpace(param)
	if trimmed == "" {
		return ""
	}
	depth := 0
	var quote byte
	escaped := false
	for i := 0; i < len(trimmed); i++ {
		ch := trimmed[i]
		if quote != 0 {
			if escaped {
				escaped = false
				continue
			}
			if ch == '\\' {
				escaped = true
				continue
			}
			if ch == quote {
				quote = 0
			}
			continue
		}
		switch ch {
		case '"', '\'', '`':
			quote = ch
		case '(', '[', '{':
			depth++
		case ')', ']', '}':
			if depth > 0 {
				depth--
			}
		case ':', '=':
			if depth == 0 {
				return strings.TrimSpace(trimmed[:i])
			}
		}
	}
	return trimmed
}

// SampleContainsSensitiveData checks whether a recorded invocation sample contains secret or PII patterns.
func SampleContainsSensitiveData(sample api.ToolInvocationSample) bool {
	if containsSensitivePattern(sample.ArgsJSON) || containsSensitivePattern(sample.OutputJSON) {
		return true
	}
	for k, v := range sample.Inputs {
		if containsSensitivePattern(k) || containsSensitivePattern(v) {
			return true
		}
	}
	return false
}

func containsSensitivePattern(s string) bool {
	if s == "" {
		return false
	}
	for _, re := range sensitiveDataPatterns {
		if re.MatchString(s) {
			return true
		}
	}
	return false
}

type schemaPropSpec struct {
	Name       string
	Type       string // string | number | integer | boolean | array | object
	ItemsType  string // for array: string | number | integer | boolean | object | ""
	Required   bool
	HasEnum    bool
	EnumFirst  any
	HasDefault bool
	DefaultVal any
}

func parseArgsSchemaProperties(argsSchema string) []schemaPropSpec {
	trimmed := strings.TrimSpace(argsSchema)
	if trimmed == "" || !json.Valid([]byte(trimmed)) {
		return nil
	}
	var root map[string]any
	if err := json.Unmarshal([]byte(trimmed), &root); err != nil {
		return nil
	}
	rawProps, ok := root["properties"].(map[string]any)
	if !ok || len(rawProps) == 0 {
		return nil
	}

	requiredSet := map[string]bool{}
	if reqList, ok := root["required"].([]any); ok {
		for _, item := range reqList {
			if name, ok := item.(string); ok {
				requiredSet[name] = true
			}
		}
	}

	keys := make([]string, 0, len(rawProps))
	for k := range rawProps {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	specs := make([]schemaPropSpec, 0, len(keys))
	for _, k := range keys {
		if _, forbidden := forbiddenProtoProps[k]; forbidden {
			continue
		}
		propObj, ok := rawProps[k].(map[string]any)
		if !ok {
			continue
		}
		typ, _ := propObj["type"].(string)
		switch typ {
		case "string", "number", "integer", "boolean", "array", "object":
		default:
			continue
		}
		spec := schemaPropSpec{
			Name:     k,
			Type:     typ,
			Required: requiredSet[k],
		}
		if typ == "array" {
			if itemsObj, ok := propObj["items"].(map[string]any); ok {
				if it, ok := itemsObj["type"].(string); ok {
					switch it {
					case "string", "number", "integer", "boolean", "object":
						spec.ItemsType = it
					}
				}
			}
		}
		if enumVals, ok := propObj["enum"].([]any); ok && len(enumVals) > 0 {
			spec.HasEnum = true
			spec.EnumFirst = enumVals[0]
		}
		if defVal, exists := propObj["default"]; exists && defVal != nil {
			spec.HasDefault = true
			spec.DefaultVal = defVal
		}
		specs = append(specs, spec)
	}
	if len(specs) == 0 {
		return nil
	}
	return specs
}

func synthesizeDummyArgsJSON(argsSchema string) string {
	specs := parseArgsSchemaProperties(argsSchema)
	if len(specs) == 0 {
		return "{}"
	}
	obj := make(map[string]any, len(specs))
	for _, spec := range specs {
		switch {
		case spec.HasDefault:
			obj[spec.Name] = spec.DefaultVal
		case spec.HasEnum:
			obj[spec.Name] = spec.EnumFirst
		default:
			obj[spec.Name] = dummyValueForSchemaProp(spec)
		}
	}
	raw, err := json.Marshal(obj)
	if err != nil {
		return "{}"
	}
	return string(raw)
}

func dummyValueForSchemaProp(spec schemaPropSpec) any {
	switch spec.Type {
	case "string":
		return "sample"
	case "number", "integer":
		return 1
	case "boolean":
		return false
	case "array":
		switch spec.ItemsType {
		case "string":
			return []string{"sample"}
		case "number", "integer":
			return []int{1}
		case "boolean":
			return []bool{false}
		case "object":
			return []map[string]any{{}}
		default:
			return []any{}
		}
	case "object":
		return map[string]any{}
	default:
		return nil
	}
}

func tsTypeForSchemaProp(spec schemaPropSpec) string {
	switch spec.Type {
	case "string":
		return "string"
	case "number", "integer":
		return "number"
	case "boolean":
		return "boolean"
	case "array":
		switch spec.ItemsType {
		case "string":
			return "string[]"
		case "number", "integer":
			return "number[]"
		case "boolean":
			return "boolean[]"
		case "object":
			return "Record<string, unknown>[]"
		default:
			return "unknown[]"
		}
	case "object":
		return "Record<string, unknown>"
	default:
		return "unknown"
	}
}

func writeToRecordHelper(b *strings.Builder) {
	b.WriteString("function toRecord(value: unknown): Record<string, unknown> {\n")
	b.WriteString(`  if (typeof value !== "object" || value === null || Array.isArray(value)) {` + "\n")
	b.WriteString("    return {};\n")
	b.WriteString("  }\n")
	b.WriteString("  return Object.fromEntries(Object.entries(value));\n")
	b.WriteString("}\n")
}

func writeToolArgsInterfaceAndParser(b *strings.Builder, specs []schemaPropSpec) {
	b.WriteString("interface ToolArgs {\n")
	for _, spec := range specs {
		opt := "?"
		if spec.Required {
			opt = ""
		}
		b.WriteString(fmt.Sprintf("  readonly %s%s: %s;\n", formatBiomePropertyKey(spec.Name), opt, tsTypeForSchemaProp(spec)))
	}
	b.WriteString("  readonly [key: string]: unknown;\n")
	b.WriteString("}\n\n")

	writeToRecordHelper(b)
	b.WriteString("\n")

	b.WriteString("function parseToolArgs(raw: Readonly<Record<string, unknown>>): ToolArgs {\n")
	used := make(map[string]bool, len(jsReservedWords)+len(parseToolArgsReservedIdents)+len(specs))
	for w := range jsReservedWords {
		used[w] = true
	}
	for _, w := range parseToolArgsReservedIdents {
		used[w] = true
	}

	varNames := make([]string, len(specs))
	for i, spec := range specs {
		if isSafeLocalIdent(spec.Name) && !used[spec.Name] {
			varNames[i] = spec.Name
			used[spec.Name] = true
		}
	}
	nextPropIdx := 0
	for i := range specs {
		if varNames[i] != "" {
			continue
		}
		for {
			candidate := fmt.Sprintf("prop%d", nextPropIdx)
			nextPropIdx++
			if !used[candidate] {
				varNames[i] = candidate
				used[candidate] = true
				break
			}
		}
	}

	for i, spec := range specs {
		rawAccess := formatRawAccess("raw", spec.Name)
		writeParsedPropStmt(b, varNames[i], rawAccess, spec)
	}
	b.WriteString("  return {\n")
	b.WriteString("    ...raw,\n")
	for i, spec := range specs {
		propKey := formatBiomePropertyKey(spec.Name)
		if propKey == varNames[i] {
			b.WriteString(fmt.Sprintf("    %s,\n", varNames[i]))
		} else {
			b.WriteString(fmt.Sprintf("    %s: %s,\n", propKey, varNames[i]))
		}
	}
	b.WriteString("  };\n")
	b.WriteString("}\n")
}

func isSafeLocalIdent(name string) bool {
	if !jsIdentifierKeyRegex.MatchString(name) {
		return false
	}
	if _, reserved := jsReservedWords[name]; reserved {
		return false
	}
	return true
}

func formatRawAccess(objName string, key string) string {
	if jsIdentifierKeyRegex.MatchString(key) {
		return objName + "." + key
	}
	return fmt.Sprintf("%s[%s]", objName, formatBiomeStringLiteral(key))
}

func writeParsedPropStmt(b *strings.Builder, varName string, rawAccess string, spec schemaPropSpec) {
	switch spec.Type {
	case "string":
		fallback := "undefined"
		if spec.Required {
			fallback = `""`
		}
		line := fmt.Sprintf(`  const %s = typeof %s === "string" ? %s : %s;`, varName, rawAccess, rawAccess, fallback)
		if utf8.RuneCountInString(line) <= biomeLineWidth {
			b.WriteString(line + "\n")
		} else {
			b.WriteString(fmt.Sprintf("  const %s =\n    typeof %s === \"string\" ? %s : %s;\n", varName, rawAccess, rawAccess, fallback))
		}
	case "number", "integer":
		fallback := "undefined"
		if spec.Required {
			fallback = "0"
		}
		line := fmt.Sprintf(`  const %s = typeof %s === "number" && Number.isFinite(%s) ? %s : %s;`, varName, rawAccess, rawAccess, rawAccess, fallback)
		if utf8.RuneCountInString(line) <= biomeLineWidth {
			b.WriteString(line + "\n")
		} else {
			b.WriteString(fmt.Sprintf("  const %s =\n    typeof %s === \"number\" && Number.isFinite(%s) ? %s : %s;\n", varName, rawAccess, rawAccess, rawAccess, fallback))
		}
	case "boolean":
		fallback := "undefined"
		if spec.Required {
			fallback = "false"
		}
		line := fmt.Sprintf(`  const %s = typeof %s === "boolean" ? %s : %s;`, varName, rawAccess, rawAccess, fallback)
		if utf8.RuneCountInString(line) <= biomeLineWidth {
			b.WriteString(line + "\n")
		} else {
			b.WriteString(fmt.Sprintf("  const %s =\n    typeof %s === \"boolean\" ? %s : %s;\n", varName, rawAccess, rawAccess, fallback))
		}
	case "array":
		fallback := "undefined"
		typeAnnot := ""
		if spec.Required {
			fallback = "[]"
			typeAnnot = ": " + tsTypeForSchemaProp(spec)
		}
		switch spec.ItemsType {
		case "number", "integer":
			b.WriteString(fmt.Sprintf("  const %s%s = Array.isArray(%s)\n", varName, typeAnnot, rawAccess))
			b.WriteString(fmt.Sprintf("    ? %s.filter((item): item is number => typeof item === \"number\")\n", rawAccess))
			b.WriteString(fmt.Sprintf("    : %s;\n", fallback))
		case "string":
			b.WriteString(fmt.Sprintf("  const %s%s = Array.isArray(%s)\n", varName, typeAnnot, rawAccess))
			b.WriteString(fmt.Sprintf("    ? %s.filter((item): item is string => typeof item === \"string\")\n", rawAccess))
			b.WriteString(fmt.Sprintf("    : %s;\n", fallback))
		case "boolean":
			b.WriteString(fmt.Sprintf("  const %s%s = Array.isArray(%s)\n", varName, typeAnnot, rawAccess))
			b.WriteString(fmt.Sprintf("    ? %s.filter((item): item is boolean => typeof item === \"boolean\")\n", rawAccess))
			b.WriteString(fmt.Sprintf("    : %s;\n", fallback))
		case "object":
			b.WriteString(fmt.Sprintf("  const %s%s = Array.isArray(%s)\n", varName, typeAnnot, rawAccess))
			b.WriteString(fmt.Sprintf("    ? %s.map((item) => toRecord(item))\n", rawAccess))
			b.WriteString(fmt.Sprintf("    : %s;\n", fallback))
		default:
			line := fmt.Sprintf("  const %s%s = Array.isArray(%s) ? [...%s] : %s;", varName, typeAnnot, rawAccess, rawAccess, fallback)
			if utf8.RuneCountInString(line) <= biomeLineWidth {
				b.WriteString(line + "\n")
			} else {
				b.WriteString(fmt.Sprintf("  const %s%s = Array.isArray(%s)\n", varName, typeAnnot, rawAccess))
				b.WriteString(fmt.Sprintf("    ? [...%s]\n", rawAccess))
				b.WriteString(fmt.Sprintf("    : %s;\n", fallback))
			}
		}
	case "object":
		fallback := "undefined"
		if spec.Required {
			fallback = "{}"
		}
		b.WriteString(fmt.Sprintf("  const %s =\n", varName))
		b.WriteString(fmt.Sprintf("    typeof %s === \"object\" && %s !== null && !Array.isArray(%s)\n", rawAccess, rawAccess, rawAccess))
		b.WriteString(fmt.Sprintf("      ? toRecord(%s)\n", rawAccess))
		b.WriteString(fmt.Sprintf("      : %s;\n", fallback))
	}
}

// RenderStaticToolFile generates a strict TypeScript StaticCustomTool implementation (zero `any`,
// zero `@ts-nocheck`, zero `as` casts, Biome-compliant formatting, with `// Source-Code-Hash:` header)
// from a candidate custom tool.
func RenderStaticToolFile(cand api.ToolCandidate) (string, error) {
	if err := api.ValidateToolName(cand.Name); err != nil {
		return "", err
	}
	if err := ValidateGeneratedToolCode(cand.Code); err != nil {
		return "", fmt.Errorf("tool %q safety check failed: %w", cand.Name, err)
	}

	codeHash := api.ComputeCodeHash(cand.Code)
	if cand.CodeHash != "" && cand.CodeHash != codeHash {
		return "", fmt.Errorf("tool %q codeHash mismatch: reported %q, computed %q", cand.Name, cand.CodeHash, codeHash)
	}

	schemaProps := parseArgsSchemaProperties(cand.ArgsSchema)
	argsType := "Readonly<Record<string, unknown>>"
	if len(schemaProps) > 0 {
		argsType = "ToolArgs"
	}

	usesCtxInputs := ToolUsesCtxInputs(cand.Code)
	rewrittenCode, paramCount, err := rewriteCustomToolCode(cand.Code, argsType, usesCtxInputs)
	if err != nil {
		return "", fmt.Errorf("tool %q code: %w", cand.Name, err)
	}

	useTypedArgs := paramCount >= 1 && len(schemaProps) > 0
	ident := StaticToolIdentifier(cand.Name)

	var b strings.Builder
	b.WriteString(SourceCodeHashPrefix + codeHash + "\n")
	b.WriteString(`import type { CustomToolContext, StaticCustomTool } from "./types";` + "\n\n")

	if useTypedArgs {
		writeToolArgsInterfaceAndParser(&b, schemaProps)
		b.WriteString("\n")
	} else if paramCount >= 1 {
		writeToRecordHelper(&b)
		b.WriteString("\n")
	}

	b.WriteString(rewrittenCode)
	b.WriteString("\n\n")

	exportHeader := fmt.Sprintf("export const %s: StaticCustomTool = {", ident)
	bodyIndent := "  "
	closeBrace := "};"
	if utf8.RuneCountInString(exportHeader) > biomeLineWidth {
		b.WriteString(fmt.Sprintf("export const %s: StaticCustomTool =\n  {\n", ident))
		bodyIndent = "    "
		closeBrace = "  };"
	} else {
		b.WriteString(exportHeader + "\n")
	}
	writeBiomeStringProperty(&b, bodyIndent, "name", cand.Name)
	writeBiomeStringProperty(&b, bodyIndent, "description", cand.Description)
	writeBiomeStringProperty(&b, bodyIndent, "argsSchema", cand.ArgsSchema)

	switch paramCount {
	case 0:
		b.WriteString(bodyIndent + "run(_args: unknown, _ctx: CustomToolContext): unknown | Promise<unknown> {\n")
		b.WriteString(bodyIndent + "  return runCustomTool();\n")
		b.WriteString(bodyIndent + "},\n")
	case 1:
		b.WriteString(bodyIndent + "run(args: unknown, _ctx: CustomToolContext): unknown | Promise<unknown> {\n")
		if useTypedArgs {
			b.WriteString(bodyIndent + "  const normalizedArgs = parseToolArgs(toRecord(args));\n")
		} else {
			b.WriteString(bodyIndent + "  const normalizedArgs = toRecord(args);\n")
		}
		b.WriteString(bodyIndent + "  return runCustomTool(normalizedArgs);\n")
		b.WriteString(bodyIndent + "},\n")
	default:
		b.WriteString(bodyIndent + "run(args: unknown, ctx: CustomToolContext): unknown | Promise<unknown> {\n")
		if useTypedArgs {
			b.WriteString(bodyIndent + "  const normalizedArgs = parseToolArgs(toRecord(args));\n")
		} else {
			b.WriteString(bodyIndent + "  const normalizedArgs = toRecord(args);\n")
		}
		b.WriteString(bodyIndent + "  return runCustomTool(normalizedArgs, ctx);\n")
		b.WriteString(bodyIndent + "},\n")
	}

	b.WriteString(closeBrace + "\n")
	return b.String(), nil
}

func rewriteCustomToolCode(raw string, argsType string, usesCtxInputs bool) (string, int, error) {
	normalized := normalizeCodeLines(raw)
	loc := exportRunFuncRegex.FindStringSubmatchIndex(normalized)
	if loc == nil {
		return "", 0, errors.New(`missing required "export function run(...)" or "export async function run(...)" declaration`)
	}

	isAsync := loc[2] >= 0 && loc[3] > loc[2]
	rawParams := normalized[loc[4]:loc[5]]
	params := splitTopLevelParams(rawParams)

	typedParams := make([]string, 0, len(params))
	paramCount := 0
	if len(params) >= 1 {
		typedParams = append(typedParams, annotateParam(params[0], argsType))
		paramCount = 1
	}
	if len(params) >= 2 {
		secondParam := params[1]
		if !usesCtxInputs {
			secondParam = prefixUnusedIdentParam(secondParam)
		}
		typedParams = append(typedParams, annotateParam(secondParam, "CustomToolContext"))
		paramCount = 2
	}
	for i := 2; i < len(params); i++ {
		typedParams = append(typedParams, annotateParam(params[i], "unknown"))
	}

	prefix := "function runCustomTool"
	retType := "unknown"
	if isAsync {
		prefix = "async function runCustomTool"
		retType = "Promise<unknown>"
	}

	// Determine whether the single-line header (including any trailing text on the same line, e.g. " {")
	// fits within Biome's 100-column lineWidth.
	afterMatch := normalized[loc[1]:]
	restOfLine := afterMatch
	if nl := strings.IndexByte(afterMatch, '\n'); nl >= 0 {
		restOfLine = afterMatch[:nl]
	}

	singleLineHeader := fmt.Sprintf("%s(%s): %s", prefix, strings.Join(typedParams, ", "), retType)
	replacement := singleLineHeader
	if len(typedParams) > 0 && utf8.RuneCountInString(singleLineHeader+restOfLine) > biomeLineWidth {
		var sig strings.Builder
		sig.WriteString(prefix + "(\n")
		for _, p := range typedParams {
			sig.WriteString("  " + p + ",\n")
		}
		sig.WriteString("): " + retType)
		replacement = sig.String()
	}

	rewritten := normalized[:loc[0]] + replacement + normalized[loc[1]:]
	return rewritten, paramCount, nil
}

func normalizeCodeLines(raw string) string {
	s := strings.ReplaceAll(raw, "\r\n", "\n")
	s = strings.ReplaceAll(s, "\r", "\n")
	lines := strings.Split(s, "\n")
	for i, line := range lines {
		lines[i] = strings.TrimRight(line, " \t")
	}
	return strings.Trim(strings.Join(lines, "\n"), "\n")
}

func splitTopLevelParams(raw string) []string {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return nil
	}
	var out []string
	depth := 0
	var quote byte
	escaped := false
	start := 0
	for i := 0; i < len(trimmed); i++ {
		ch := trimmed[i]
		if quote != 0 {
			if escaped {
				escaped = false
				continue
			}
			if ch == '\\' {
				escaped = true
				continue
			}
			if ch == quote {
				quote = 0
			}
			continue
		}
		switch ch {
		case '"', '\'', '`':
			quote = ch
		case '(', '[', '{':
			depth++
		case ')', ']', '}':
			if depth > 0 {
				depth--
			}
		case ',':
			if depth == 0 {
				part := strings.TrimSpace(trimmed[start:i])
				if part != "" {
					out = append(out, part)
				}
				start = i + 1
			}
		}
	}
	if last := strings.TrimSpace(trimmed[start:]); last != "" {
		out = append(out, last)
	}
	return out
}

func prefixUnusedIdentParam(param string) string {
	trimmed := strings.TrimSpace(param)
	binding := extractParamBinding(trimmed)
	if binding == "" || strings.HasPrefix(binding, "_") || !jsIdentifierKeyRegex.MatchString(binding) {
		return param
	}
	if strings.HasPrefix(trimmed, binding) {
		return "_" + trimmed
	}
	return param
}

func annotateParam(param string, tsType string) string {
	trimmed := strings.TrimSpace(param)
	if trimmed == "" {
		return trimmed
	}
	// Find top-level '=' (for default value) or ':' (already typed).
	depth := 0
	var quote byte
	escaped := false
	eqIdx := -1
	colonIdx := -1
	for i := 0; i < len(trimmed); i++ {
		ch := trimmed[i]
		if quote != 0 {
			if escaped {
				escaped = false
				continue
			}
			if ch == '\\' {
				escaped = true
				continue
			}
			if ch == quote {
				quote = 0
			}
			continue
		}
		switch ch {
		case '"', '\'', '`':
			quote = ch
		case '(', '[', '{':
			depth++
		case ')', ']', '}':
			if depth > 0 {
				depth--
			}
		case ':':
			if depth == 0 && colonIdx < 0 && eqIdx < 0 {
				colonIdx = i
			}
		case '=':
			if depth == 0 && eqIdx < 0 {
				eqIdx = i
			}
		}
	}
	if colonIdx >= 0 {
		// Parameter already carries a type annotation.
		return trimmed
	}
	if eqIdx >= 0 {
		lhs := strings.TrimSpace(trimmed[:eqIdx])
		rhs := strings.TrimSpace(trimmed[eqIdx+1:])
		if tsType == "CustomToolContext" && strings.ReplaceAll(rhs, " ", "") == "{}" {
			rhs = "{ inputs: {} }"
		}
		if tsType == "ToolArgs" && strings.ReplaceAll(rhs, " ", "") == "{}" {
			// ToolArgs is always supplied by parseToolArgs(toRecord(args)); omit incompatible `{}` default.
			return fmt.Sprintf("%s: %s", lhs, tsType)
		}
		return fmt.Sprintf("%s: %s = %s", lhs, tsType, rhs)
	}
	return fmt.Sprintf("%s: %s", trimmed, tsType)
}

// RenderStaticToolTestFile generates a Biome-compliant, strict-TS Vitest test suite for a graduated
// custom tool. By default (opts.IncludeSamples == false), live task samples are omitted to avoid
// committing PII/secrets and a safe synthetic/contract test is emitted instead.
func RenderStaticToolTestFile(cand api.ToolCandidate, opts TestGenOptions) (string, TestGenStats, error) {
	if err := api.ValidateToolName(cand.Name); err != nil {
		return "", TestGenStats{}, err
	}

	ident := StaticToolIdentifier(cand.Name)
	toolModPath := "../../src/tools/" + cand.Name
	regModPath := "../../src/tools/registry"

	type importSpec struct {
		modPath string
		line    string
	}
	relImports := []importSpec{
		{modPath: toolModPath, line: fmt.Sprintf("import { %s as tool } from %q;", ident, toolModPath)},
		{modPath: regModPath, line: fmt.Sprintf(`import { getStaticCustomTool } from %q;`, regModPath)},
	}
	sort.Slice(relImports, func(i, j int) bool {
		return biomeNaturalCompare(relImports[i].modPath, relImports[j].modPath) < 0
	})

	usesCtxInputs := ToolUsesCtxInputs(cand.Code)
	stats := TestGenStats{
		UsesCtxInputs: usesCtxInputs,
	}

	var b strings.Builder
	b.WriteString(`import { describe, expect, it } from "vitest";` + "\n")
	for _, imp := range relImports {
		b.WriteString(imp.line + "\n")
	}
	b.WriteString("\n")

	b.WriteString(fmt.Sprintf("describe(%s, () => {\n", formatBiomeStringLiteral("static tool: "+cand.Name)))
	b.WriteString(`  it("is registered in STATIC_CUSTOM_TOOLS with valid metadata", () => {` + "\n")
	b.WriteString(fmt.Sprintf("    expect(tool.name).toBe(%s);\n", formatBiomeStringLiteral(cand.Name)))
	b.WriteString("    expect(tool.description.length).toBeGreaterThan(0);\n")
	b.WriteString("    expect(tool.argsSchema.length).toBeGreaterThan(0);\n")
	b.WriteString(`    expect(typeof tool.run).toBe("function");` + "\n")
	b.WriteString(fmt.Sprintf("    expect(getStaticCustomTool(%s)).toBe(tool);\n", formatBiomeStringLiteral(cand.Name)))
	b.WriteString("  });\n")

	if !opts.IncludeSamples {
		if !usesCtxInputs {
			stats.SyntheticTest = true
			dummyArgs := synthesizeDummyArgsJSON(cand.ArgsSchema)
			b.WriteString("\n")
			b.WriteString(`  it("executes with synthetic arguments and returns JSON-serializable output", async () => {` + "\n")
			writeBiomeJSONParseVar(&b, "    ", "args", dummyArgs)
			b.WriteString("    const rawActual = await tool.run(args, { inputs: {} });\n")
			b.WriteString("    const actual: unknown = JSON.parse(\n")
			b.WriteString("      JSON.stringify(rawActual === undefined ? null : rawActual),\n")
			b.WriteString("    );\n")
			b.WriteString("    expect(actual).toBeDefined();\n")
			b.WriteString("  });\n")
			b.WriteString("\n  // Live DO invocation samples are omitted by default to prevent leaking PII/secrets (pass --include-samples after review).\n")
		} else {
			b.WriteString("\n  // Live DO invocation samples and ctx.inputs are omitted by default (pass --include-samples after reviewing data for PII/secrets).\n")
		}
		b.WriteString("});\n")
		return b.String(), stats, nil
	}

	missingInputsSkipped := 0
	invalidJSONSkipped := 0
	for _, sample := range cand.Samples {
		compactArgs, okArgs := compactValidJSON(sample.ArgsJSON)
		compactOut, okOut := compactValidJSON(sample.OutputJSON)
		if !okArgs || !okOut {
			stats.SkippedSamples++
			invalidJSONSkipped++
			continue
		}
		if SampleContainsSensitiveData(sample) {
			stats.SkippedSamples++
			stats.RedactedSamples++
			continue
		}
		if usesCtxInputs && len(sample.Inputs) == 0 {
			stats.SkippedSamples++
			missingInputsSkipped++
			continue
		}
		stats.IncludedSamples++
		b.WriteString("\n")
		b.WriteString(fmt.Sprintf("  it(%s, async () => {\n", formatBiomeStringLiteral(fmt.Sprintf("matches recorded invocation sample #%d", stats.IncludedSamples))))
		writeBiomeJSONParseVar(&b, "    ", "args", compactArgs)
		writeBiomeJSONParseVar(&b, "    ", "expected", compactOut)
		if len(sample.Inputs) > 0 {
			writeBiomeInputsRecordVar(&b, "    ", "inputs", sample.Inputs)
			b.WriteString("    const rawActual = await tool.run(args, { inputs });\n")
		} else {
			b.WriteString("    const rawActual = await tool.run(args, { inputs: {} });\n")
		}
		b.WriteString("    const actual: unknown = JSON.parse(\n")
		b.WriteString("      JSON.stringify(rawActual === undefined ? null : rawActual),\n")
		b.WriteString("    );\n")
		b.WriteString("    expect(actual).toEqual(expected);\n")
		b.WriteString("  });\n")
	}

	if invalidJSONSkipped > 0 {
		b.WriteString(fmt.Sprintf("\n  // Skipped %d truncated or non-JSON invocation sample(s).\n", invalidJSONSkipped))
	}
	if stats.RedactedSamples > 0 {
		b.WriteString(fmt.Sprintf("\n  // Skipped %d invocation sample(s) containing potential secrets or PII.\n", stats.RedactedSamples))
	}
	if missingInputsSkipped > 0 {
		b.WriteString(fmt.Sprintf("\n  // Skipped %d invocation sample(s) missing recorded ctx.inputs.\n", missingInputsSkipped))
	}

	b.WriteString("});\n")
	return b.String(), stats, nil
}

// UpdateRegistryContent idempotently adds toolName inside the generated marker block of
// src/tools/registry.ts, preserving all content outside the markers and matching Biome v2
// organizeImports natural sorting and quoteProperties: "asNeeded".
func UpdateRegistryContent(existing string, toolName string) (string, error) {
	if err := api.ValidateToolName(toolName); err != nil {
		return "", err
	}

	normalized := strings.ReplaceAll(existing, "\r\n", "\n")
	beginIdx := strings.Index(normalized, RegistryBeginMarker)
	if beginIdx < 0 {
		return "", fmt.Errorf("registry marker %q not found", RegistryBeginMarker)
	}
	if strings.Count(normalized, RegistryBeginMarker) != 1 {
		return "", fmt.Errorf("registry marker %q must appear exactly once", RegistryBeginMarker)
	}
	endIdx := strings.Index(normalized, RegistryEndMarker)
	if endIdx < 0 {
		return "", fmt.Errorf("registry marker %q not found", RegistryEndMarker)
	}
	if strings.Count(normalized, RegistryEndMarker) != 1 {
		return "", fmt.Errorf("registry marker %q must appear exactly once", RegistryEndMarker)
	}
	if endIdx < beginIdx {
		return "", errors.New("registry end marker appears before begin marker")
	}

	beginLineEnd := beginIdx + len(RegistryBeginMarker)
	if beginLineEnd < len(normalized) && normalized[beginLineEnd] == '\n' {
		beginLineEnd++
	}
	blockBody := normalized[beginLineEnd:endIdx]

	toolSet := map[string]struct{}{
		toolName: {},
	}
	for _, line := range strings.Split(blockBody, "\n") {
		if m := registryImportLineRe.FindStringSubmatch(line); m != nil {
			if m[1] != "types" {
				if err := api.ValidateToolName(m[1]); err != nil {
					return "", fmt.Errorf("invalid existing tool import %q in registry: %w", m[1], err)
				}
				toolSet[m[1]] = struct{}{}
			}
			continue
		}
		if m := registryPropertyLineRe.FindStringSubmatch(line); m != nil {
			name := m[1]
			if name == "" {
				name = m[2]
			}
			if name != "" {
				if err := api.ValidateToolName(name); err != nil {
					return "", fmt.Errorf("invalid existing tool entry %q in registry: %w", name, err)
				}
				toolSet[name] = struct{}{}
			}
		}
	}

	names := make([]string, 0, len(toolSet))
	for name := range toolSet {
		names = append(names, name)
	}
	sort.Strings(names)

	type importLine struct {
		modPath string
		line    string
	}
	imports := make([]importLine, 0, len(names)+1)
	imports = append(imports, importLine{
		modPath: "./types",
		line:    `import type { StaticCustomTool } from "./types";`,
	})
	for _, name := range names {
		modPath := "./" + name
		imports = append(imports, importLine{
			modPath: modPath,
			line:    fmt.Sprintf("import { %s } from %q;", StaticToolIdentifier(name), modPath),
		})
	}
	sort.Slice(imports, func(i, j int) bool {
		return biomeNaturalCompare(imports[i].modPath, imports[j].modPath) < 0
	})

	var block strings.Builder
	for _, imp := range imports {
		block.WriteString(imp.line + "\n")
	}
	block.WriteString("\n")
	if len(names) == 0 {
		block.WriteString("export const STATIC_CUSTOM_TOOLS: Readonly<Record<string, StaticCustomTool>> = Object.freeze({});\n")
	} else {
		block.WriteString("export const STATIC_CUSTOM_TOOLS: Readonly<Record<string, StaticCustomTool>> = Object.freeze({\n")
		for _, name := range names {
			key := formatBiomePropertyKey(name)
			ident := StaticToolIdentifier(name)
			single := fmt.Sprintf("  %s: %s,", key, ident)
			if utf8.RuneCountInString(single) <= biomeLineWidth {
				block.WriteString(single + "\n")
			} else {
				block.WriteString(fmt.Sprintf("  %s:\n    %s,\n", key, ident))
			}
		}
		block.WriteString("});\n")
	}

	before := normalized[:beginIdx]
	after := normalized[endIdx+len(RegistryEndMarker):]
	return before + RegistryBeginMarker + "\n" + block.String() + RegistryEndMarker + after, nil
}

func compactValidJSON(raw string) (string, bool) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" || !json.Valid([]byte(trimmed)) {
		return "", false
	}
	var buf bytes.Buffer
	if err := json.Compact(&buf, []byte(trimmed)); err != nil {
		return "", false
	}
	return buf.String(), true
}

func writeBiomeStringProperty(b *strings.Builder, indent string, key string, value string) {
	lit := formatBiomeStringLiteral(value)
	single := fmt.Sprintf("%s%s: %s,", indent, key, lit)
	if utf8.RuneCountInString(single) <= biomeLineWidth {
		b.WriteString(single + "\n")
		return
	}
	b.WriteString(fmt.Sprintf("%s%s:\n%s  %s,\n", indent, key, indent, lit))
}

func writeBiomeJSONParseVar(b *strings.Builder, indent string, varName string, compactJSON string) {
	lit := formatBiomeStringLiteral(compactJSON)
	single := fmt.Sprintf("%sconst %s: unknown = JSON.parse(%s);", indent, varName, lit)
	if utf8.RuneCountInString(single) <= biomeLineWidth {
		b.WriteString(single + "\n")
		return
	}
	wrapped := fmt.Sprintf("%s  %s,", indent, lit)
	if utf8.RuneCountInString(wrapped) <= biomeLineWidth {
		b.WriteString(fmt.Sprintf("%sconst %s: unknown = JSON.parse(\n%s\n%s);\n", indent, varName, wrapped, indent))
		return
	}
	// Chunk raw JSON into UTF-8 slices so every array element line fits comfortably inside 100 columns
	// while the joined single-line array exceeds 100 columns (so Biome keeps it multi-line).
	chunks := splitStringForBiomeChunks(compactJSON, 72)
	b.WriteString(fmt.Sprintf("%sconst %s: unknown = JSON.parse(\n", indent, varName))
	b.WriteString(fmt.Sprintf("%s  [\n", indent))
	for _, chunk := range chunks {
		b.WriteString(fmt.Sprintf("%s    %s,\n", indent, formatBiomeStringLiteral(chunk)))
	}
	b.WriteString(fmt.Sprintf("%s  ].join(\"\"),\n", indent))
	b.WriteString(fmt.Sprintf("%s);\n", indent))
}

func writeBiomeInputsRecordVar(
	b *strings.Builder,
	indent string,
	varName string,
	inputs map[string]string,
) {
	keys := make([]string, 0, len(inputs))
	for k := range inputs {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	b.WriteString(fmt.Sprintf("%sconst %s: Readonly<Record<string, string>> = {\n", indent, varName))
	propIndent := indent + "  "
	for _, k := range keys {
		propKey := formatBiomePropertyKey(k)
		val := inputs[k]
		lit := formatBiomeStringLiteral(val)
		single := fmt.Sprintf("%s%s: %s,", propIndent, propKey, lit)
		if utf8.RuneCountInString(single) <= biomeLineWidth {
			b.WriteString(single + "\n")
			continue
		}
		wrappedVal := fmt.Sprintf("%s  %s,", propIndent, lit)
		if utf8.RuneCountInString(wrappedVal) <= biomeLineWidth {
			b.WriteString(fmt.Sprintf("%s%s:\n%s\n", propIndent, propKey, wrappedVal))
			continue
		}
		chunks := splitStringForBiomeChunks(val, 68)
		if len(chunks) <= 1 {
			b.WriteString(fmt.Sprintf("%s%s:\n%s\n", propIndent, propKey, wrappedVal))
			continue
		}
		b.WriteString(fmt.Sprintf("%s%s: [\n", propIndent, propKey))
		for _, chunk := range chunks {
			b.WriteString(fmt.Sprintf("%s  %s,\n", propIndent, formatBiomeStringLiteral(chunk)))
		}
		b.WriteString(fmt.Sprintf("%s].join(\"\"),\n", propIndent))
	}
	b.WriteString(fmt.Sprintf("%s};\n", indent))
}

func splitStringForBiomeChunks(s string, maxLiteralWidth int) []string {
	if s == "" {
		return []string{""}
	}
	var chunks []string
	var cur strings.Builder
	for _, r := range s {
		next := cur.String() + string(r)
		if cur.Len() > 0 && utf8.RuneCountInString(formatBiomeStringLiteral(next)) > maxLiteralWidth {
			chunks = append(chunks, cur.String())
			cur.Reset()
		}
		cur.WriteRune(r)
	}
	if cur.Len() > 0 {
		chunks = append(chunks, cur.String())
	}
	return chunks
}

// formatBiomeStringLiteral formats a JS/TS string literal matching Biome's quoteStyle="double"
// (which switches to single quotes when the string contains more `"` than `'`) and escapes `${`
// as `\u0024{` so Biome's suspicious/noTemplateCurlyInString lint rule emits zero warnings.
func formatBiomeStringLiteral(s string) string {
	quote := byte('"')
	if strings.ContainsRune(s, '"') && strings.Count(s, "'") < strings.Count(s, `"`) {
		quote = '\''
	}
	var b strings.Builder
	b.WriteByte(quote)
	runes := []rune(s)
	for i, r := range runes {
		switch r {
		case '\\':
			b.WriteString(`\\`)
		case '\n':
			b.WriteString(`\n`)
		case '\r':
			b.WriteString(`\r`)
		case '\t':
			b.WriteString(`\t`)
		case '\b':
			b.WriteString(`\b`)
		case '\f':
			b.WriteString(`\f`)
		case '\u2028':
			b.WriteString(`\u2028`)
		case '\u2029':
			b.WriteString(`\u2029`)
		case '$':
			if i+1 < len(runes) && runes[i+1] == '{' {
				b.WriteString(`\u0024`)
			} else {
				b.WriteRune(r)
			}
		default:
			if r == rune(quote) {
				b.WriteByte('\\')
				b.WriteRune(r)
			} else if r < 0x20 || r == 0x7f {
				fmt.Fprintf(&b, `\u%04x`, r)
			} else {
				b.WriteRune(r)
			}
		}
	}
	b.WriteByte(quote)
	return b.String()
}

// formatBiomePropertyKey formats an object property key matching Biome's quoteProperties="asNeeded".
func formatBiomePropertyKey(key string) string {
	if jsIdentifierKeyRegex.MatchString(key) {
		return key
	}
	return formatBiomeStringLiteral(key)
}

// biomeNaturalCompare compares two module paths in Biome v2's natural organizeImports order:
// numeric runs compare numerically, and non-digit symbols order '_' < '-' < digits < letters.
func biomeNaturalCompare(a, b string) int {
	ia, ib := 0, 0
	for ia < len(a) && ib < len(b) {
		ca, cb := a[ia], b[ib]
		da := ca >= '0' && ca <= '9'
		db := cb >= '0' && cb <= '9'
		if da && db {
			ea := ia
			for ea < len(a) && a[ea] >= '0' && a[ea] <= '9' {
				ea++
			}
			eb := ib
			for eb < len(b) && b[eb] >= '0' && b[eb] <= '9' {
				eb++
			}
			na := strings.TrimLeft(a[ia:ea], "0")
			nb := strings.TrimLeft(b[ib:eb], "0")
			if len(na) != len(nb) {
				if len(na) < len(nb) {
					return -1
				}
				return 1
			}
			if na != nb {
				if na < nb {
					return -1
				}
				return 1
			}
			// Same numeric value: shorter raw digit sequence first (e.g. "1" before "01").
			if (ea - ia) != (eb - ib) {
				if (ea - ia) < (eb - ib) {
					return -1
				}
				return 1
			}
			ia, ib = ea, eb
			continue
		}
		if ca != cb {
			ra, rb := biomeCharRank(ca), biomeCharRank(cb)
			if ra != rb {
				if ra < rb {
					return -1
				}
				return 1
			}
			if ca < cb {
				return -1
			}
			return 1
		}
		ia++
		ib++
	}
	if len(a) < len(b) {
		return -1
	}
	if len(a) > len(b) {
		return 1
	}
	return 0
}

func biomeCharRank(c byte) int {
	switch {
	case c == '.':
		return 0
	case c == '/':
		return 1
	case c == '_':
		return 2
	case c == '-':
		return 3
	case c >= '0' && c <= '9':
		return 4
	case c >= 'A' && c <= 'Z':
		return 5 + int(c-'A')*2 + 1
	case c >= 'a' && c <= 'z':
		return 5 + int(c-'a')*2
	default:
		return 100 + int(c)
	}
}
