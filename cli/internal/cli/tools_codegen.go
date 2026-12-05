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

	biomeLineWidth = 100
)

var (
	exportRunFuncRegex     = regexp.MustCompile(`\bexport\s+(async\s+)?function\s+run\s*\(([^)]*)\)`)
	jsIdentifierKeyRegex   = regexp.MustCompile(`\A[A-Za-z_$][A-Za-z0-9_$]*\z`)
	registryImportLineRe   = regexp.MustCompile(`^\s*import\s+\{\s*[A-Za-z_$][A-Za-z0-9_$]*\s*\}\s+from\s+"\.\/([a-z0-9][a-z0-9_-]{0,47})";\s*$`)
	registryPropertyLineRe = regexp.MustCompile(`^\s*(?:"([a-z0-9][a-z0-9_-]{0,47})"|([a-z0-9][a-z0-9_-]{0,47}))\s*:\s*staticTool_[A-Za-z0-9_]+\s*,?\s*$`)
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

// RenderStaticToolFile generates a strict TypeScript StaticCustomTool implementation (zero `any`,
// zero `@ts-nocheck`, Biome-compliant formatting) from a candidate custom tool.
func RenderStaticToolFile(cand api.ToolCandidate) (string, error) {
	if err := api.ValidateToolName(cand.Name); err != nil {
		return "", err
	}
	if strings.TrimSpace(cand.Code) == "" {
		return "", fmt.Errorf("custom tool %q has empty code", cand.Name)
	}

	rewrittenCode, paramCount, err := rewriteCustomToolCode(cand.Code)
	if err != nil {
		return "", fmt.Errorf("tool %q code: %w", cand.Name, err)
	}

	ident := StaticToolIdentifier(cand.Name)
	var b strings.Builder
	b.WriteString(`import type { CustomToolContext, StaticCustomTool } from "./types";` + "\n\n")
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
		b.WriteString(bodyIndent + "  const normalizedArgs: Readonly<Record<string, unknown>> =\n")
		b.WriteString(bodyIndent + `    typeof args === "object" && args !== null && !Array.isArray(args)` + "\n")
		b.WriteString(bodyIndent + "      ? (args as Readonly<Record<string, unknown>>)\n")
		b.WriteString(bodyIndent + "      : {};\n")
		b.WriteString(bodyIndent + "  return runCustomTool(normalizedArgs);\n")
		b.WriteString(bodyIndent + "},\n")
	default:
		b.WriteString(bodyIndent + "run(args: unknown, ctx: CustomToolContext): unknown | Promise<unknown> {\n")
		b.WriteString(bodyIndent + "  const normalizedArgs: Readonly<Record<string, unknown>> =\n")
		b.WriteString(bodyIndent + `    typeof args === "object" && args !== null && !Array.isArray(args)` + "\n")
		b.WriteString(bodyIndent + "      ? (args as Readonly<Record<string, unknown>>)\n")
		b.WriteString(bodyIndent + "      : {};\n")
		b.WriteString(bodyIndent + "  return runCustomTool(normalizedArgs, ctx);\n")
		b.WriteString(bodyIndent + "},\n")
	}

	b.WriteString(closeBrace + "\n")
	return b.String(), nil
}

func rewriteCustomToolCode(raw string) (string, int, error) {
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
		typedParams = append(typedParams, annotateParam(params[0], "Readonly<Record<string, unknown>>"))
		paramCount = 1
	}
	if len(params) >= 2 {
		typedParams = append(typedParams, annotateParam(params[1], "CustomToolContext"))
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
		return fmt.Sprintf("%s: %s = %s", lhs, tsType, rhs)
	}
	return fmt.Sprintf("%s: %s", trimmed, tsType)
}

// RenderStaticToolTestFile generates a Biome-compliant, strict-TS Vitest regression test suite
// for a graduated custom tool. Invalid/truncated JSON samples are safely skipped, and a baseline
// metadata/registration smoke test is always included so Vitest never runs an empty suite.
func RenderStaticToolTestFile(cand api.ToolCandidate) (string, int, int, error) {
	if err := api.ValidateToolName(cand.Name); err != nil {
		return "", 0, 0, err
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

	included := 0
	skipped := 0
	for _, sample := range cand.Samples {
		compactArgs, okArgs := compactValidJSON(sample.ArgsJSON)
		compactOut, okOut := compactValidJSON(sample.OutputJSON)
		if !okArgs || !okOut {
			skipped++
			continue
		}
		included++
		b.WriteString("\n")
		b.WriteString(fmt.Sprintf("  it(%s, async () => {\n", formatBiomeStringLiteral(fmt.Sprintf("matches recorded invocation sample #%d", included))))
		writeBiomeJSONParseVar(&b, "    ", "args", compactArgs)
		writeBiomeJSONParseVar(&b, "    ", "expected", compactOut)
		if len(sample.Inputs) > 0 {
			writeBiomeInputsRecordVar(&b, "    ", "inputs", sample.Inputs)
			b.WriteString("    const actual = await tool.run(args, { inputs });\n")
		} else {
			b.WriteString("    const actual = await tool.run(args, { inputs: {} });\n")
		}
		b.WriteString("    expect(actual).toEqual(expected);\n")
		b.WriteString("  });\n")
	}

	if skipped > 0 {
		b.WriteString(fmt.Sprintf("\n  // Skipped %d truncated or non-JSON invocation sample(s).\n", skipped))
	}

	b.WriteString("});\n")
	return b.String(), included, skipped, nil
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
