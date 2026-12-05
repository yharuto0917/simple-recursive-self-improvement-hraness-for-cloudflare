import {
  type ArrayPattern,
  type ArrowFunctionExpression,
  type AssignmentProperty,
  type BlockStatement,
  type CallExpression,
  type CatchClause,
  type Declaration,
  type ExportNamedDeclaration,
  type Expression,
  type ForInStatement,
  type ForOfStatement,
  type ForStatement,
  type FunctionDeclaration,
  type FunctionExpression,
  type Identifier,
  type MemberExpression,
  type ModuleDeclaration,
  type NewExpression,
  type Node,
  type ObjectExpression,
  type ObjectPattern,
  type Pattern,
  type Program,
  type Property,
  parse,
  type SpreadElement,
  type Statement,
  type SwitchStatement,
  type VariableDeclaration,
} from "acorn";
import type { HarnessValidationIssue } from "./types";

const FORBIDDEN_COMMENT_DIRECTIVE_REGEX =
  /@(?:ts-ignore|ts-expect-error|ts-nocheck)\b|\bbiome-ignore\b/i;

export const ALLOWED_CUSTOM_TOOL_GLOBALS: ReadonlySet<string> = new Set([
  "Object",
  "Array",
  "String",
  "Number",
  "Boolean",
  "BigInt",
  "Math",
  "Date",
  "JSON",
  "Map",
  "Set",
  "RegExp",
  "Error",
  "TypeError",
  "RangeError",
  "SyntaxError",
  "Promise",
  "Intl",
  "TextEncoder",
  "TextDecoder",
  "URL",
  "URLSearchParams",
  "parseInt",
  "parseFloat",
  "isNaN",
  "isFinite",
  "encodeURIComponent",
  "decodeURIComponent",
  "encodeURI",
  "decodeURI",
  "structuredClone",
  "undefined",
  "NaN",
  "Infinity",
  "console",
]);

const PRIMITIVE_ALLOWED_GLOBALS: ReadonlySet<string> = new Set(["undefined", "NaN", "Infinity"]);

const CALLBACK_SAFE_ALLOWED_GLOBALS: ReadonlySet<string> = new Set([
  "Number",
  "String",
  "Boolean",
  "BigInt",
  "parseInt",
  "parseFloat",
  "isNaN",
  "isFinite",
  "encodeURIComponent",
  "decodeURIComponent",
  "encodeURI",
  "decodeURI",
  "structuredClone",
]);

const SAFE_GLOBAL_VALUE_PROPERTIES: ReadonlyMap<string, ReadonlySet<string>> = new Map([
  ["Math", new Set(["E", "LN2", "LN10", "LOG2E", "LOG10E", "PI", "SQRT1_2", "SQRT2"])],
  [
    "Number",
    new Set([
      "EPSILON",
      "MAX_SAFE_INTEGER",
      "MAX_VALUE",
      "MIN_SAFE_INTEGER",
      "MIN_VALUE",
      "NEGATIVE_INFINITY",
      "NaN",
      "POSITIVE_INFINITY",
    ]),
  ],
]);

export const FORBIDDEN_CUSTOM_TOOL_PROPERTIES: ReadonlySet<string> = new Set([
  "constructor",
  "__proto__",
  "prototype",
  "__defineGetter__",
  "__defineSetter__",
  "__lookupGetter__",
  "__lookupSetter__",
  "call",
  "apply",
  "bind",
]);

const FORBIDDEN_OBJECT_META_METHODS: ReadonlySet<string> = new Set([
  "defineProperty",
  "defineProperties",
  "setPrototypeOf",
  "getPrototypeOf",
  "getOwnPropertyDescriptor",
  "getOwnPropertyDescriptors",
]);

const FORBIDDEN_ERROR_GLOBALS: ReadonlySet<string> = new Set([
  "Error",
  "TypeError",
  "RangeError",
  "SyntaxError",
]);

const FORBIDDEN_ERROR_PROPERTIES: ReadonlySet<string> = new Set([
  "captureStackTrace",
  "prepareStackTrace",
  "stackTraceLimit",
]);

const SAFE_CALLBACK_RECEIVER_METHODS: ReadonlySet<string> = new Set([
  "map",
  "filter",
  "flatMap",
  "some",
  "every",
  "find",
  "findIndex",
  "findLast",
  "findLastIndex",
]);

const CALLBACK_SINK_METHODS: ReadonlyMap<string, readonly number[]> = new Map([
  ["then", [0, 1]],
  ["catch", [0]],
  ["finally", [0]],
  ["map", [0]],
  ["filter", [0]],
  ["flatMap", [0]],
  ["forEach", [0]],
  ["find", [0]],
  ["findIndex", [0]],
  ["findLast", [0]],
  ["findLastIndex", [0]],
  ["some", [0]],
  ["every", [0]],
  ["reduce", [0]],
  ["reduceRight", [0]],
  ["sort", [0]],
  ["toSorted", [0]],
]);

const RECEIVER_ELEMENT_CALLBACK_METHODS: ReadonlySet<string> = new Set([
  "then",
  "map",
  "filter",
  "flatMap",
  "forEach",
  "find",
  "findIndex",
  "findLast",
  "findLastIndex",
  "some",
  "every",
]);

const REDUCE_CALLBACK_METHODS: ReadonlySet<string> = new Set(["reduce", "reduceRight"]);

const CONTAINER_MUTATOR_METHODS: ReadonlySet<string> = new Set([
  "push",
  "unshift",
  "splice",
  "fill",
  "set",
  "add",
]);

const CONTAINER_READ_METHODS: ReadonlySet<string> = new Set([
  "pop",
  "shift",
  "at",
  "slice",
  "concat",
  "flat",
  "values",
  "entries",
  "get",
  "find",
  "findLast",
  "reduce",
  "reduceRight",
  "filter",
  "sort",
  "toSorted",
  "reverse",
  "toReversed",
  "toSpliced",
  "valueOf",
]);

const OBJECT_CONTAINER_STATIC_METHODS: ReadonlySet<string> = new Set([
  "values",
  "entries",
  "fromEntries",
  "assign",
]);

const PROMISE_CONTAINER_STATIC_METHODS: ReadonlySet<string> = new Set([
  "resolve",
  "all",
  "race",
  "any",
  "allSettled",
]);

const MAX_FIXED_POINT_ITERATIONS = 8;
const MAX_SUMMARY_DEPTH = 4;
const WILDCARD_TAINTED_PROP = "*";

export interface ValidateCustomToolAstOptions {
  readonly requireRunExport?: boolean;
  readonly toolKey?: string;
  readonly codePath?: string;
}

type FunctionAstNode = FunctionDeclaration | FunctionExpression | ArrowFunctionExpression;

type ExprPosition =
  | "value"
  | "call-callee"
  | "new-callee"
  | "member-object"
  | "instanceof-rhs"
  | "callback-safe-arg";

interface FunctionSummary {
  returnsTainted: boolean;
  readonly returnsParamIndices: Set<number>;
  readonly callableParamIndices: Set<number>;
  readonly passesTaintedToParamIndices: Set<number>;
  readonly returnedTaintedProps: Set<string>;
  readonly returnedPropParamIndices: Map<string, Set<number>>;
  readonly returnedPropSummaries: Map<string, FunctionSummary>;
  returnedFnSummary: FunctionSummary | null;
}

interface LexicalScope {
  readonly bindings: Set<string>;
  readonly constStrings: Map<string, string>;
  readonly taintedBindings: Set<string>;
  readonly functionBindings: Set<string>;
  readonly plainObjectBindings: Set<string>;
  readonly functionSummaries: Map<string, FunctionSummary>;
  readonly containerSummaries: Map<string, FunctionSummary>;
  readonly taintedProps: Map<string, Set<string>>;
  readonly propSummaries: Map<string, Map<string, FunctionSummary>>;
  readonly customMethods: Map<string, Set<string>>;
}

interface AnalysisState {
  readonly scopeMap: Map<Node, LexicalScope>;
  readonly fnNodeSummaries: Map<FunctionAstNode, FunctionSummary>;
  readonly scopes: LexicalScope[];
}

interface PropagationContext extends AnalysisState {
  changed: boolean;
}

interface WalkContext extends AnalysisState {
  readonly codePath: string;
  readonly label: string;
  readonly issues: HarnessValidationIssue[];
  readonly emittedKeys: Set<string>;
}

interface ActiveFunctionTracking {
  readonly summary: FunctionSummary;
  readonly fnScope: LexicalScope;
  readonly paramOrigins: Map<string, Set<number>>;
}

function createFunctionSummary(): FunctionSummary {
  return {
    returnsTainted: false,
    returnsParamIndices: new Set<number>(),
    callableParamIndices: new Set<number>(),
    passesTaintedToParamIndices: new Set<number>(),
    returnedTaintedProps: new Set<string>(),
    returnedPropParamIndices: new Map<string, Set<number>>(),
    returnedPropSummaries: new Map<string, FunctionSummary>(),
    returnedFnSummary: null,
  };
}

function hasAnyReturnedPropParamIndex(summary: FunctionSummary, paramIndex: number): boolean {
  for (const indices of summary.returnedPropParamIndices.values()) {
    if (indices.has(paramIndex)) {
      return true;
    }
  }
  return false;
}

function mergeFunctionSummary(
  target: FunctionSummary,
  source: FunctionSummary,
  depth = 0,
): boolean {
  if (depth >= MAX_SUMMARY_DEPTH || target === source) {
    return false;
  }
  let changed = false;
  if (source.returnsTainted && !target.returnsTainted) {
    target.returnsTainted = true;
    changed = true;
  }
  for (const idx of source.returnsParamIndices) {
    if (!target.returnsParamIndices.has(idx)) {
      target.returnsParamIndices.add(idx);
      changed = true;
    }
  }
  for (const idx of source.callableParamIndices) {
    if (!target.callableParamIndices.has(idx)) {
      target.callableParamIndices.add(idx);
      changed = true;
    }
  }
  for (const idx of source.passesTaintedToParamIndices) {
    if (!target.passesTaintedToParamIndices.has(idx)) {
      target.passesTaintedToParamIndices.add(idx);
      changed = true;
    }
  }
  for (const prop of source.returnedTaintedProps) {
    if (!target.returnedTaintedProps.has(prop)) {
      target.returnedTaintedProps.add(prop);
      changed = true;
    }
  }
  for (const [prop, indices] of source.returnedPropParamIndices) {
    let targetSet = target.returnedPropParamIndices.get(prop);
    if (targetSet === undefined) {
      targetSet = new Set<number>();
      target.returnedPropParamIndices.set(prop, targetSet);
    }
    for (const idx of indices) {
      if (!targetSet.has(idx)) {
        targetSet.add(idx);
        changed = true;
      }
    }
  }
  for (const [prop, propSummary] of source.returnedPropSummaries) {
    let targetPropSummary = target.returnedPropSummaries.get(prop);
    if (targetPropSummary === undefined) {
      targetPropSummary = createFunctionSummary();
      target.returnedPropSummaries.set(prop, targetPropSummary);
    }
    if (mergeFunctionSummary(targetPropSummary, propSummary, depth + 1)) {
      changed = true;
    }
  }
  if (source.returnedFnSummary !== null) {
    if (target.returnedFnSummary === null) {
      target.returnedFnSummary = createFunctionSummary();
    }
    if (mergeFunctionSummary(target.returnedFnSummary, source.returnedFnSummary, depth + 1)) {
      changed = true;
    }
  }
  return changed;
}

function createScope(): LexicalScope {
  return {
    bindings: new Set<string>(),
    constStrings: new Map<string, string>(),
    taintedBindings: new Set<string>(),
    functionBindings: new Set<string>(),
    plainObjectBindings: new Set<string>(),
    functionSummaries: new Map<string, FunctionSummary>(),
    containerSummaries: new Map<string, FunctionSummary>(),
    taintedProps: new Map<string, Set<string>>(),
    propSummaries: new Map<string, Map<string, FunctionSummary>>(),
    customMethods: new Map<string, Set<string>>(),
  };
}

function getOrCreateScope(scopeMap: Map<Node, LexicalScope>, owner: Node): LexicalScope {
  let scope = scopeMap.get(owner);
  if (scope === undefined) {
    scope = createScope();
    scopeMap.set(owner, scope);
  }
  return scope;
}

function getOrCreateFnSummary(
  fnNodeSummaries: Map<FunctionAstNode, FunctionSummary>,
  fn: FunctionAstNode,
): FunctionSummary {
  let summary = fnNodeSummaries.get(fn);
  if (summary === undefined) {
    summary = createFunctionSummary();
    fnNodeSummaries.set(fn, summary);
  }
  return summary;
}

function pushUniqueIssue(
  ctx: WalkContext,
  code: "INVALID_CUSTOM_TOOL_CODE" | "UNSAFE_CUSTOM_TOOL_CODE",
  dedupKey: string,
  message: string,
): void {
  const key = `${code}:${dedupKey}`;
  if (ctx.emittedKeys.has(key)) {
    return;
  }
  ctx.emittedKeys.add(key);
  ctx.issues.push({
    code,
    path: ctx.codePath,
    message,
  });
}

function pushUnsafe(ctx: WalkContext, dedupKey: string, detail: string): void {
  pushUniqueIssue(
    ctx,
    "UNSAFE_CUSTOM_TOOL_CODE",
    dedupKey,
    `${ctx.label} contains disallowed construct: ${detail}. Custom tools must be pure portable ESM JavaScript.`,
  );
}

function findDefiningScope(name: string, scopes: readonly LexicalScope[]): LexicalScope | null {
  for (let i = scopes.length - 1; i >= 0; i -= 1) {
    const scope = scopes[i];
    if (scope?.bindings.has(name)) {
      return scope;
    }
  }
  return null;
}

function isBoundInScopes(name: string, scopes: readonly LexicalScope[]): boolean {
  return findDefiningScope(name, scopes) !== null;
}

function resolveConstString(name: string, scopes: readonly LexicalScope[]): string | null {
  const scope = findDefiningScope(name, scopes);
  return scope?.constStrings.get(name) ?? null;
}

function isTaintedBinding(name: string, scopes: readonly LexicalScope[]): boolean {
  const scope = findDefiningScope(name, scopes);
  return scope?.taintedBindings.has(name) ?? false;
}

function isFunctionBinding(name: string, scopes: readonly LexicalScope[]): boolean {
  const scope = findDefiningScope(name, scopes);
  return scope?.functionBindings.has(name) ?? false;
}

function getBindingFunctionSummary(
  name: string,
  scopes: readonly LexicalScope[],
): FunctionSummary | null {
  const scope = findDefiningScope(name, scopes);
  return scope?.functionSummaries.get(name) ?? null;
}

function getBindingContainerSummary(
  name: string,
  scopes: readonly LexicalScope[],
): FunctionSummary | null {
  const scope = findDefiningScope(name, scopes);
  return scope?.containerSummaries.get(name) ?? null;
}

function isBindingPropTainted(
  bindingName: string,
  propName: string,
  scopes: readonly LexicalScope[],
): boolean {
  const scope = findDefiningScope(bindingName, scopes);
  const props = scope?.taintedProps.get(bindingName);
  return props !== undefined && (props.has(propName) || props.has(WILDCARD_TAINTED_PROP));
}

function isPlainObjectBinding(name: string, scopes: readonly LexicalScope[]): boolean {
  const scope = findDefiningScope(name, scopes);
  return scope?.plainObjectBindings.has(name) ?? false;
}

function markBindingPlainObject(name: string, propCtx: PropagationContext): void {
  const scope = findDefiningScope(name, propCtx.scopes);
  if (scope !== null && !scope.plainObjectBindings.has(name)) {
    scope.plainObjectBindings.add(name);
    propCtx.changed = true;
  }
}

function hasBindingAnyTaintedProp(bindingName: string, scopes: readonly LexicalScope[]): boolean {
  const scope = findDefiningScope(bindingName, scopes);
  const props = scope?.taintedProps.get(bindingName);
  return props !== undefined && props.size > 0;
}

function getBindingPropSummary(
  bindingName: string,
  propName: string,
  scopes: readonly LexicalScope[],
): FunctionSummary | null {
  const scope = findDefiningScope(bindingName, scopes);
  return scope?.propSummaries.get(bindingName)?.get(propName) ?? null;
}

function hasBindingCustomMethod(
  bindingName: string,
  methodName: string,
  scopes: readonly LexicalScope[],
): boolean {
  const scope = findDefiningScope(bindingName, scopes);
  return scope?.customMethods.get(bindingName)?.has(methodName) ?? false;
}

function markBindingTainted(name: string, propCtx: PropagationContext): void {
  const scope = findDefiningScope(name, propCtx.scopes);
  if (scope !== null && !scope.taintedBindings.has(name)) {
    scope.taintedBindings.add(name);
    propCtx.changed = true;
  }
}

function markBindingFunction(name: string, propCtx: PropagationContext): void {
  const scope = findDefiningScope(name, propCtx.scopes);
  if (scope !== null && !scope.functionBindings.has(name)) {
    scope.functionBindings.add(name);
    propCtx.changed = true;
  }
}

function attachBindingFunctionSummary(
  name: string,
  source: FunctionSummary,
  propCtx: PropagationContext,
): void {
  const scope = findDefiningScope(name, propCtx.scopes);
  if (scope === null) {
    return;
  }
  let target = scope.functionSummaries.get(name);
  if (target === undefined) {
    target = createFunctionSummary();
    scope.functionSummaries.set(name, target);
  }
  if (mergeFunctionSummary(target, source)) {
    propCtx.changed = true;
  }
}

function attachBindingContainerSummary(
  name: string,
  source: FunctionSummary,
  propCtx: PropagationContext,
): void {
  const scope = findDefiningScope(name, propCtx.scopes);
  if (scope === null) {
    return;
  }
  let target = scope.containerSummaries.get(name);
  if (target === undefined) {
    target = createFunctionSummary();
    scope.containerSummaries.set(name, target);
  }
  if (mergeFunctionSummary(target, source)) {
    propCtx.changed = true;
  }
}

function markBindingPropTainted(
  bindingName: string,
  propName: string,
  propCtx: PropagationContext,
): void {
  const scope = findDefiningScope(bindingName, propCtx.scopes);
  if (scope === null) {
    return;
  }
  let props = scope.taintedProps.get(bindingName);
  if (props === undefined) {
    props = new Set<string>();
    scope.taintedProps.set(bindingName, props);
  }
  if (!props.has(propName)) {
    props.add(propName);
    propCtx.changed = true;
  }
}

function attachBindingPropSummary(
  bindingName: string,
  propName: string,
  source: FunctionSummary,
  propCtx: PropagationContext,
): void {
  const scope = findDefiningScope(bindingName, propCtx.scopes);
  if (scope === null) {
    return;
  }
  let propMap = scope.propSummaries.get(bindingName);
  if (propMap === undefined) {
    propMap = new Map<string, FunctionSummary>();
    scope.propSummaries.set(bindingName, propMap);
  }
  let target = propMap.get(propName);
  if (target === undefined) {
    target = createFunctionSummary();
    propMap.set(propName, target);
  }
  if (mergeFunctionSummary(target, source)) {
    propCtx.changed = true;
  }
}

function markBindingCustomMethod(
  bindingName: string,
  methodName: string,
  propCtx: PropagationContext,
): void {
  const scope = findDefiningScope(bindingName, propCtx.scopes);
  if (scope === null) {
    return;
  }
  let methods = scope.customMethods.get(bindingName);
  if (methods === undefined) {
    methods = new Set<string>();
    scope.customMethods.set(bindingName, methods);
  }
  if (!methods.has(methodName)) {
    methods.add(methodName);
    propCtx.changed = true;
  }
}

function unwrapParens(expr: Expression): Expression {
  let current: Expression = expr;
  while (current.type === "ParenthesizedExpression") {
    current = current.expression;
  }
  return current;
}

function unwrapExpression(expr: Expression): Expression {
  let current: Expression = expr;
  while (true) {
    if (current.type === "ParenthesizedExpression") {
      current = current.expression;
      continue;
    }
    if (current.type === "ChainExpression") {
      current = current.expression;
      continue;
    }
    if (current.type === "SequenceExpression" && current.expressions.length > 0) {
      const last = current.expressions[current.expressions.length - 1];
      if (last !== undefined) {
        current = last;
        continue;
      }
    }
    return current;
  }
}

function isUnboundAllowedGlobal(node: Expression, scopes: readonly LexicalScope[]): string | null {
  const unwrapped = unwrapExpression(node);
  if (
    unwrapped.type === "Identifier" &&
    !isBoundInScopes(unwrapped.name, scopes) &&
    ALLOWED_CUSTOM_TOOL_GLOBALS.has(unwrapped.name)
  ) {
    return unwrapped.name;
  }
  return null;
}

function getUnboundGlobalRootName(
  expr: Expression,
  scopes: readonly LexicalScope[],
): string | null {
  const unwrapped = unwrapExpression(expr);
  if (unwrapped.type === "Identifier") {
    if (
      !isBoundInScopes(unwrapped.name, scopes) &&
      ALLOWED_CUSTOM_TOOL_GLOBALS.has(unwrapped.name) &&
      !PRIMITIVE_ALLOWED_GLOBALS.has(unwrapped.name)
    ) {
      return unwrapped.name;
    }
    return null;
  }
  if (unwrapped.type === "MemberExpression" && unwrapped.object.type !== "Super") {
    return getUnboundGlobalRootName(unwrapped.object, scopes);
  }
  return null;
}

function isDirectSafeGlobalConstant(
  node: MemberExpression,
  scopes: readonly LexicalScope[],
): boolean {
  if (node.computed || node.property.type !== "Identifier") {
    return false;
  }
  if (node.object.type !== "Identifier" || isBoundInScopes(node.object.name, scopes)) {
    return false;
  }
  const allowedProps = SAFE_GLOBAL_VALUE_PROPERTIES.get(node.object.name);
  return allowedProps?.has(node.property.name) === true;
}

function getStaticPropertyKeyName(prop: Property): string | null {
  if (prop.computed) {
    return null;
  }
  if (prop.key.type === "Identifier") {
    return prop.key.name;
  }
  if (prop.key.type === "Literal" && typeof prop.key.value === "string") {
    return prop.key.value;
  }
  return null;
}

function resolveStaticString(
  expr: Expression,
  scopes: readonly LexicalScope[],
  depth = 0,
): string | null {
  if (depth > 16) {
    return null;
  }
  if (expr.type === "ParenthesizedExpression") {
    return resolveStaticString(expr.expression, scopes, depth + 1);
  }
  if (expr.type === "Literal") {
    return typeof expr.value === "string" ? expr.value : null;
  }
  if (expr.type === "Identifier") {
    return resolveConstString(expr.name, scopes);
  }
  if (expr.type === "TemplateLiteral") {
    let acc = "";
    for (let i = 0; i < expr.quasis.length; i += 1) {
      const quasi = expr.quasis[i];
      if (quasi !== undefined) {
        acc += quasi.value.cooked ?? quasi.value.raw;
      }
      if (i < expr.expressions.length) {
        const subExpr = expr.expressions[i];
        if (subExpr === undefined) {
          return null;
        }
        const subVal = resolveStaticString(subExpr, scopes, depth + 1);
        if (subVal === null) {
          return null;
        }
        acc += subVal;
      }
    }
    return acc;
  }
  if (expr.type === "BinaryExpression" && expr.operator === "+") {
    if (expr.left.type === "PrivateIdentifier") {
      return null;
    }
    const leftVal = resolveStaticString(expr.left, scopes, depth + 1);
    const rightVal = resolveStaticString(expr.right, scopes, depth + 1);
    if (leftVal !== null && rightVal !== null) {
      return leftVal + rightVal;
    }
  }
  return null;
}

function checkForbiddenLiteralsInKeyExpr(expr: Expression, ctx: WalkContext): void {
  const staticVal = resolveStaticString(expr, ctx.scopes);
  if (staticVal !== null && FORBIDDEN_CUSTOM_TOOL_PROPERTIES.has(staticVal)) {
    pushUnsafe(ctx, `prop:${staticVal}`, `access to forbidden property "${staticVal}"`);
  }

  if (expr.type === "Literal" && typeof expr.value === "string") {
    if (FORBIDDEN_CUSTOM_TOOL_PROPERTIES.has(expr.value)) {
      pushUnsafe(ctx, `prop:${expr.value}`, `access to forbidden property "${expr.value}"`);
    }
    return;
  }
  if (expr.type === "TemplateLiteral") {
    for (const quasi of expr.quasis) {
      const text = quasi.value.cooked ?? quasi.value.raw;
      if (FORBIDDEN_CUSTOM_TOOL_PROPERTIES.has(text)) {
        pushUnsafe(ctx, `prop:${text}`, `access to forbidden property "${text}"`);
      }
    }
    for (const sub of expr.expressions) {
      checkForbiddenLiteralsInKeyExpr(sub, ctx);
    }
    return;
  }
  if (expr.type === "BinaryExpression" && expr.left.type !== "PrivateIdentifier") {
    checkForbiddenLiteralsInKeyExpr(expr.left, ctx);
    checkForbiddenLiteralsInKeyExpr(expr.right, ctx);
    return;
  }
  if (expr.type === "ConditionalExpression") {
    checkForbiddenLiteralsInKeyExpr(expr.test, ctx);
    checkForbiddenLiteralsInKeyExpr(expr.consequent, ctx);
    checkForbiddenLiteralsInKeyExpr(expr.alternate, ctx);
    return;
  }
  if (expr.type === "LogicalExpression") {
    checkForbiddenLiteralsInKeyExpr(expr.left, ctx);
    checkForbiddenLiteralsInKeyExpr(expr.right, ctx);
    return;
  }
  if (expr.type === "ParenthesizedExpression") {
    checkForbiddenLiteralsInKeyExpr(expr.expression, ctx);
    return;
  }
  if (expr.type === "UnaryExpression" || expr.type === "AwaitExpression") {
    checkForbiddenLiteralsInKeyExpr(expr.argument, ctx);
    return;
  }
  if (expr.type === "ChainExpression") {
    checkForbiddenLiteralsInKeyExpr(expr.expression, ctx);
    return;
  }
  if (expr.type === "SequenceExpression") {
    for (const sub of expr.expressions) {
      checkForbiddenLiteralsInKeyExpr(sub, ctx);
    }
    return;
  }
  if (expr.type === "ArrayExpression") {
    for (const el of expr.elements) {
      if (el === null) {
        continue;
      }
      checkForbiddenLiteralsInKeyExpr(el.type === "SpreadElement" ? el.argument : el, ctx);
    }
    return;
  }
  if (expr.type === "ObjectExpression") {
    for (const prop of expr.properties) {
      if (prop.type === "SpreadElement") {
        checkForbiddenLiteralsInKeyExpr(prop.argument, ctx);
      } else {
        checkForbiddenLiteralsInKeyExpr(prop.key, ctx);
        checkForbiddenLiteralsInKeyExpr(prop.value, ctx);
      }
    }
    return;
  }
  if (expr.type === "MemberExpression") {
    if (expr.object.type !== "Super") {
      checkForbiddenLiteralsInKeyExpr(expr.object, ctx);
    }
    if (expr.property.type !== "PrivateIdentifier") {
      checkForbiddenLiteralsInKeyExpr(expr.property, ctx);
    }
    return;
  }
  if (expr.type === "CallExpression" || expr.type === "NewExpression") {
    if (expr.callee.type !== "Super") {
      checkForbiddenLiteralsInKeyExpr(expr.callee, ctx);
    }
    for (const arg of expr.arguments) {
      checkForbiddenLiteralsInKeyExpr(arg.type === "SpreadElement" ? arg.argument : arg, ctx);
    }
  }
}

function collectPatternBindings(pattern: Pattern, target: Set<string>): void {
  switch (pattern.type) {
    case "Identifier":
      target.add(pattern.name);
      return;
    case "ObjectPattern":
      for (const prop of pattern.properties) {
        if (prop.type === "RestElement") {
          collectPatternBindings(prop.argument, target);
        } else {
          collectPatternBindings(prop.value, target);
        }
      }
      return;
    case "ArrayPattern":
      for (const element of pattern.elements) {
        if (element !== null) {
          collectPatternBindings(element, target);
        }
      }
      return;
    case "RestElement":
      collectPatternBindings(pattern.argument, target);
      return;
    case "AssignmentPattern":
      collectPatternBindings(pattern.left, target);
      return;
    case "MemberExpression":
      return;
  }
}

function hoistVarBindingsInStatement(
  stmt: Statement | ModuleDeclaration,
  target: Set<string>,
): void {
  switch (stmt.type) {
    case "VariableDeclaration":
      if (stmt.kind === "var") {
        for (const decl of stmt.declarations) {
          collectPatternBindings(decl.id, target);
        }
      }
      return;
    case "ExportNamedDeclaration":
      if (stmt.declaration !== null && stmt.declaration !== undefined) {
        hoistVarBindingsInStatement(stmt.declaration, target);
      }
      return;
    case "BlockStatement":
      for (const child of stmt.body) {
        hoistVarBindingsInStatement(child, target);
      }
      return;
    case "IfStatement":
      hoistVarBindingsInStatement(stmt.consequent, target);
      if (stmt.alternate !== null && stmt.alternate !== undefined) {
        hoistVarBindingsInStatement(stmt.alternate, target);
      }
      return;
    case "SwitchStatement":
      for (const switchCase of stmt.cases) {
        for (const child of switchCase.consequent) {
          hoistVarBindingsInStatement(child, target);
        }
      }
      return;
    case "TryStatement":
      hoistVarBindingsInStatement(stmt.block, target);
      if (stmt.handler !== null && stmt.handler !== undefined) {
        hoistVarBindingsInStatement(stmt.handler.body, target);
      }
      if (stmt.finalizer !== null && stmt.finalizer !== undefined) {
        hoistVarBindingsInStatement(stmt.finalizer, target);
      }
      return;
    case "WhileStatement":
    case "DoWhileStatement":
      hoistVarBindingsInStatement(stmt.body, target);
      return;
    case "ForStatement":
      if (
        stmt.init !== null &&
        stmt.init !== undefined &&
        stmt.init.type === "VariableDeclaration"
      ) {
        hoistVarBindingsInStatement(stmt.init, target);
      }
      hoistVarBindingsInStatement(stmt.body, target);
      return;
    case "ForInStatement":
    case "ForOfStatement":
      if (stmt.left.type === "VariableDeclaration") {
        hoistVarBindingsInStatement(stmt.left, target);
      }
      hoistVarBindingsInStatement(stmt.body, target);
      return;
    case "LabeledStatement":
      hoistVarBindingsInStatement(stmt.body, target);
      return;
    default:
      // Do NOT cross into nested FunctionDeclaration / ClassDeclaration scopes.
      return;
  }
}

function collectBlockLexicalBindings(
  statements: readonly (Statement | ModuleDeclaration)[],
  scope: LexicalScope,
  fnNodeSummaries: Map<FunctionAstNode, FunctionSummary>,
): void {
  for (const stmt of statements) {
    if (stmt.type === "FunctionDeclaration" && stmt.id !== null) {
      scope.bindings.add(stmt.id.name);
      scope.functionBindings.add(stmt.id.name);
      scope.functionSummaries.set(stmt.id.name, getOrCreateFnSummary(fnNodeSummaries, stmt));
    } else if (
      stmt.type === "VariableDeclaration" &&
      (stmt.kind === "let" || stmt.kind === "const")
    ) {
      for (const decl of stmt.declarations) {
        collectPatternBindings(decl.id, scope.bindings);
      }
    } else if (stmt.type === "ExportNamedDeclaration" && stmt.declaration != null) {
      const decl: Declaration = stmt.declaration;
      if (decl.type === "FunctionDeclaration" && decl.id !== null) {
        scope.bindings.add(decl.id.name);
        scope.functionBindings.add(decl.id.name);
        scope.functionSummaries.set(decl.id.name, getOrCreateFnSummary(fnNodeSummaries, decl));
      } else if (
        decl.type === "VariableDeclaration" &&
        (decl.kind === "let" || decl.kind === "const")
      ) {
        for (const item of decl.declarations) {
          collectPatternBindings(item.id, scope.bindings);
        }
      }
    }
  }
}

function resolveExpressionFunctionSummary(
  expr: Expression,
  state: AnalysisState,
  depth = 0,
): FunctionSummary | null {
  if (depth > 8) {
    return null;
  }
  const unwrapped = unwrapExpression(expr);
  switch (unwrapped.type) {
    case "ArrowFunctionExpression":
    case "FunctionExpression":
      return state.fnNodeSummaries.get(unwrapped) ?? null;
    case "Identifier":
      return getBindingFunctionSummary(unwrapped.name, state.scopes);
    case "MemberExpression": {
      if (
        unwrapped.computed ||
        unwrapped.object.type === "Super" ||
        unwrapped.property.type !== "Identifier"
      ) {
        return null;
      }
      const propName = unwrapped.property.name;
      const obj = unwrapExpression(unwrapped.object);
      if (obj.type === "Identifier") {
        return getBindingPropSummary(obj.name, propName, state.scopes);
      }
      if (obj.type === "ObjectExpression") {
        for (const prop of obj.properties) {
          if (prop.type === "Property" && getStaticPropertyKeyName(prop) === propName) {
            return resolveExpressionFunctionSummary(prop.value, state, depth + 1);
          }
        }
      }
      if (obj.type === "CallExpression" && obj.callee.type !== "Super") {
        const calleeSum = resolveExpressionFunctionSummary(obj.callee, state, depth + 1);
        return calleeSum?.returnedPropSummaries.get(propName) ?? null;
      }
      return null;
    }
    case "CallExpression": {
      if (unwrapped.callee.type === "Super") {
        return null;
      }
      const calleeSum = resolveExpressionFunctionSummary(unwrapped.callee, state, depth + 1);
      if (calleeSum?.returnedFnSummary !== null && calleeSum?.returnedFnSummary !== undefined) {
        return calleeSum.returnedFnSummary;
      }
      const unwrappedCallee = unwrapExpression(unwrapped.callee);
      if (
        unwrappedCallee.type === "MemberExpression" &&
        !unwrappedCallee.computed &&
        unwrappedCallee.object.type !== "Super" &&
        unwrappedCallee.property.type === "Identifier" &&
        CONTAINER_READ_METHODS.has(unwrappedCallee.property.name)
      ) {
        return resolveContainerSummary(unwrappedCallee.object, state, depth + 1);
      }
      return null;
    }
    case "ConditionalExpression": {
      const merged = createFunctionSummary();
      const left = resolveExpressionFunctionSummary(unwrapped.consequent, state, depth + 1);
      const right = resolveExpressionFunctionSummary(unwrapped.alternate, state, depth + 1);
      if (left === null && right === null) {
        return null;
      }
      if (left !== null) {
        mergeFunctionSummary(merged, left);
      }
      if (right !== null) {
        mergeFunctionSummary(merged, right);
      }
      return merged;
    }
    case "LogicalExpression": {
      const merged = createFunctionSummary();
      const left = resolveExpressionFunctionSummary(unwrapped.left, state, depth + 1);
      const right = resolveExpressionFunctionSummary(unwrapped.right, state, depth + 1);
      if (left === null && right === null) {
        return null;
      }
      if (left !== null) {
        mergeFunctionSummary(merged, left);
      }
      if (right !== null) {
        mergeFunctionSummary(merged, right);
      }
      return merged;
    }
    default:
      return null;
  }
}

function resolveContainerSummary(
  expr: Expression,
  state: AnalysisState,
  depth = 0,
): FunctionSummary | null {
  if (depth > 8) {
    return null;
  }
  const unwrapped = unwrapExpression(expr);
  if (unwrapped.type === "Identifier") {
    return getBindingContainerSummary(unwrapped.name, state.scopes);
  }
  if (unwrapped.type === "ArrayExpression") {
    const merged = createFunctionSummary();
    let found = false;
    for (const el of unwrapped.elements) {
      if (el === null) {
        continue;
      }
      const sub =
        el.type === "SpreadElement"
          ? resolveContainerSummary(el.argument, state, depth + 1)
          : resolveExpressionFunctionSummary(el, state, depth + 1);
      if (sub !== null) {
        mergeFunctionSummary(merged, sub);
        found = true;
      }
    }
    return found ? merged : null;
  }
  return null;
}

function isExpressionFunctionValue(expr: Expression, state: AnalysisState, depth = 0): boolean {
  if (depth > 8) {
    return false;
  }
  const unwrapped = unwrapExpression(expr);
  if (unwrapped.type === "ArrowFunctionExpression" || unwrapped.type === "FunctionExpression") {
    return true;
  }
  if (unwrapped.type === "Identifier") {
    return isFunctionBinding(unwrapped.name, state.scopes);
  }
  if (unwrapped.type === "ConditionalExpression") {
    return (
      isExpressionFunctionValue(unwrapped.consequent, state, depth + 1) ||
      isExpressionFunctionValue(unwrapped.alternate, state, depth + 1)
    );
  }
  if (unwrapped.type === "LogicalExpression") {
    return (
      isExpressionFunctionValue(unwrapped.left, state, depth + 1) ||
      isExpressionFunctionValue(unwrapped.right, state, depth + 1)
    );
  }
  return false;
}

function isObjectLiteralPropTainted(
  objExpr: ObjectExpression,
  propName: string,
  state: AnalysisState,
  depth: number,
): boolean {
  for (const prop of objExpr.properties) {
    if (prop.type === "SpreadElement") {
      const spreadObj = unwrapExpression(prop.argument);
      if (
        spreadObj.type === "Identifier" &&
        (isBindingPropTainted(spreadObj.name, propName, state.scopes) ||
          isTaintedBinding(spreadObj.name, state.scopes))
      ) {
        return true;
      }
      if (
        spreadObj.type === "ObjectExpression" &&
        isObjectLiteralPropTainted(spreadObj, propName, state, depth + 1)
      ) {
        return true;
      }
      if (isExpressionTainted(prop.argument, state, depth + 1)) {
        return true;
      }
    } else if (prop.computed) {
      const resolvedKey = resolveStaticString(prop.key, state.scopes);
      if (
        (resolvedKey === null || resolvedKey === propName) &&
        isExpressionTainted(prop.value, state, depth + 1)
      ) {
        return true;
      }
    } else if (getStaticPropertyKeyName(prop) === propName) {
      if (isExpressionTainted(prop.value, state, depth + 1)) {
        return true;
      }
    }
  }
  return false;
}

function isMemberPropertyTainted(
  member: MemberExpression,
  state: AnalysisState,
  depth = 0,
): boolean {
  if (depth > 10 || member.computed || member.object.type === "Super") {
    return false;
  }
  if (member.property.type !== "Identifier") {
    return false;
  }
  const propName = member.property.name;
  const obj = unwrapExpression(member.object);
  if (obj.type === "Identifier") {
    return isBindingPropTainted(obj.name, propName, state.scopes);
  }
  if (obj.type === "ObjectExpression") {
    return isObjectLiteralPropTainted(obj, propName, state, depth + 1);
  }
  if (obj.type === "CallExpression" && obj.callee.type !== "Super") {
    const objCallee = unwrapExpression(obj.callee);
    if (
      objCallee.type === "MemberExpression" &&
      !objCallee.computed &&
      objCallee.object.type !== "Super" &&
      objCallee.property.type === "Identifier" &&
      isUnboundAllowedGlobal(objCallee.object, state.scopes) === "Object" &&
      objCallee.property.name === "assign"
    ) {
      for (let i = 1; i < obj.arguments.length; i += 1) {
        const arg = obj.arguments[i];
        if (arg === undefined) {
          continue;
        }
        const sub = arg.type === "SpreadElement" ? arg.argument : arg;
        const unwrappedSub = unwrapExpression(sub);
        if (
          unwrappedSub.type === "ObjectExpression" &&
          isObjectLiteralPropTainted(unwrappedSub, propName, state, depth + 1)
        ) {
          return true;
        }
        if (
          unwrappedSub.type === "Identifier" &&
          (isBindingPropTainted(unwrappedSub.name, propName, state.scopes) ||
            isTaintedBinding(unwrappedSub.name, state.scopes))
        ) {
          return true;
        }
        if (isExpressionTainted(sub, state, depth + 1)) {
          return true;
        }
      }
    }
    if (
      objCallee.type === "MemberExpression" &&
      !objCallee.computed &&
      objCallee.object.type !== "Super" &&
      objCallee.property.type === "Identifier" &&
      isUnboundAllowedGlobal(objCallee.object, state.scopes) === "Object" &&
      objCallee.property.name === "fromEntries"
    ) {
      const firstArg = obj.arguments[0];
      if (
        firstArg !== undefined &&
        hasExpressionTaintedValue(
          firstArg.type === "SpreadElement" ? firstArg.argument : firstArg,
          state,
          depth + 1,
        )
      ) {
        return true;
      }
    }
    if (isUnboundAllowedGlobal(objCallee, state.scopes) === "structuredClone") {
      const firstArg = obj.arguments[0];
      if (firstArg !== undefined) {
        const sub = firstArg.type === "SpreadElement" ? firstArg.argument : firstArg;
        const unwrappedSub = unwrapExpression(sub);
        if (
          unwrappedSub.type === "ObjectExpression" &&
          isObjectLiteralPropTainted(unwrappedSub, propName, state, depth + 1)
        ) {
          return true;
        }
        if (
          unwrappedSub.type === "Identifier" &&
          (isBindingPropTainted(unwrappedSub.name, propName, state.scopes) ||
            isTaintedBinding(unwrappedSub.name, state.scopes))
        ) {
          return true;
        }
        if (isExpressionTainted(sub, state, depth + 1)) {
          return true;
        }
      }
    }
    const calleeSum = resolveExpressionFunctionSummary(obj.callee, state, depth + 1);
    if (calleeSum !== null) {
      if (
        calleeSum.returnedTaintedProps.has(propName) ||
        calleeSum.returnedTaintedProps.has(WILDCARD_TAINTED_PROP)
      ) {
        return true;
      }
      const paramIndices = calleeSum.returnedPropParamIndices.get(propName);
      if (
        paramIndices !== undefined &&
        hasTaintedArgAtIndices(obj.arguments, paramIndices, state, depth + 1)
      ) {
        return true;
      }
    }
  }
  return false;
}

function hasTaintedArgAtIndices(
  args: readonly (Expression | SpreadElement)[],
  indices: ReadonlySet<number>,
  state: AnalysisState,
  depth: number,
): boolean {
  let maxIndex = -1;
  for (const idx of indices) {
    if (idx > maxIndex) {
      maxIndex = idx;
    }
  }
  if (maxIndex < 0) {
    return false;
  }
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i];
    if (arg === undefined) {
      continue;
    }
    if (arg.type === "SpreadElement") {
      if (i <= maxIndex && hasExpressionTaintedValue(arg.argument, state, depth + 1)) {
        return true;
      }
      continue;
    }
    if (indices.has(i) && isExpressionTainted(arg, state, depth + 1)) {
      return true;
    }
  }
  return false;
}

function hasExpressionTaintedValue(expr: Expression, state: AnalysisState, depth = 0): boolean {
  if (depth > 10) {
    return false;
  }
  if (isExpressionTainted(expr, state, depth + 1)) {
    return true;
  }
  const unwrapped = unwrapExpression(expr);
  if (unwrapped.type === "Identifier") {
    return hasBindingAnyTaintedProp(unwrapped.name, state.scopes);
  }
  if (unwrapped.type === "ObjectExpression") {
    for (const prop of unwrapped.properties) {
      if (prop.type === "SpreadElement") {
        if (hasExpressionTaintedValue(prop.argument, state, depth + 1)) {
          return true;
        }
      } else if (hasExpressionTaintedValue(prop.value, state, depth + 1)) {
        return true;
      }
    }
    return false;
  }
  return false;
}

function isExpressionTainted(expr: Expression, state: AnalysisState, depth = 0): boolean {
  if (depth > 10) {
    return false;
  }
  const unwrapped = unwrapExpression(expr);
  switch (unwrapped.type) {
    case "MemberExpression":
      if (unwrapped.computed) {
        return true;
      }
      return isMemberPropertyTainted(unwrapped, state, depth + 1);
    case "Identifier":
      return isTaintedBinding(unwrapped.name, state.scopes);
    case "ConditionalExpression":
      return (
        isExpressionTainted(unwrapped.consequent, state, depth + 1) ||
        isExpressionTainted(unwrapped.alternate, state, depth + 1)
      );
    case "LogicalExpression":
      return (
        isExpressionTainted(unwrapped.left, state, depth + 1) ||
        isExpressionTainted(unwrapped.right, state, depth + 1)
      );
    case "AwaitExpression":
      return isExpressionTainted(unwrapped.argument, state, depth + 1);
    case "AssignmentExpression":
      return isExpressionTainted(unwrapped.right, state, depth + 1);
    case "ArrayExpression":
      for (const el of unwrapped.elements) {
        if (el === null) {
          continue;
        }
        const sub = el.type === "SpreadElement" ? el.argument : el;
        if (isExpressionTainted(sub, state, depth + 1)) {
          return true;
        }
      }
      return false;
    case "CallExpression":
      return isCallExpressionResultTainted(unwrapped, state, depth + 1);
    case "NewExpression": {
      const ctorGlobal = isUnboundAllowedGlobal(unwrapped.callee, state.scopes);
      if (ctorGlobal === "Map" || ctorGlobal === "Set" || ctorGlobal === "Array") {
        for (const arg of unwrapped.arguments) {
          const sub = arg.type === "SpreadElement" ? arg.argument : arg;
          if (hasExpressionTaintedValue(sub, state, depth + 1)) {
            return true;
          }
        }
      }
      if (ctorGlobal === "Promise") {
        const execArg = unwrapped.arguments[0];
        if (execArg !== undefined && execArg.type !== "SpreadElement") {
          const execSum = resolveExpressionFunctionSummary(execArg, state, depth + 1);
          if (execSum?.passesTaintedToParamIndices.has(0)) {
            return true;
          }
        }
      }
      return false;
    }
    default:
      return false;
  }
}

function isCallExpressionResultTainted(
  call: CallExpression,
  state: AnalysisState,
  depth: number,
): boolean {
  if (call.callee.type === "Super") {
    return false;
  }
  const callee = unwrapExpression(call.callee);

  // Built-in global static container helpers (Object.values, Promise.resolve, Array, Array.of, Array.from, structuredClone)
  if (callee.type === "Identifier") {
    const directGlobal = isUnboundAllowedGlobal(callee, state.scopes);
    if (directGlobal === "structuredClone") {
      const firstArg = call.arguments[0];
      if (firstArg !== undefined) {
        const target = firstArg.type === "SpreadElement" ? firstArg.argument : firstArg;
        return hasExpressionTaintedValue(target, state, depth + 1);
      }
      return false;
    }
    if (directGlobal === "Array") {
      for (const arg of call.arguments) {
        const sub = arg.type === "SpreadElement" ? arg.argument : arg;
        if (hasExpressionTaintedValue(sub, state, depth + 1)) {
          return true;
        }
      }
      return false;
    }
  }

  if (
    callee.type === "MemberExpression" &&
    !callee.computed &&
    callee.object.type !== "Super" &&
    callee.property.type === "Identifier"
  ) {
    const methodName = callee.property.name;
    const globalObj = isUnboundAllowedGlobal(callee.object, state.scopes);

    if (globalObj === "Object" && OBJECT_CONTAINER_STATIC_METHODS.has(methodName)) {
      for (const arg of call.arguments) {
        const sub = arg.type === "SpreadElement" ? arg.argument : arg;
        if (hasExpressionTaintedValue(sub, state, depth + 1)) {
          return true;
        }
      }
      return false;
    }

    if (globalObj === "Promise" && PROMISE_CONTAINER_STATIC_METHODS.has(methodName)) {
      for (const arg of call.arguments) {
        const sub = arg.type === "SpreadElement" ? arg.argument : arg;
        if (hasExpressionTaintedValue(sub, state, depth + 1)) {
          return true;
        }
      }
      return false;
    }

    if (globalObj === "Array" && methodName === "of") {
      for (const arg of call.arguments) {
        const sub = arg.type === "SpreadElement" ? arg.argument : arg;
        if (hasExpressionTaintedValue(sub, state, depth + 1)) {
          return true;
        }
      }
      return false;
    }

    if (globalObj === "Array" && methodName === "from") {
      const arg0 = call.arguments[0];
      const arg1 = call.arguments[1];
      const iterTainted =
        arg0 !== undefined &&
        hasExpressionTaintedValue(
          arg0.type === "SpreadElement" ? arg0.argument : arg0,
          state,
          depth + 1,
        );
      if (arg1 === undefined) {
        return iterTainted;
      }
      if (arg1.type === "SpreadElement") {
        return iterTainted;
      }
      const mapSum = resolveExpressionFunctionSummary(arg1, state, depth + 1);
      if (mapSum !== null) {
        if (mapSum.returnsTainted || mapSum.returnedTaintedProps.size > 0) {
          return true;
        }
        if (
          iterTainted &&
          (mapSum.returnsParamIndices.has(0) || hasAnyReturnedPropParamIndex(mapSum, 0))
        ) {
          return true;
        }
      }
      return false;
    }

    // Container read methods on tainted receivers (e.g. arr.pop(), arr.slice(), map.get(), fn.valueOf())
    if (CONTAINER_READ_METHODS.has(methodName)) {
      if (isExpressionTainted(callee.object, state, depth + 1)) {
        return true;
      }
      if (methodName === "concat") {
        for (const arg of call.arguments) {
          const sub = arg.type === "SpreadElement" ? arg.argument : arg;
          if (isExpressionTainted(sub, state, depth + 1)) {
            return true;
          }
        }
      }
    }

    // Higher-order transform methods (.map, .flatMap, .then, .catch, .finally)
    if (
      methodName === "map" ||
      methodName === "flatMap" ||
      methodName === "then" ||
      methodName === "catch" ||
      methodName === "finally"
    ) {
      const recvTainted = isExpressionTainted(callee.object, state, depth + 1);
      const cbArg = call.arguments[0];
      if (cbArg === undefined) {
        return recvTainted;
      }
      if (cbArg.type !== "SpreadElement") {
        const cbSum = resolveExpressionFunctionSummary(cbArg, state, depth + 1);
        if (cbSum !== null) {
          if (cbSum.returnsTainted || cbSum.returnedTaintedProps.size > 0) {
            return true;
          }
          if (
            recvTainted &&
            (cbSum.returnsParamIndices.has(0) || hasAnyReturnedPropParamIndex(cbSum, 0))
          ) {
            return true;
          }
        }
      }
      if (methodName === "finally" && recvTainted) {
        return true;
      }
    }
  }

  const calleeSummary = resolveExpressionFunctionSummary(call.callee, state, depth + 1);
  if (calleeSummary !== null) {
    if (calleeSummary.returnsTainted) {
      return true;
    }
    if (
      calleeSummary.returnsParamIndices.size > 0 &&
      hasTaintedArgAtIndices(call.arguments, calleeSummary.returnsParamIndices, state, depth + 1)
    ) {
      return true;
    }
  }

  return false;
}

function isTaintedCallee(callee: Expression, state: AnalysisState): boolean {
  const unwrapped = unwrapExpression(callee);
  if (unwrapped.type === "MemberExpression") {
    if (unwrapped.computed) {
      return true;
    }
    return isMemberPropertyTainted(unwrapped, state);
  }
  return isExpressionTainted(callee, state);
}

function hasObjectLiteralCustomMethod(obj: ObjectExpression, methodName: string): boolean {
  for (const prop of obj.properties) {
    if (prop.type === "Property" && getStaticPropertyKeyName(prop) === methodName) {
      return true;
    }
  }
  return false;
}

function receiverHasCustomMethod(
  receiver: Expression,
  methodName: string,
  state: AnalysisState,
): boolean {
  const unwrapped = unwrapExpression(receiver);
  if (unwrapped.type === "ObjectExpression") {
    return hasObjectLiteralCustomMethod(unwrapped, methodName);
  }
  if (unwrapped.type === "Identifier") {
    return hasBindingCustomMethod(unwrapped.name, methodName, state.scopes);
  }
  return false;
}

function collectExprParamOrigins(
  expr: Expression,
  tracking: ActiveFunctionTracking,
  state: AnalysisState,
  target: Set<number>,
  depth = 0,
): void {
  if (depth > 8) {
    return;
  }
  const unwrapped = unwrapExpression(expr);
  switch (unwrapped.type) {
    case "Identifier": {
      if (findDefiningScope(unwrapped.name, state.scopes) === tracking.fnScope) {
        const origins = tracking.paramOrigins.get(unwrapped.name);
        if (origins !== undefined) {
          for (const idx of origins) {
            target.add(idx);
          }
        }
      }
      return;
    }
    case "AwaitExpression":
      collectExprParamOrigins(unwrapped.argument, tracking, state, target, depth + 1);
      return;
    case "ConditionalExpression":
      collectExprParamOrigins(unwrapped.consequent, tracking, state, target, depth + 1);
      collectExprParamOrigins(unwrapped.alternate, tracking, state, target, depth + 1);
      return;
    case "LogicalExpression":
      collectExprParamOrigins(unwrapped.left, tracking, state, target, depth + 1);
      collectExprParamOrigins(unwrapped.right, tracking, state, target, depth + 1);
      return;
    case "ArrayExpression":
      for (const el of unwrapped.elements) {
        if (el === null) {
          continue;
        }
        collectExprParamOrigins(
          el.type === "SpreadElement" ? el.argument : el,
          tracking,
          state,
          target,
          depth + 1,
        );
      }
      return;
    case "CallExpression": {
      if (unwrapped.callee.type === "Super") {
        return;
      }
      const calleeSum = resolveExpressionFunctionSummary(unwrapped.callee, state, depth + 1);
      if (calleeSum !== null && calleeSum.returnsParamIndices.size > 0) {
        for (const argIdx of calleeSum.returnsParamIndices) {
          const arg = unwrapped.arguments[argIdx];
          if (arg !== undefined && arg.type !== "SpreadElement") {
            collectExprParamOrigins(arg, tracking, state, target, depth + 1);
          }
        }
      }
      return;
    }
    default:
      return;
  }
}

function addParamOriginBinding(
  name: string,
  origins: ReadonlySet<number>,
  tracking: ActiveFunctionTracking,
): void {
  if (origins.size === 0) {
    return;
  }
  let target = tracking.paramOrigins.get(name);
  if (target === undefined) {
    target = new Set<number>();
    tracking.paramOrigins.set(name, target);
  }
  for (const idx of origins) {
    target.add(idx);
  }
}

function recordPatternAssignmentEffects(
  pattern: Pattern,
  init: Expression | null,
  propCtx: PropagationContext,
  tracking: ActiveFunctionTracking | null,
): void {
  // Handle AssignmentPattern defaults first
  if (pattern.type === "AssignmentPattern") {
    propagateExpression(pattern.right, propCtx, tracking);
    if (isExpressionTainted(pattern.right, propCtx)) {
      const boundNames = new Set<string>();
      collectPatternBindings(pattern.left, boundNames);
      for (const name of boundNames) {
        markBindingTainted(name, propCtx);
      }
    }
    recordPatternAssignmentEffects(pattern.left, init, propCtx, tracking);
    return;
  }

  if (init === null) {
    if (pattern.type === "ObjectPattern") {
      for (const prop of pattern.properties) {
        if (prop.type === "RestElement") {
          recordPatternAssignmentEffects(prop.argument, null, propCtx, tracking);
        } else {
          recordPatternAssignmentEffects(prop.value, null, propCtx, tracking);
        }
      }
    } else if (pattern.type === "ArrayPattern") {
      for (const el of pattern.elements) {
        if (el !== null) {
          recordPatternAssignmentEffects(el, null, propCtx, tracking);
        }
      }
    } else if (pattern.type === "RestElement") {
      recordPatternAssignmentEffects(pattern.argument, null, propCtx, tracking);
    }
    return;
  }

  const unwrappedInit = unwrapExpression(init);
  const initTainted = isExpressionTainted(init, propCtx);
  const initIsFn = isExpressionFunctionValue(init, propCtx);
  const initFnSummary = resolveExpressionFunctionSummary(init, propCtx);
  const initContainerSummary = resolveContainerSummary(init, propCtx);

  if (pattern.type === "Identifier") {
    const name = pattern.name;
    if (initTainted) {
      markBindingTainted(name, propCtx);
    }
    if (initIsFn) {
      markBindingFunction(name, propCtx);
    }
    if (initFnSummary !== null) {
      attachBindingFunctionSummary(name, initFnSummary, propCtx);
    }
    if (initContainerSummary !== null) {
      attachBindingContainerSummary(name, initContainerSummary, propCtx);
    }
    if (unwrappedInit.type === "ObjectExpression") {
      markBindingPlainObject(name, propCtx);
      recordObjectLiteralPropertiesOnBinding(name, unwrappedInit, propCtx);
    } else if (unwrappedInit.type === "Identifier") {
      if (isPlainObjectBinding(unwrappedInit.name, propCtx.scopes)) {
        markBindingPlainObject(name, propCtx);
      }
      const srcScope = findDefiningScope(unwrappedInit.name, propCtx.scopes);
      if (srcScope !== null) {
        const srcTaintedProps = srcScope.taintedProps.get(unwrappedInit.name);
        if (srcTaintedProps !== undefined) {
          for (const propName of srcTaintedProps) {
            markBindingPropTainted(name, propName, propCtx);
          }
        }
        const srcPropSummaries = srcScope.propSummaries.get(unwrappedInit.name);
        if (srcPropSummaries !== undefined) {
          for (const [propName, sum] of srcPropSummaries) {
            attachBindingPropSummary(name, propName, sum, propCtx);
          }
        }
        const srcCustomMethods = srcScope.customMethods.get(unwrappedInit.name);
        if (srcCustomMethods !== undefined) {
          for (const mName of srcCustomMethods) {
            markBindingCustomMethod(name, mName, propCtx);
          }
        }
      }
    } else if (unwrappedInit.type === "CallExpression" && unwrappedInit.callee.type !== "Super") {
      const initCallee = unwrapExpression(unwrappedInit.callee);
      if (
        initCallee.type === "MemberExpression" &&
        !initCallee.computed &&
        initCallee.object.type !== "Super" &&
        initCallee.property.type === "Identifier" &&
        isUnboundAllowedGlobal(initCallee.object, propCtx.scopes) === "Object" &&
        initCallee.property.name === "assign"
      ) {
        for (let i = 1; i < unwrappedInit.arguments.length; i += 1) {
          const arg = unwrappedInit.arguments[i];
          if (arg === undefined) {
            continue;
          }
          const sub = unwrapExpression(arg.type === "SpreadElement" ? arg.argument : arg);
          if (sub.type === "ObjectExpression") {
            recordObjectLiteralPropertiesOnBinding(name, sub, propCtx);
          } else if (sub.type === "Identifier") {
            const srcScope = findDefiningScope(sub.name, propCtx.scopes);
            if (srcScope !== null) {
              const srcTaintedProps = srcScope.taintedProps.get(sub.name);
              if (srcTaintedProps !== undefined) {
                for (const propName of srcTaintedProps) {
                  markBindingPropTainted(name, propName, propCtx);
                }
              }
            }
          }
        }
      }
      if (
        initCallee.type === "MemberExpression" &&
        !initCallee.computed &&
        initCallee.object.type !== "Super" &&
        initCallee.property.type === "Identifier" &&
        isUnboundAllowedGlobal(initCallee.object, propCtx.scopes) === "Object" &&
        initCallee.property.name === "fromEntries"
      ) {
        markBindingPlainObject(name, propCtx);
        const firstArg = unwrappedInit.arguments[0];
        if (
          firstArg !== undefined &&
          hasExpressionTaintedValue(
            firstArg.type === "SpreadElement" ? firstArg.argument : firstArg,
            propCtx,
          )
        ) {
          markBindingPropTainted(name, WILDCARD_TAINTED_PROP, propCtx);
        }
      }
      if (isUnboundAllowedGlobal(initCallee, propCtx.scopes) === "structuredClone") {
        const firstArg = unwrappedInit.arguments[0];
        if (firstArg !== undefined) {
          const sub = unwrapExpression(
            firstArg.type === "SpreadElement" ? firstArg.argument : firstArg,
          );
          if (sub.type === "ObjectExpression") {
            markBindingPlainObject(name, propCtx);
            recordObjectLiteralPropertiesOnBinding(name, sub, propCtx);
          } else if (sub.type === "Identifier") {
            if (isPlainObjectBinding(sub.name, propCtx.scopes)) {
              markBindingPlainObject(name, propCtx);
            }
            const srcScope = findDefiningScope(sub.name, propCtx.scopes);
            const srcTaintedProps = srcScope?.taintedProps.get(sub.name);
            if (srcTaintedProps !== undefined) {
              for (const propName of srcTaintedProps) {
                markBindingPropTainted(name, propName, propCtx);
              }
            }
          }
        }
      }
      const calleeSum = resolveExpressionFunctionSummary(unwrappedInit.callee, propCtx);
      if (calleeSum !== null) {
        for (const propName of calleeSum.returnedTaintedProps) {
          markBindingPropTainted(name, propName, propCtx);
        }
        for (const [propName, paramIndices] of calleeSum.returnedPropParamIndices) {
          if (hasTaintedArgAtIndices(unwrappedInit.arguments, paramIndices, propCtx, 0)) {
            markBindingPropTainted(name, propName, propCtx);
          }
        }
        for (const [propName, propSum] of calleeSum.returnedPropSummaries) {
          attachBindingPropSummary(name, propName, propSum, propCtx);
        }
      }
    }
    if (tracking !== null && findDefiningScope(name, propCtx.scopes) === tracking.fnScope) {
      const origins = new Set<number>();
      collectExprParamOrigins(init, tracking, propCtx, origins);
      addParamOriginBinding(name, origins, tracking);
    }
    return;
  }

  if (pattern.type === "ArrayPattern") {
    for (let i = 0; i < pattern.elements.length; i += 1) {
      const el = pattern.elements[i];
      if (el === null || el === undefined) {
        continue;
      }
      if (el.type === "RestElement") {
        recordPatternAssignmentEffects(el.argument, init, propCtx, tracking);
        continue;
      }
      if (unwrappedInit.type === "ArrayExpression") {
        const initEl = unwrappedInit.elements[i];
        if (initEl !== null && initEl !== undefined && initEl.type !== "SpreadElement") {
          recordPatternAssignmentEffects(el, initEl, propCtx, tracking);
          continue;
        }
      }
      // Fallback: propagate container taint / container function summary
      recordPatternAssignmentEffects(el, null, propCtx, tracking);
      const boundNames = new Set<string>();
      collectPatternBindings(el, boundNames);
      for (const name of boundNames) {
        if (initTainted) {
          markBindingTainted(name, propCtx);
        }
        if (initContainerSummary !== null) {
          attachBindingFunctionSummary(name, initContainerSummary, propCtx);
          markBindingFunction(name, propCtx);
        }
        if (tracking !== null && findDefiningScope(name, propCtx.scopes) === tracking.fnScope) {
          const origins = new Set<number>();
          collectExprParamOrigins(init, tracking, propCtx, origins);
          addParamOriginBinding(name, origins, tracking);
        }
      }
    }
    return;
  }

  if (pattern.type === "ObjectPattern") {
    for (const prop of pattern.properties) {
      if (prop.type === "RestElement") {
        recordPatternAssignmentEffects(prop.argument, init, propCtx, tracking);
        continue;
      }
      const keyName =
        !prop.computed && prop.key.type === "Identifier"
          ? prop.key.name
          : !prop.computed && prop.key.type === "Literal" && typeof prop.key.value === "string"
            ? prop.key.value
            : null;
      if (keyName !== null && unwrappedInit.type === "ObjectExpression") {
        let matched = false;
        for (const objProp of unwrappedInit.properties) {
          if (objProp.type === "Property" && getStaticPropertyKeyName(objProp) === keyName) {
            recordPatternAssignmentEffects(prop.value, objProp.value, propCtx, tracking);
            matched = true;
            break;
          }
        }
        if (matched) {
          continue;
        }
      }
      if (keyName !== null && unwrappedInit.type === "Identifier") {
        recordPatternAssignmentEffects(prop.value, null, propCtx, tracking);
        const boundNames = new Set<string>();
        collectPatternBindings(prop.value, boundNames);
        const propIsTainted =
          isBindingPropTainted(unwrappedInit.name, keyName, propCtx.scopes) || initTainted;
        const propSum = getBindingPropSummary(unwrappedInit.name, keyName, propCtx.scopes);
        for (const name of boundNames) {
          if (propIsTainted) {
            markBindingTainted(name, propCtx);
          }
          if (propSum !== null) {
            attachBindingFunctionSummary(name, propSum, propCtx);
            markBindingFunction(name, propCtx);
          }
        }
        continue;
      }
      if (
        keyName !== null &&
        unwrappedInit.type === "CallExpression" &&
        unwrappedInit.callee.type !== "Super"
      ) {
        recordPatternAssignmentEffects(prop.value, null, propCtx, tracking);
        const boundNames = new Set<string>();
        collectPatternBindings(prop.value, boundNames);
        const calleeSum = resolveExpressionFunctionSummary(unwrappedInit.callee, propCtx);
        let propIsTainted = initTainted;
        let propSum: FunctionSummary | null = null;
        if (calleeSum !== null) {
          if (calleeSum.returnedTaintedProps.has(keyName)) {
            propIsTainted = true;
          }
          const paramIndices = calleeSum.returnedPropParamIndices.get(keyName);
          if (
            paramIndices !== undefined &&
            hasTaintedArgAtIndices(unwrappedInit.arguments, paramIndices, propCtx, 0)
          ) {
            propIsTainted = true;
          }
          propSum = calleeSum.returnedPropSummaries.get(keyName) ?? null;
        }
        for (const name of boundNames) {
          if (propIsTainted) {
            markBindingTainted(name, propCtx);
          }
          if (propSum !== null) {
            attachBindingFunctionSummary(name, propSum, propCtx);
            markBindingFunction(name, propCtx);
          }
        }
        continue;
      }
      recordPatternAssignmentEffects(prop.value, null, propCtx, tracking);
      if (initTainted) {
        const boundNames = new Set<string>();
        collectPatternBindings(prop.value, boundNames);
        for (const name of boundNames) {
          markBindingTainted(name, propCtx);
        }
      }
    }
    return;
  }

  if (pattern.type === "MemberExpression" && pattern.object.type !== "Super") {
    const obj = unwrapExpression(pattern.object);
    if (obj.type === "Identifier") {
      if (!pattern.computed && pattern.property.type === "Identifier") {
        const propName = pattern.property.name;
        if (initTainted) {
          markBindingPropTainted(obj.name, propName, propCtx);
        }
        if (initFnSummary !== null) {
          attachBindingPropSummary(obj.name, propName, initFnSummary, propCtx);
        }
        if (initIsFn) {
          markBindingCustomMethod(obj.name, propName, propCtx);
        }
      } else if (pattern.computed && pattern.property.type !== "PrivateIdentifier") {
        const staticKey = resolveStaticString(pattern.property, propCtx.scopes);
        if (staticKey !== null) {
          if (initTainted) {
            markBindingPropTainted(obj.name, staticKey, propCtx);
          }
          if (initFnSummary !== null) {
            attachBindingPropSummary(obj.name, staticKey, initFnSummary, propCtx);
          }
          if (initIsFn) {
            markBindingCustomMethod(obj.name, staticKey, propCtx);
          }
        } else if (initTainted && isPlainObjectBinding(obj.name, propCtx.scopes)) {
          markBindingPropTainted(obj.name, WILDCARD_TAINTED_PROP, propCtx);
        }
      }
    }
  }
}

function recordObjectLiteralPropertiesOnBinding(
  bindingName: string,
  objExpr: ObjectExpression,
  propCtx: PropagationContext,
): void {
  for (const prop of objExpr.properties) {
    if (prop.type === "SpreadElement") {
      const spreadObj = unwrapExpression(prop.argument);
      if (spreadObj.type === "Identifier") {
        const srcScope = findDefiningScope(spreadObj.name, propCtx.scopes);
        if (srcScope !== null) {
          const srcTaintedProps = srcScope.taintedProps.get(spreadObj.name);
          if (srcTaintedProps !== undefined) {
            for (const pName of srcTaintedProps) {
              markBindingPropTainted(bindingName, pName, propCtx);
            }
          }
          const srcPropSums = srcScope.propSummaries.get(spreadObj.name);
          if (srcPropSums !== undefined) {
            for (const [pName, sum] of srcPropSums) {
              attachBindingPropSummary(bindingName, pName, sum, propCtx);
            }
          }
          const srcMethods = srcScope.customMethods.get(spreadObj.name);
          if (srcMethods !== undefined) {
            for (const mName of srcMethods) {
              markBindingCustomMethod(bindingName, mName, propCtx);
            }
          }
        }
      } else if (spreadObj.type === "ObjectExpression") {
        recordObjectLiteralPropertiesOnBinding(bindingName, spreadObj, propCtx);
      }
      continue;
    }

    const propName = prop.computed
      ? resolveStaticString(prop.key, propCtx.scopes)
      : getStaticPropertyKeyName(prop);
    if (propName === null) {
      if (isExpressionTainted(prop.value, propCtx)) {
        markBindingPropTainted(bindingName, WILDCARD_TAINTED_PROP, propCtx);
      }
      continue;
    }
    if (isExpressionTainted(prop.value, propCtx)) {
      markBindingPropTainted(bindingName, propName, propCtx);
    }
    const propSum = resolveExpressionFunctionSummary(prop.value, propCtx);
    if (propSum !== null) {
      attachBindingPropSummary(bindingName, propName, propSum, propCtx);
    }
    if (isExpressionFunctionValue(prop.value, propCtx) || prop.method) {
      markBindingCustomMethod(bindingName, propName, propCtx);
    }
  }
}

function recordReturnIntoSummary(
  arg: Expression,
  tracking: ActiveFunctionTracking,
  propCtx: PropagationContext,
): void {
  const { summary } = tracking;
  if (isExpressionTainted(arg, propCtx) && !summary.returnsTainted) {
    summary.returnsTainted = true;
    propCtx.changed = true;
  }

  const returnedOrigins = new Set<number>();
  collectExprParamOrigins(arg, tracking, propCtx, returnedOrigins);
  for (const idx of returnedOrigins) {
    if (!summary.returnsParamIndices.has(idx)) {
      summary.returnsParamIndices.add(idx);
      propCtx.changed = true;
    }
  }

  const fnSum = resolveExpressionFunctionSummary(arg, propCtx);
  if (fnSum !== null) {
    if (summary.returnedFnSummary === null) {
      summary.returnedFnSummary = createFunctionSummary();
    }
    if (mergeFunctionSummary(summary.returnedFnSummary, fnSum)) {
      propCtx.changed = true;
    }
  }

  const unwrapped = unwrapExpression(arg);
  if (unwrapped.type === "ObjectExpression") {
    for (const prop of unwrapped.properties) {
      if (prop.type !== "Property") {
        continue;
      }
      const keyName = getStaticPropertyKeyName(prop);
      if (keyName === null) {
        continue;
      }
      if (isExpressionTainted(prop.value, propCtx) && !summary.returnedTaintedProps.has(keyName)) {
        summary.returnedTaintedProps.add(keyName);
        propCtx.changed = true;
      }
      const propOrigins = new Set<number>();
      collectExprParamOrigins(prop.value, tracking, propCtx, propOrigins);
      if (propOrigins.size > 0) {
        let targetSet = summary.returnedPropParamIndices.get(keyName);
        if (targetSet === undefined) {
          targetSet = new Set<number>();
          summary.returnedPropParamIndices.set(keyName, targetSet);
        }
        for (const idx of propOrigins) {
          if (!targetSet.has(idx)) {
            targetSet.add(idx);
            propCtx.changed = true;
          }
        }
      }
      const propFnSum = resolveExpressionFunctionSummary(prop.value, propCtx);
      if (propFnSum !== null) {
        let targetPropSum = summary.returnedPropSummaries.get(keyName);
        if (targetPropSum === undefined) {
          targetPropSum = createFunctionSummary();
          summary.returnedPropSummaries.set(keyName, targetPropSum);
        }
        if (mergeFunctionSummary(targetPropSum, propFnSum)) {
          propCtx.changed = true;
        }
      }
    }
  }
}

function markOriginsCallable(
  expr: Expression,
  tracking: ActiveFunctionTracking,
  propCtx: PropagationContext,
): void {
  const origins = new Set<number>();
  collectExprParamOrigins(expr, tracking, propCtx, origins);
  for (const idx of origins) {
    if (!tracking.summary.callableParamIndices.has(idx)) {
      tracking.summary.callableParamIndices.add(idx);
      propCtx.changed = true;
    }
  }
}

function propagateFunction(fn: FunctionAstNode, propCtx: PropagationContext): void {
  const fnScope = getOrCreateScope(propCtx.scopeMap, fn);
  const summary = getOrCreateFnSummary(propCtx.fnNodeSummaries, fn);

  if (fn.type === "FunctionExpression" && fn.id !== null && fn.id !== undefined) {
    fnScope.bindings.add(fn.id.name);
    fnScope.functionBindings.add(fn.id.name);
    fnScope.functionSummaries.set(fn.id.name, summary);
  }

  const paramOrigins = new Map<string, Set<number>>();
  for (let i = 0; i < fn.params.length; i += 1) {
    const param = fn.params[i];
    if (param === undefined) {
      continue;
    }
    const paramNames = new Set<string>();
    collectPatternBindings(param, paramNames);
    for (const name of paramNames) {
      fnScope.bindings.add(name);
      paramOrigins.set(name, new Set<number>([i]));
    }
  }

  if (fn.body.type === "BlockStatement") {
    for (const stmt of fn.body.body) {
      hoistVarBindingsInStatement(stmt, fnScope.bindings);
    }
    collectBlockLexicalBindings(fn.body.body, fnScope, propCtx.fnNodeSummaries);
  }

  const tracking: ActiveFunctionTracking = {
    summary,
    fnScope,
    paramOrigins,
  };

  propCtx.scopes.push(fnScope);
  try {
    for (const param of fn.params) {
      recordPatternAssignmentEffects(param, null, propCtx, tracking);
    }
    if (fn.body.type === "BlockStatement") {
      for (const stmt of fn.body.body) {
        propagateStatement(stmt, propCtx, tracking);
      }
    } else {
      propagateExpression(fn.body, propCtx, tracking);
      recordReturnIntoSummary(fn.body, tracking, propCtx);
    }
  } finally {
    propCtx.scopes.pop();
  }
}

function propagateVariableDeclaration(
  decl: VariableDeclaration,
  propCtx: PropagationContext,
  tracking: ActiveFunctionTracking | null,
): void {
  const currentScope = propCtx.scopes[propCtx.scopes.length - 1];
  for (const item of decl.declarations) {
    if (item.init !== null && item.init !== undefined) {
      propagateExpression(item.init, propCtx, tracking);
      if (decl.kind === "const" && item.id.type === "Identifier" && currentScope !== undefined) {
        const staticVal = resolveStaticString(item.init, propCtx.scopes);
        if (staticVal !== null && currentScope.constStrings.get(item.id.name) !== staticVal) {
          currentScope.constStrings.set(item.id.name, staticVal);
          propCtx.changed = true;
        }
      }
      recordPatternAssignmentEffects(item.id, item.init, propCtx, tracking);
    } else {
      recordPatternAssignmentEffects(item.id, null, propCtx, tracking);
    }
  }
}

function propagateBlockStatement(
  block: BlockStatement,
  propCtx: PropagationContext,
  tracking: ActiveFunctionTracking | null,
): void {
  const blockScope = getOrCreateScope(propCtx.scopeMap, block);
  collectBlockLexicalBindings(block.body, blockScope, propCtx.fnNodeSummaries);
  propCtx.scopes.push(blockScope);
  try {
    for (const stmt of block.body) {
      propagateStatement(stmt, propCtx, tracking);
    }
  } finally {
    propCtx.scopes.pop();
  }
}

function propagateSwitchStatement(
  stmt: SwitchStatement,
  propCtx: PropagationContext,
  tracking: ActiveFunctionTracking | null,
): void {
  propagateExpression(stmt.discriminant, propCtx, tracking);
  const switchScope = getOrCreateScope(propCtx.scopeMap, stmt);
  for (const switchCase of stmt.cases) {
    collectBlockLexicalBindings(switchCase.consequent, switchScope, propCtx.fnNodeSummaries);
  }
  propCtx.scopes.push(switchScope);
  try {
    for (const switchCase of stmt.cases) {
      if (switchCase.test !== null && switchCase.test !== undefined) {
        propagateExpression(switchCase.test, propCtx, tracking);
      }
      for (const child of switchCase.consequent) {
        propagateStatement(child, propCtx, tracking);
      }
    }
  } finally {
    propCtx.scopes.pop();
  }
}

function propagateCatchClause(
  handler: CatchClause,
  propCtx: PropagationContext,
  tracking: ActiveFunctionTracking | null,
): void {
  const catchScope = getOrCreateScope(propCtx.scopeMap, handler);
  if (handler.param !== null && handler.param !== undefined) {
    const paramNames = new Set<string>();
    collectPatternBindings(handler.param, paramNames);
    for (const name of paramNames) {
      catchScope.bindings.add(name);
      // Mark catch parameter tainted so `try { throw obj[k]; } catch (F) { F(); }` cannot bypass taint.
      if (!catchScope.taintedBindings.has(name)) {
        catchScope.taintedBindings.add(name);
        propCtx.changed = true;
      }
    }
  }
  collectBlockLexicalBindings(handler.body.body, catchScope, propCtx.fnNodeSummaries);
  propCtx.scopes.push(catchScope);
  try {
    if (handler.param !== null && handler.param !== undefined) {
      recordPatternAssignmentEffects(handler.param, null, propCtx, tracking);
    }
    for (const stmt of handler.body.body) {
      propagateStatement(stmt, propCtx, tracking);
    }
  } finally {
    propCtx.scopes.pop();
  }
}

function propagateForStatement(
  stmt: ForStatement,
  propCtx: PropagationContext,
  tracking: ActiveFunctionTracking | null,
): void {
  const hasLexicalInit =
    stmt.init !== null &&
    stmt.init !== undefined &&
    stmt.init.type === "VariableDeclaration" &&
    (stmt.init.kind === "let" || stmt.init.kind === "const");

  if (
    hasLexicalInit &&
    stmt.init !== null &&
    stmt.init !== undefined &&
    stmt.init.type === "VariableDeclaration"
  ) {
    const loopScope = getOrCreateScope(propCtx.scopeMap, stmt);
    for (const decl of stmt.init.declarations) {
      collectPatternBindings(decl.id, loopScope.bindings);
    }
    propCtx.scopes.push(loopScope);
    try {
      propagateVariableDeclaration(stmt.init, propCtx, tracking);
      if (stmt.test !== null && stmt.test !== undefined) {
        propagateExpression(stmt.test, propCtx, tracking);
      }
      if (stmt.update !== null && stmt.update !== undefined) {
        propagateExpression(stmt.update, propCtx, tracking);
      }
      propagateStatement(stmt.body, propCtx, tracking);
    } finally {
      propCtx.scopes.pop();
    }
    return;
  }

  if (stmt.init !== null && stmt.init !== undefined) {
    if (stmt.init.type === "VariableDeclaration") {
      propagateVariableDeclaration(stmt.init, propCtx, tracking);
    } else {
      propagateExpression(stmt.init, propCtx, tracking);
    }
  }
  if (stmt.test !== null && stmt.test !== undefined) {
    propagateExpression(stmt.test, propCtx, tracking);
  }
  if (stmt.update !== null && stmt.update !== undefined) {
    propagateExpression(stmt.update, propCtx, tracking);
  }
  propagateStatement(stmt.body, propCtx, tracking);
}

function propagateForInOrOfStatement(
  stmt: ForInStatement | ForOfStatement,
  propCtx: PropagationContext,
  tracking: ActiveFunctionTracking | null,
): void {
  propagateExpression(stmt.right, propCtx, tracking);
  const rightTainted = stmt.type === "ForOfStatement" && isExpressionTainted(stmt.right, propCtx);
  const rightContainerSum =
    stmt.type === "ForOfStatement" ? resolveContainerSummary(stmt.right, propCtx) : null;

  const markLoopTarget = (pattern: Pattern) => {
    const boundNames = new Set<string>();
    collectPatternBindings(pattern, boundNames);
    for (const name of boundNames) {
      if (rightTainted) {
        markBindingTainted(name, propCtx);
      }
      if (rightContainerSum !== null) {
        attachBindingFunctionSummary(name, rightContainerSum, propCtx);
        markBindingFunction(name, propCtx);
      }
      if (
        stmt.type === "ForOfStatement" &&
        tracking !== null &&
        findDefiningScope(name, propCtx.scopes) === tracking.fnScope
      ) {
        const origins = new Set<number>();
        collectExprParamOrigins(stmt.right, tracking, propCtx, origins);
        addParamOriginBinding(name, origins, tracking);
      }
    }
  };

  if (stmt.left.type === "VariableDeclaration") {
    const isLexical = stmt.left.kind === "let" || stmt.left.kind === "const";
    if (isLexical) {
      const loopScope = getOrCreateScope(propCtx.scopeMap, stmt);
      for (const decl of stmt.left.declarations) {
        collectPatternBindings(decl.id, loopScope.bindings);
      }
      propCtx.scopes.push(loopScope);
      try {
        propagateVariableDeclaration(stmt.left, propCtx, tracking);
        for (const decl of stmt.left.declarations) {
          markLoopTarget(decl.id);
        }
        propagateStatement(stmt.body, propCtx, tracking);
      } finally {
        propCtx.scopes.pop();
      }
      return;
    }
    propagateVariableDeclaration(stmt.left, propCtx, tracking);
    for (const decl of stmt.left.declarations) {
      markLoopTarget(decl.id);
    }
    propagateStatement(stmt.body, propCtx, tracking);
    return;
  }

  markLoopTarget(stmt.left);
  propagateStatement(stmt.body, propCtx, tracking);
}

function propagateStatement(
  stmt: Statement | ModuleDeclaration,
  propCtx: PropagationContext,
  tracking: ActiveFunctionTracking | null,
): void {
  switch (stmt.type) {
    case "ExpressionStatement":
      propagateExpression(stmt.expression, propCtx, tracking);
      return;
    case "BlockStatement":
      propagateBlockStatement(stmt, propCtx, tracking);
      return;
    case "ReturnStatement":
      if (stmt.argument !== null && stmt.argument !== undefined) {
        propagateExpression(stmt.argument, propCtx, tracking);
        if (tracking !== null) {
          recordReturnIntoSummary(stmt.argument, tracking, propCtx);
        }
      }
      return;
    case "IfStatement":
      propagateExpression(stmt.test, propCtx, tracking);
      propagateStatement(stmt.consequent, propCtx, tracking);
      if (stmt.alternate !== null && stmt.alternate !== undefined) {
        propagateStatement(stmt.alternate, propCtx, tracking);
      }
      return;
    case "SwitchStatement":
      propagateSwitchStatement(stmt, propCtx, tracking);
      return;
    case "ThrowStatement":
      propagateExpression(stmt.argument, propCtx, tracking);
      return;
    case "TryStatement":
      propagateBlockStatement(stmt.block, propCtx, tracking);
      if (stmt.handler !== null && stmt.handler !== undefined) {
        propagateCatchClause(stmt.handler, propCtx, tracking);
      }
      if (stmt.finalizer !== null && stmt.finalizer !== undefined) {
        propagateBlockStatement(stmt.finalizer, propCtx, tracking);
      }
      return;
    case "WhileStatement":
      propagateExpression(stmt.test, propCtx, tracking);
      propagateStatement(stmt.body, propCtx, tracking);
      return;
    case "DoWhileStatement":
      propagateStatement(stmt.body, propCtx, tracking);
      propagateExpression(stmt.test, propCtx, tracking);
      return;
    case "ForStatement":
      propagateForStatement(stmt, propCtx, tracking);
      return;
    case "ForInStatement":
    case "ForOfStatement":
      propagateForInOrOfStatement(stmt, propCtx, tracking);
      return;
    case "FunctionDeclaration":
      propagateFunction(stmt, propCtx);
      return;
    case "VariableDeclaration":
      propagateVariableDeclaration(stmt, propCtx, tracking);
      return;
    case "ExportNamedDeclaration":
      if (stmt.declaration !== null && stmt.declaration !== undefined) {
        propagateStatement(stmt.declaration, propCtx, tracking);
      }
      return;
    default:
      return;
  }
}

function propagateCallOrNewEffects(
  node: CallExpression | NewExpression,
  propCtx: PropagationContext,
  tracking: ActiveFunctionTracking | null,
): void {
  if (node.callee.type !== "Super") {
    propagateExpression(node.callee, propCtx, tracking);
  }
  for (const arg of node.arguments) {
    propagateExpression(arg.type === "SpreadElement" ? arg.argument : arg, propCtx, tracking);
  }

  if (node.callee.type === "Super") {
    return;
  }

  // Track container mutation (arr.push(tainted), map.set(k, tainted), set.add(tainted))
  const unwrappedCallee = unwrapExpression(node.callee);
  if (
    node.type === "CallExpression" &&
    unwrappedCallee.type === "MemberExpression" &&
    !unwrappedCallee.computed &&
    unwrappedCallee.object.type !== "Super" &&
    unwrappedCallee.property.type === "Identifier" &&
    CONTAINER_MUTATOR_METHODS.has(unwrappedCallee.property.name)
  ) {
    const recv = unwrapExpression(unwrappedCallee.object);
    if (recv.type === "Identifier") {
      for (const arg of node.arguments) {
        const sub = arg.type === "SpreadElement" ? arg.argument : arg;
        if (isExpressionTainted(sub, propCtx)) {
          markBindingTainted(recv.name, propCtx);
        }
        const argSum = resolveExpressionFunctionSummary(sub, propCtx);
        if (argSum !== null) {
          attachBindingContainerSummary(recv.name, argSum, propCtx);
        }
      }
    }
  }

  if (tracking === null) {
    return;
  }

  // Track callable parameters within current function
  markOriginsCallable(node.callee, tracking, propCtx);

  // Track if a tainted value is passed directly to a parameter (e.g. `new Promise((resolve) => resolve(tainted))`)
  const calleeOrigins = new Set<number>();
  collectExprParamOrigins(node.callee, tracking, propCtx, calleeOrigins);
  if (calleeOrigins.size > 0) {
    let anyArgTainted = false;
    for (const arg of node.arguments) {
      const sub = arg.type === "SpreadElement" ? arg.argument : arg;
      if (hasExpressionTaintedValue(sub, propCtx)) {
        anyArgTainted = true;
        break;
      }
    }
    if (anyArgTainted) {
      for (const idx of calleeOrigins) {
        if (!tracking.summary.passesTaintedToParamIndices.has(idx)) {
          tracking.summary.passesTaintedToParamIndices.add(idx);
          propCtx.changed = true;
        }
      }
    }
  }

  // Track parameters passed to built-in callback sinks
  if (
    node.type === "NewExpression" &&
    isUnboundAllowedGlobal(unwrappedCallee, propCtx.scopes) === "Promise"
  ) {
    const arg0 = node.arguments[0];
    if (arg0 !== undefined) {
      markOriginsCallable(arg0.type === "SpreadElement" ? arg0.argument : arg0, tracking, propCtx);
    }
  }

  if (
    node.type === "CallExpression" &&
    unwrappedCallee.type === "MemberExpression" &&
    !unwrappedCallee.computed &&
    unwrappedCallee.object.type !== "Super" &&
    unwrappedCallee.property.type === "Identifier"
  ) {
    const methodName = unwrappedCallee.property.name;
    const globalObj = isUnboundAllowedGlobal(unwrappedCallee.object, propCtx.scopes);
    if (
      (globalObj === "Array" && methodName === "from") ||
      (globalObj === "JSON" && methodName === "parse")
    ) {
      const arg1 = node.arguments[1];
      if (arg1 !== undefined) {
        markOriginsCallable(
          arg1.type === "SpreadElement" ? arg1.argument : arg1,
          tracking,
          propCtx,
        );
      }
    }

    const sinkIndices = CALLBACK_SINK_METHODS.get(methodName);
    if (sinkIndices !== undefined) {
      for (const idx of sinkIndices) {
        const arg = node.arguments[idx];
        if (arg !== undefined) {
          markOriginsCallable(arg.type === "SpreadElement" ? arg.argument : arg, tracking, propCtx);
        }
      }
    }

    // If receiver traces to param i and callback calls its 0th param (e.g. arr.map(fn => fn()))
    if (RECEIVER_ELEMENT_CALLBACK_METHODS.has(methodName)) {
      const cbArg = node.arguments[0];
      if (cbArg !== undefined && cbArg.type !== "SpreadElement") {
        const cbSum = resolveExpressionFunctionSummary(cbArg, propCtx);
        if (cbSum?.callableParamIndices.has(0)) {
          markOriginsCallable(unwrappedCallee.object, tracking, propCtx);
        }
      }
    }
    if (REDUCE_CALLBACK_METHODS.has(methodName)) {
      const cbArg = node.arguments[0];
      if (cbArg !== undefined && cbArg.type !== "SpreadElement") {
        const cbSum = resolveExpressionFunctionSummary(cbArg, propCtx);
        if (cbSum?.callableParamIndices.has(1)) {
          markOriginsCallable(unwrappedCallee.object, tracking, propCtx);
        }
      }
    }
  }

  // Propagate callee's callableParamIndices to current function's params
  const calleeSummary = resolveExpressionFunctionSummary(node.callee, propCtx);
  if (calleeSummary !== null && calleeSummary.callableParamIndices.size > 0) {
    for (const argIdx of calleeSummary.callableParamIndices) {
      const arg = node.arguments[argIdx];
      if (arg !== undefined) {
        markOriginsCallable(arg.type === "SpreadElement" ? arg.argument : arg, tracking, propCtx);
      }
    }
  }
}

function propagateExpression(
  expr: Expression,
  propCtx: PropagationContext,
  tracking: ActiveFunctionTracking | null,
): void {
  switch (expr.type) {
    case "ArrayExpression":
      for (const el of expr.elements) {
        if (el !== null) {
          propagateExpression(el.type === "SpreadElement" ? el.argument : el, propCtx, tracking);
        }
      }
      return;
    case "ObjectExpression":
      for (const prop of expr.properties) {
        if (prop.type === "SpreadElement") {
          propagateExpression(prop.argument, propCtx, tracking);
        } else {
          if (prop.computed) {
            propagateExpression(prop.key, propCtx, tracking);
          }
          propagateExpression(prop.value, propCtx, tracking);
        }
      }
      return;
    case "FunctionExpression":
    case "ArrowFunctionExpression":
      propagateFunction(expr, propCtx);
      return;
    case "UnaryExpression":
    case "UpdateExpression":
    case "AwaitExpression":
      propagateExpression(expr.argument, propCtx, tracking);
      return;
    case "BinaryExpression":
      if (expr.left.type !== "PrivateIdentifier") {
        propagateExpression(expr.left, propCtx, tracking);
      }
      propagateExpression(expr.right, propCtx, tracking);
      return;
    case "LogicalExpression":
      propagateExpression(expr.left, propCtx, tracking);
      propagateExpression(expr.right, propCtx, tracking);
      return;
    case "AssignmentExpression":
      propagateExpression(expr.right, propCtx, tracking);
      recordPatternAssignmentEffects(expr.left, expr.right, propCtx, tracking);
      return;
    case "MemberExpression":
      if (expr.object.type !== "Super") {
        propagateExpression(expr.object, propCtx, tracking);
      }
      if (expr.computed && expr.property.type !== "PrivateIdentifier") {
        propagateExpression(expr.property, propCtx, tracking);
      }
      return;
    case "ConditionalExpression":
      propagateExpression(expr.test, propCtx, tracking);
      propagateExpression(expr.consequent, propCtx, tracking);
      propagateExpression(expr.alternate, propCtx, tracking);
      return;
    case "CallExpression":
    case "NewExpression":
      propagateCallOrNewEffects(expr, propCtx, tracking);
      return;
    case "SequenceExpression":
      for (const sub of expr.expressions) {
        propagateExpression(sub, propCtx, tracking);
      }
      return;
    case "TemplateLiteral":
      for (const sub of expr.expressions) {
        propagateExpression(sub, propCtx, tracking);
      }
      return;
    case "ChainExpression":
    case "ParenthesizedExpression":
      propagateExpression(expr.expression, propCtx, tracking);
      return;
    default:
      return;
  }
}

function runFixedPointAnalysis(program: Program): AnalysisState {
  const scopeMap = new Map<Node, LexicalScope>();
  const fnNodeSummaries = new Map<FunctionAstNode, FunctionSummary>();
  const moduleScope = getOrCreateScope(scopeMap, program);

  for (const stmt of program.body) {
    hoistVarBindingsInStatement(stmt, moduleScope.bindings);
  }
  collectBlockLexicalBindings(program.body, moduleScope, fnNodeSummaries);

  // Pre-seed top-level `const` static strings so hoisted functions referencing later `const`
  // string parts (e.g. `const a = "con"; const b = "structor";`) are still statically folded.
  const preSeedScopes: readonly LexicalScope[] = [moduleScope];
  for (const stmt of program.body) {
    const varDecl =
      stmt.type === "VariableDeclaration"
        ? stmt
        : stmt.type === "ExportNamedDeclaration" && stmt.declaration?.type === "VariableDeclaration"
          ? stmt.declaration
          : null;
    if (varDecl !== null && varDecl.kind === "const") {
      for (const item of varDecl.declarations) {
        if (item.id.type === "Identifier" && item.init !== null && item.init !== undefined) {
          const val = resolveStaticString(item.init, preSeedScopes);
          if (val !== null) {
            moduleScope.constStrings.set(item.id.name, val);
          }
        }
      }
    }
  }

  for (let iter = 0; iter < MAX_FIXED_POINT_ITERATIONS; iter += 1) {
    const propCtx: PropagationContext = {
      scopeMap,
      fnNodeSummaries,
      scopes: [moduleScope],
      changed: false,
    };
    for (const stmt of program.body) {
      propagateStatement(stmt, propCtx, null);
    }
    if (!propCtx.changed) {
      break;
    }
  }

  return {
    scopeMap,
    fnNodeSummaries,
    scopes: [],
  };
}

function validateIdentifierReference(
  id: Identifier,
  ctx: WalkContext,
  position: ExprPosition,
): void {
  if (isBoundInScopes(id.name, ctx.scopes)) {
    return;
  }
  if (!ALLOWED_CUSTOM_TOOL_GLOBALS.has(id.name)) {
    pushUnsafe(ctx, `global:${id.name}`, `disallowed global or unbound identifier "${id.name}"`);
    return;
  }
  if (PRIMITIVE_ALLOWED_GLOBALS.has(id.name)) {
    return;
  }

  // Direct-use-only enforcement for non-primitive built-in globals
  if (
    position === "call-callee" ||
    position === "new-callee" ||
    position === "member-object" ||
    position === "instanceof-rhs"
  ) {
    return;
  }
  if (position === "callback-safe-arg" && CALLBACK_SAFE_ALLOWED_GLOBALS.has(id.name)) {
    return;
  }

  pushUnsafe(
    ctx,
    `global-value:${id.name}`,
    `built-in global "${id.name}" cannot be aliased, destructured, or passed as a value`,
  );
}

function validateBindingPattern(pattern: Pattern, ctx: WalkContext): void {
  switch (pattern.type) {
    case "Identifier":
      return;
    case "ObjectPattern":
      validateObjectPattern(pattern, ctx, false);
      return;
    case "ArrayPattern":
      validateArrayPattern(pattern, ctx, false);
      return;
    case "RestElement":
      validateBindingPattern(pattern.argument, ctx);
      return;
    case "AssignmentPattern":
      validateBindingPattern(pattern.left, ctx);
      walkExpression(pattern.right, ctx, "value");
      return;
    case "MemberExpression":
      pushUnsafe(ctx, "node:MemberPattern", "member expression in binding pattern");
      return;
  }
}

function validateAssignmentTarget(pattern: Pattern, ctx: WalkContext): void {
  switch (pattern.type) {
    case "Identifier":
      if (!isBoundInScopes(pattern.name, ctx.scopes)) {
        pushUnsafe(
          ctx,
          `assign-global:${pattern.name}`,
          `assignment to unbound or global identifier "${pattern.name}"`,
        );
      }
      return;
    case "MemberExpression":
      validateMemberMutation(pattern, ctx);
      walkMemberExpression(pattern, ctx, "value", true);
      return;
    case "ObjectPattern":
      validateObjectPattern(pattern, ctx, true);
      return;
    case "ArrayPattern":
      validateArrayPattern(pattern, ctx, true);
      return;
    case "RestElement":
      validateAssignmentTarget(pattern.argument, ctx);
      return;
    case "AssignmentPattern":
      validateAssignmentTarget(pattern.left, ctx);
      walkExpression(pattern.right, ctx, "value");
      return;
  }
}

function validateMemberMutation(member: MemberExpression, ctx: WalkContext): void {
  if (member.object.type === "Super") {
    pushUnsafe(ctx, "node:Super", 'disallowed "super" expression');
    return;
  }
  const rootGlobal = getUnboundGlobalRootName(member.object, ctx.scopes);
  if (rootGlobal !== null) {
    pushUnsafe(
      ctx,
      `mutate-global:${rootGlobal}`,
      `mutating properties on built-in global "${rootGlobal}" is not allowed`,
    );
  }
}

function validateObjectPattern(
  pattern: ObjectPattern,
  ctx: WalkContext,
  isAssignmentTarget: boolean,
): void {
  for (const prop of pattern.properties) {
    if (prop.type === "RestElement") {
      if (isAssignmentTarget) {
        validateAssignmentTarget(prop.argument, ctx);
      } else {
        validateBindingPattern(prop.argument, ctx);
      }
      continue;
    }

    const assignProp: AssignmentProperty = prop;
    if (assignProp.computed) {
      pushUnsafe(
        ctx,
        "computed-destructure",
        "computed property keys in object destructuring are not allowed",
      );
      checkForbiddenLiteralsInKeyExpr(assignProp.key, ctx);
      walkExpression(assignProp.key, ctx, "value");
    } else if (assignProp.key.type === "Identifier") {
      if (FORBIDDEN_CUSTOM_TOOL_PROPERTIES.has(assignProp.key.name)) {
        pushUnsafe(
          ctx,
          `prop:${assignProp.key.name}`,
          `destructuring forbidden property "${assignProp.key.name}"`,
        );
      }
    } else if (assignProp.key.type === "Literal" && typeof assignProp.key.value === "string") {
      if (FORBIDDEN_CUSTOM_TOOL_PROPERTIES.has(assignProp.key.value)) {
        pushUnsafe(
          ctx,
          `prop:${assignProp.key.value}`,
          `destructuring forbidden property "${assignProp.key.value}"`,
        );
      }
    }

    if (isAssignmentTarget) {
      validateAssignmentTarget(assignProp.value, ctx);
    } else {
      validateBindingPattern(assignProp.value, ctx);
    }
  }
}

function validateArrayPattern(
  pattern: ArrayPattern,
  ctx: WalkContext,
  isAssignmentTarget: boolean,
): void {
  for (const element of pattern.elements) {
    if (element === null) {
      continue;
    }
    if (isAssignmentTarget) {
      validateAssignmentTarget(element, ctx);
    } else {
      validateBindingPattern(element, ctx);
    }
  }
}

function checkDisallowedComputedMemberBase(baseExpr: Expression, ctx: WalkContext): void {
  const base = unwrapExpression(baseExpr);

  if (base.type === "Identifier") {
    if (!isBoundInScopes(base.name, ctx.scopes) && ALLOWED_CUSTOM_TOOL_GLOBALS.has(base.name)) {
      pushUnsafe(
        ctx,
        `global-index:${base.name}`,
        `dynamic bracket indexing on built-in global "${base.name}[...]" is not allowed`,
      );
      return;
    }
    if (isFunctionBinding(base.name, ctx.scopes)) {
      pushUnsafe(
        ctx,
        `computed-index-fn:${base.name}`,
        `dynamic bracket indexing on function "${base.name}[...]" is not allowed`,
      );
    }
    return;
  }

  if (base.type === "ArrowFunctionExpression" || base.type === "FunctionExpression") {
    pushUnsafe(
      ctx,
      "computed-index-fn-expr",
      "dynamic bracket indexing on function expression is not allowed",
    );
    return;
  }

  if (base.type === "ObjectExpression") {
    pushUnsafe(
      ctx,
      "computed-index-object-literal",
      'dynamic bracket indexing on object literal "({...})[...]" is not allowed',
    );
    return;
  }

  if (base.type === "Literal" && typeof base.value !== "string") {
    pushUnsafe(
      ctx,
      "computed-index-literal",
      "dynamic bracket indexing on non-string literal is not allowed",
    );
    return;
  }

  if (base.type === "MemberExpression") {
    const rootGlobal = getUnboundGlobalRootName(base, ctx.scopes);
    if (rootGlobal !== null) {
      pushUnsafe(
        ctx,
        `global-member-index:${rootGlobal}`,
        `dynamic bracket indexing on built-in global member "${rootGlobal}...[...]" is not allowed`,
      );
      return;
    }
    if (!base.computed && base.object.type !== "Super") {
      const rootObj = unwrapExpression(base.object);
      if (
        rootObj.type === "Literal" ||
        rootObj.type === "ArrayExpression" ||
        rootObj.type === "ObjectExpression" ||
        rootObj.type === "TemplateLiteral" ||
        rootObj.type === "ArrowFunctionExpression" ||
        rootObj.type === "FunctionExpression" ||
        rootObj.type === "NewExpression" ||
        (rootObj.type === "Identifier" && isFunctionBinding(rootObj.name, ctx.scopes))
      ) {
        pushUnsafe(
          ctx,
          "computed-index-literal-member",
          "dynamic bracket indexing on member of literal, function, or expression is not allowed",
        );
      }
    }
  }
}

function walkMemberExpression(
  node: MemberExpression,
  ctx: WalkContext,
  position: ExprPosition,
  isMutationTarget = false,
): void {
  if (node.object.type === "Super") {
    pushUnsafe(ctx, "node:Super", 'disallowed "super" expression');
    return;
  }
  if (node.property.type === "PrivateIdentifier") {
    pushUnsafe(ctx, "node:PrivateIdentifier", "private fields are not allowed");
    return;
  }

  if (!node.computed) {
    walkExpression(node.object, ctx, isMutationTarget ? "value" : "member-object");

    if (node.property.type === "Identifier") {
      const propName = node.property.name;
      if (FORBIDDEN_CUSTOM_TOOL_PROPERTIES.has(propName)) {
        pushUnsafe(ctx, `prop:${propName}`, `access to forbidden property ".${propName}"`);
      }
      const directGlobal = isUnboundAllowedGlobal(node.object, ctx.scopes);
      if (directGlobal === "Object" && FORBIDDEN_OBJECT_META_METHODS.has(propName)) {
        pushUnsafe(
          ctx,
          `object-meta:${propName}`,
          `disallowed Object meta-programming method "Object.${propName}"`,
        );
      }
      if (
        directGlobal !== null &&
        FORBIDDEN_ERROR_GLOBALS.has(directGlobal) &&
        FORBIDDEN_ERROR_PROPERTIES.has(propName)
      ) {
        pushUnsafe(
          ctx,
          `error-meta:${directGlobal}.${propName}`,
          `disallowed Error property "${directGlobal}.${propName}"`,
        );
      }

      if (!isMutationTarget) {
        const rootGlobal = getUnboundGlobalRootName(node, ctx.scopes);
        if (rootGlobal !== null) {
          const allowedDirectUse =
            position === "call-callee" ||
            position === "new-callee" ||
            position === "member-object" ||
            position === "instanceof-rhs" ||
            isDirectSafeGlobalConstant(node, ctx.scopes);
          if (!allowedDirectUse) {
            pushUnsafe(
              ctx,
              `global-member-value:${rootGlobal}.${propName}`,
              `built-in global member "${rootGlobal}.${propName}" must be called directly and cannot be aliased or passed as a value`,
            );
          }
        }
      }
    }
    return;
  }

  // Computed member access: obj[expr]
  checkDisallowedComputedMemberBase(node.object, ctx);
  walkExpression(node.object, ctx, "value");
  checkForbiddenLiteralsInKeyExpr(node.property, ctx);
  walkExpression(node.property, ctx, "value");
}

function walkObjectExpression(node: ObjectExpression, ctx: WalkContext): void {
  for (const prop of node.properties) {
    if (prop.type === "SpreadElement") {
      walkExpression(prop.argument, ctx, "value");
      continue;
    }

    const objProp: Property = prop;
    if (objProp.kind !== "init") {
      pushUnsafe(
        ctx,
        `accessor:${objProp.kind}`,
        `object literal "${objProp.kind}" accessors are not allowed`,
      );
    }
    if (objProp.computed) {
      checkForbiddenLiteralsInKeyExpr(objProp.key, ctx);
      walkExpression(objProp.key, ctx, "value");
    } else if (objProp.key.type === "Identifier") {
      if (FORBIDDEN_CUSTOM_TOOL_PROPERTIES.has(objProp.key.name)) {
        pushUnsafe(
          ctx,
          `prop:${objProp.key.name}`,
          `forbidden object literal property "${objProp.key.name}"`,
        );
      }
    } else if (objProp.key.type === "Literal" && typeof objProp.key.value === "string") {
      if (FORBIDDEN_CUSTOM_TOOL_PROPERTIES.has(objProp.key.value)) {
        pushUnsafe(
          ctx,
          `prop:${objProp.key.value}`,
          `forbidden object literal property "${objProp.key.value}"`,
        );
      }
    }

    walkExpression(objProp.value, ctx, "value");
  }
}

function checkCallbackSinkArguments(
  args: readonly (Expression | SpreadElement)[],
  callbackIndices: readonly number[],
  sinkLabel: string,
  ctx: WalkContext,
): void {
  const indexSet = new Set<number>(callbackIndices);
  if (hasTaintedArgAtIndices(args, indexSet, ctx, 0)) {
    pushUnsafe(
      ctx,
      `tainted-callback:${sinkLabel}`,
      `passing a value from computed property lookup as callback to "${sinkLabel}" is not allowed`,
    );
  }
}

function walkCallExpression(expr: CallExpression, ctx: WalkContext): void {
  if (expr.callee.type === "Super") {
    pushUnsafe(ctx, "node:Super", 'disallowed "super" call');
    return;
  }

  const unwrappedCallee = unwrapExpression(expr.callee);
  if (unwrappedCallee.type === "MemberExpression" && unwrappedCallee.computed) {
    pushUnsafe(
      ctx,
      "computed-call",
      "calling a computed member expression (obj[expr](...)) is not allowed",
    );
  } else if (isTaintedCallee(expr.callee, ctx)) {
    pushUnsafe(
      ctx,
      "tainted-call",
      "invoking a value obtained from a computed property lookup is not allowed",
    );
  }

  let callbackSafeArgIndex = -1;

  if (
    unwrappedCallee.type === "MemberExpression" &&
    !unwrappedCallee.computed &&
    unwrappedCallee.object.type !== "Super" &&
    unwrappedCallee.property.type === "Identifier"
  ) {
    const methodName = unwrappedCallee.property.name;
    const directGlobal = isUnboundAllowedGlobal(unwrappedCallee.object, ctx.scopes);

    // Restrict Object.assign first argument to an ObjectExpression literal (`{}`)
    if (directGlobal === "Object" && methodName === "assign") {
      const firstArg = expr.arguments[0];
      const validTarget =
        firstArg !== undefined &&
        firstArg.type !== "SpreadElement" &&
        unwrapParens(firstArg).type === "ObjectExpression";
      if (!validTarget) {
        pushUnsafe(
          ctx,
          "object-assign-target",
          '"Object.assign" first argument must be an object literal "{}"',
        );
      }
    }

    // Built-in global callback sinks
    if (directGlobal === "Array" && methodName === "from") {
      checkCallbackSinkArguments(expr.arguments, [1], "Array.from", ctx);
      const arg0 = expr.arguments[0];
      const arg1 = expr.arguments[1];
      if (
        arg0 !== undefined &&
        arg1 !== undefined &&
        arg1.type !== "SpreadElement" &&
        hasExpressionTaintedValue(arg0.type === "SpreadElement" ? arg0.argument : arg0, ctx)
      ) {
        const cbSum = resolveExpressionFunctionSummary(arg1, ctx);
        if (cbSum?.callableParamIndices.has(0)) {
          pushUnsafe(
            ctx,
            "tainted-callback-receiver:Array.from",
            'passing a tainted iterable to an invoking callback in "Array.from" is not allowed',
          );
        }
      }
      callbackSafeArgIndex = 1;
    } else if (directGlobal === "JSON" && methodName === "parse") {
      checkCallbackSinkArguments(expr.arguments, [1], "JSON.parse", ctx);
    } else {
      // Prototype / instance callback sinks (.then, .catch, .finally, .map, .filter, .reduce, .sort, ...)
      const sinkIndices = CALLBACK_SINK_METHODS.get(methodName);
      if (sinkIndices !== undefined) {
        checkCallbackSinkArguments(expr.arguments, sinkIndices, `.${methodName}`, ctx);
      }

      // Guard against `[args[k]].map((fn) => fn())` and `Promise.resolve(args[k]).then((fn) => fn())`
      if (
        RECEIVER_ELEMENT_CALLBACK_METHODS.has(methodName) &&
        isExpressionTainted(unwrappedCallee.object, ctx)
      ) {
        const cbArg = expr.arguments[0];
        if (cbArg !== undefined && cbArg.type !== "SpreadElement") {
          const cbSum = resolveExpressionFunctionSummary(cbArg, ctx);
          if (cbSum?.callableParamIndices.has(0)) {
            pushUnsafe(
              ctx,
              `tainted-callback-receiver:.${methodName}`,
              `invoking tainted elements inside ".${methodName}(...)" callback is not allowed`,
            );
          }
        }
      }
      if (REDUCE_CALLBACK_METHODS.has(methodName)) {
        const cbArg = expr.arguments[0];
        if (cbArg !== undefined && cbArg.type !== "SpreadElement") {
          const cbSum = resolveExpressionFunctionSummary(cbArg, ctx);
          if (cbSum !== null) {
            if (
              isExpressionTainted(unwrappedCallee.object, ctx) &&
              cbSum.callableParamIndices.has(1)
            ) {
              pushUnsafe(
                ctx,
                `tainted-callback-receiver:.${methodName}`,
                `invoking tainted elements inside ".${methodName}(...)" callback is not allowed`,
              );
            }
            const initArg = expr.arguments[1];
            if (
              initArg !== undefined &&
              initArg.type !== "SpreadElement" &&
              isExpressionTainted(initArg, ctx) &&
              cbSum.callableParamIndices.has(0)
            ) {
              pushUnsafe(
                ctx,
                `tainted-callback-init:.${methodName}`,
                `invoking tainted accumulator inside ".${methodName}(...)" callback is not allowed`,
              );
            }
          }
        }
      }

      // Allow pure value-converter globals (e.g. arr.map(Number), arr.filter(Boolean))
      if (
        SAFE_CALLBACK_RECEIVER_METHODS.has(methodName) &&
        !receiverHasCustomMethod(unwrappedCallee.object, methodName, ctx)
      ) {
        callbackSafeArgIndex = 0;
      }
    }
  }

  // Guard against passing tainted values to user-defined functions that invoke their parameter
  const calleeSummary = resolveExpressionFunctionSummary(expr.callee, ctx);
  if (calleeSummary !== null && calleeSummary.callableParamIndices.size > 0) {
    if (hasTaintedArgAtIndices(expr.arguments, calleeSummary.callableParamIndices, ctx, 0)) {
      pushUnsafe(
        ctx,
        "tainted-callback:user-fn",
        "passing a value from computed property lookup to a function that invokes it is not allowed",
      );
    }
  }

  walkExpression(expr.callee, ctx, "call-callee");

  for (let i = 0; i < expr.arguments.length; i += 1) {
    const arg = expr.arguments[i];
    if (arg === undefined) {
      continue;
    }
    if (arg.type === "SpreadElement") {
      walkExpression(arg.argument, ctx, "value");
    } else {
      walkExpression(arg, ctx, i === callbackSafeArgIndex ? "callback-safe-arg" : "value");
    }
  }
}

function walkNewExpression(expr: NewExpression, ctx: WalkContext): void {
  const unwrappedCallee = unwrapExpression(expr.callee);
  if (unwrappedCallee.type === "MemberExpression" && unwrappedCallee.computed) {
    pushUnsafe(
      ctx,
      "computed-new",
      "constructing via a computed member expression (new obj[expr](...)) is not allowed",
    );
  } else if (isTaintedCallee(expr.callee, ctx)) {
    pushUnsafe(
      ctx,
      "tainted-new",
      "constructing from a value obtained via computed property lookup is not allowed",
    );
  }

  if (isUnboundAllowedGlobal(unwrappedCallee, ctx.scopes) === "Promise") {
    checkCallbackSinkArguments(expr.arguments, [0], "new Promise", ctx);
  }

  walkExpression(expr.callee, ctx, "new-callee");
  for (const arg of expr.arguments) {
    if (arg.type === "SpreadElement") {
      walkExpression(arg.argument, ctx, "value");
    } else {
      walkExpression(arg, ctx, "value");
    }
  }
}

function walkFunctionBody(fn: FunctionAstNode, ctx: WalkContext): void {
  if (fn.generator) {
    pushUnsafe(ctx, "node:GeneratorFunction", "generator functions are not allowed");
  }

  const fnScope = getOrCreateScope(ctx.scopeMap, fn);
  ctx.scopes.push(fnScope);
  try {
    for (const param of fn.params) {
      validateBindingPattern(param, ctx);
    }
    if (fn.body.type === "BlockStatement") {
      for (const stmt of fn.body.body) {
        walkStatement(stmt, ctx);
      }
    } else {
      walkExpression(fn.body, ctx, "value");
    }
  } finally {
    ctx.scopes.pop();
  }
}

function walkVariableDeclaration(decl: VariableDeclaration, ctx: WalkContext): void {
  if (decl.kind !== "var" && decl.kind !== "let" && decl.kind !== "const") {
    pushUnsafe(
      ctx,
      `var-kind:${decl.kind}`,
      `variable declaration kind "${decl.kind}" is not allowed`,
    );
  }
  for (const item of decl.declarations) {
    validateBindingPattern(item.id, ctx);
    if (item.init !== null && item.init !== undefined) {
      walkExpression(item.init, ctx, "value");
    }
  }
}

function walkBlockStatement(block: BlockStatement, ctx: WalkContext): void {
  const blockScope = getOrCreateScope(ctx.scopeMap, block);
  ctx.scopes.push(blockScope);
  try {
    for (const stmt of block.body) {
      walkStatement(stmt, ctx);
    }
  } finally {
    ctx.scopes.pop();
  }
}

function walkSwitchStatement(stmt: SwitchStatement, ctx: WalkContext): void {
  walkExpression(stmt.discriminant, ctx, "value");
  const switchScope = getOrCreateScope(ctx.scopeMap, stmt);
  ctx.scopes.push(switchScope);
  try {
    for (const switchCase of stmt.cases) {
      if (switchCase.test !== null && switchCase.test !== undefined) {
        walkExpression(switchCase.test, ctx, "value");
      }
      for (const child of switchCase.consequent) {
        walkStatement(child, ctx);
      }
    }
  } finally {
    ctx.scopes.pop();
  }
}

function walkCatchClause(handler: CatchClause, ctx: WalkContext): void {
  const catchScope = getOrCreateScope(ctx.scopeMap, handler);
  ctx.scopes.push(catchScope);
  try {
    if (handler.param !== null && handler.param !== undefined) {
      validateBindingPattern(handler.param, ctx);
    }
    for (const stmt of handler.body.body) {
      walkStatement(stmt, ctx);
    }
  } finally {
    ctx.scopes.pop();
  }
}

function walkForStatement(stmt: ForStatement, ctx: WalkContext): void {
  const hasLexicalInit =
    stmt.init !== null &&
    stmt.init !== undefined &&
    stmt.init.type === "VariableDeclaration" &&
    (stmt.init.kind === "let" || stmt.init.kind === "const");

  if (
    hasLexicalInit &&
    stmt.init !== null &&
    stmt.init !== undefined &&
    stmt.init.type === "VariableDeclaration"
  ) {
    const loopScope = getOrCreateScope(ctx.scopeMap, stmt);
    ctx.scopes.push(loopScope);
    try {
      walkVariableDeclaration(stmt.init, ctx);
      if (stmt.test !== null && stmt.test !== undefined) {
        walkExpression(stmt.test, ctx, "value");
      }
      if (stmt.update !== null && stmt.update !== undefined) {
        walkExpression(stmt.update, ctx, "value");
      }
      walkStatement(stmt.body, ctx);
    } finally {
      ctx.scopes.pop();
    }
    return;
  }

  if (stmt.init !== null && stmt.init !== undefined) {
    if (stmt.init.type === "VariableDeclaration") {
      walkVariableDeclaration(stmt.init, ctx);
    } else {
      walkExpression(stmt.init, ctx, "value");
    }
  }
  if (stmt.test !== null && stmt.test !== undefined) {
    walkExpression(stmt.test, ctx, "value");
  }
  if (stmt.update !== null && stmt.update !== undefined) {
    walkExpression(stmt.update, ctx, "value");
  }
  walkStatement(stmt.body, ctx);
}

function walkForInOrOfStatement(stmt: ForInStatement | ForOfStatement, ctx: WalkContext): void {
  walkExpression(stmt.right, ctx, "value");

  if (stmt.left.type === "VariableDeclaration") {
    const isLexical = stmt.left.kind === "let" || stmt.left.kind === "const";
    if (isLexical) {
      const loopScope = getOrCreateScope(ctx.scopeMap, stmt);
      ctx.scopes.push(loopScope);
      try {
        walkVariableDeclaration(stmt.left, ctx);
        walkStatement(stmt.body, ctx);
      } finally {
        ctx.scopes.pop();
      }
      return;
    }
    walkVariableDeclaration(stmt.left, ctx);
    walkStatement(stmt.body, ctx);
    return;
  }

  validateAssignmentTarget(stmt.left, ctx);
  walkStatement(stmt.body, ctx);
}

function walkExportNamedDeclaration(node: ExportNamedDeclaration, ctx: WalkContext): void {
  if (node.source !== null && node.source !== undefined) {
    pushUnsafe(ctx, "node:ExportReexport", "re-exporting from external modules is not allowed");
    return;
  }
  if (node.declaration !== null && node.declaration !== undefined) {
    walkStatement(node.declaration, ctx);
  }
  for (const specifier of node.specifiers) {
    if (specifier.local.type === "Identifier") {
      validateIdentifierReference(specifier.local, ctx, "value");
    }
  }
}

function walkStatement(stmt: Statement | ModuleDeclaration, ctx: WalkContext): void {
  switch (stmt.type) {
    case "ExpressionStatement":
      walkExpression(stmt.expression, ctx, "value");
      return;
    case "BlockStatement":
      walkBlockStatement(stmt, ctx);
      return;
    case "EmptyStatement":
      return;
    case "ReturnStatement":
      if (stmt.argument !== null && stmt.argument !== undefined) {
        walkExpression(stmt.argument, ctx, "value");
      }
      return;
    case "BreakStatement":
    case "ContinueStatement":
      if (stmt.label !== null && stmt.label !== undefined) {
        pushUnsafe(ctx, "node:LabeledJump", "labeled break/continue statements are not allowed");
      }
      return;
    case "IfStatement":
      walkExpression(stmt.test, ctx, "value");
      walkStatement(stmt.consequent, ctx);
      if (stmt.alternate !== null && stmt.alternate !== undefined) {
        walkStatement(stmt.alternate, ctx);
      }
      return;
    case "SwitchStatement":
      walkSwitchStatement(stmt, ctx);
      return;
    case "ThrowStatement":
      walkExpression(stmt.argument, ctx, "value");
      return;
    case "TryStatement":
      walkBlockStatement(stmt.block, ctx);
      if (stmt.handler !== null && stmt.handler !== undefined) {
        walkCatchClause(stmt.handler, ctx);
      }
      if (stmt.finalizer !== null && stmt.finalizer !== undefined) {
        walkBlockStatement(stmt.finalizer, ctx);
      }
      return;
    case "WhileStatement":
      walkExpression(stmt.test, ctx, "value");
      walkStatement(stmt.body, ctx);
      return;
    case "DoWhileStatement":
      walkStatement(stmt.body, ctx);
      walkExpression(stmt.test, ctx, "value");
      return;
    case "ForStatement":
      walkForStatement(stmt, ctx);
      return;
    case "ForInStatement":
    case "ForOfStatement":
      walkForInOrOfStatement(stmt, ctx);
      return;
    case "FunctionDeclaration":
      walkFunctionBody(stmt, ctx);
      return;
    case "VariableDeclaration":
      walkVariableDeclaration(stmt, ctx);
      return;
    case "ExportNamedDeclaration":
      walkExportNamedDeclaration(stmt, ctx);
      return;
    case "ImportDeclaration":
    case "ExportDefaultDeclaration":
    case "ExportAllDeclaration":
    case "WithStatement":
    case "DebuggerStatement":
    case "ClassDeclaration":
    case "LabeledStatement":
      pushUnsafe(ctx, `node:${stmt.type}`, `disallowed AST node "${stmt.type}"`);
      return;
    default: {
      const unknownNode: Node = stmt;
      pushUnsafe(ctx, `node:${unknownNode.type}`, `disallowed AST node "${unknownNode.type}"`);
    }
  }
}

function walkExpression(expr: Expression, ctx: WalkContext, position: ExprPosition): void {
  switch (expr.type) {
    case "Identifier":
      validateIdentifierReference(expr, ctx, position);
      return;
    case "Literal":
      return;
    case "ThisExpression":
      return;
    case "ArrayExpression":
      for (const el of expr.elements) {
        if (el === null) {
          continue;
        }
        if (el.type === "SpreadElement") {
          walkExpression(el.argument, ctx, "value");
        } else {
          walkExpression(el, ctx, "value");
        }
      }
      return;
    case "ObjectExpression":
      walkObjectExpression(expr, ctx);
      return;
    case "FunctionExpression":
    case "ArrowFunctionExpression":
      walkFunctionBody(expr, ctx);
      return;
    case "UnaryExpression":
      if (expr.operator === "delete") {
        const target = unwrapExpression(expr.argument);
        if (target.type === "MemberExpression") {
          validateMemberMutation(target, ctx);
        }
      }
      walkExpression(expr.argument, ctx, "value");
      return;
    case "UpdateExpression":
      if (expr.argument.type === "Identifier" || expr.argument.type === "MemberExpression") {
        validateAssignmentTarget(expr.argument, ctx);
      } else {
        walkExpression(expr.argument, ctx, "value");
      }
      return;
    case "BinaryExpression":
      if (expr.left.type === "PrivateIdentifier") {
        pushUnsafe(ctx, "node:PrivateIdentifier", "private fields are not allowed");
      } else {
        walkExpression(expr.left, ctx, "value");
      }
      walkExpression(expr.right, ctx, expr.operator === "instanceof" ? "instanceof-rhs" : "value");
      return;
    case "AssignmentExpression":
      validateAssignmentTarget(expr.left, ctx);
      walkExpression(expr.right, ctx, "value");
      return;
    case "LogicalExpression":
      walkExpression(expr.left, ctx, "value");
      walkExpression(expr.right, ctx, "value");
      return;
    case "MemberExpression":
      walkMemberExpression(expr, ctx, position, false);
      return;
    case "ConditionalExpression":
      walkExpression(expr.test, ctx, "value");
      walkExpression(expr.consequent, ctx, "value");
      walkExpression(expr.alternate, ctx, "value");
      return;
    case "CallExpression":
      walkCallExpression(expr, ctx);
      return;
    case "NewExpression":
      walkNewExpression(expr, ctx);
      return;
    case "SequenceExpression":
      for (const sub of expr.expressions) {
        walkExpression(sub, ctx, "value");
      }
      return;
    case "TemplateLiteral":
      for (const sub of expr.expressions) {
        walkExpression(sub, ctx, "value");
      }
      return;
    case "AwaitExpression":
      walkExpression(expr.argument, ctx, "value");
      return;
    case "ChainExpression":
      walkExpression(expr.expression, ctx, position);
      return;
    case "ParenthesizedExpression":
      walkExpression(expr.expression, ctx, "value");
      return;
    case "ImportExpression":
    case "ClassExpression":
    case "MetaProperty":
    case "TaggedTemplateExpression":
    case "YieldExpression":
      pushUnsafe(ctx, `node:${expr.type}`, `disallowed AST node "${expr.type}"`);
      return;
    default: {
      const unknownNode: Node = expr;
      pushUnsafe(ctx, `node:${unknownNode.type}`, `disallowed AST node "${unknownNode.type}"`);
    }
  }
}

function hasExportedRunFunction(program: Program): boolean {
  for (const stmt of program.body) {
    if (
      stmt.type === "ExportNamedDeclaration" &&
      (stmt.source === null || stmt.source === undefined) &&
      stmt.declaration !== null &&
      stmt.declaration !== undefined &&
      stmt.declaration.type === "FunctionDeclaration" &&
      stmt.declaration.id?.name === "run" &&
      !stmt.declaration.generator
    ) {
      return true;
    }
  }
  return false;
}

export function validateCustomToolAst(
  code: string,
  options?: ValidateCustomToolAstOptions,
): readonly HarnessValidationIssue[] {
  const requireRunExport = options?.requireRunExport ?? true;
  const codePath =
    options?.codePath ??
    (options?.toolKey !== undefined ? `customTools.${options.toolKey}.code` : "code");
  const label =
    options?.toolKey !== undefined ? `Custom tool "${options.toolKey}" code` : "Custom tool code";

  const comments: string[] = [];
  let program: Program;
  try {
    program = parse(code, {
      ecmaVersion: "latest",
      sourceType: "module",
      onComment: (_isBlock: boolean, text: string) => {
        comments.push(text);
      },
    });
  } catch (error: unknown) {
    const detail = error instanceof Error ? error.message : String(error);
    return [
      {
        code: "INVALID_CUSTOM_TOOL_CODE",
        path: codePath,
        message: `${label} failed ESM JavaScript syntax parsing: ${detail}`,
      },
    ];
  }

  const analysis = runFixedPointAnalysis(program);
  const ctx: WalkContext = {
    codePath,
    label,
    issues: [],
    scopeMap: analysis.scopeMap,
    fnNodeSummaries: analysis.fnNodeSummaries,
    scopes: [],
    emittedKeys: new Set<string>(),
  };

  for (const commentText of comments) {
    const match = FORBIDDEN_COMMENT_DIRECTIVE_REGEX.exec(commentText);
    if (match !== null) {
      pushUnsafe(
        ctx,
        `comment:${match[0].toLowerCase()}`,
        `forbidden lint/type-check suppression comment "${match[0]}"`,
      );
    }
  }

  if (requireRunExport && !hasExportedRunFunction(program)) {
    pushUniqueIssue(
      ctx,
      "INVALID_CUSTOM_TOOL_CODE",
      "missing-run-export",
      `${label} must export "export function run(args, ctx)" or "export async function run(args, ctx)".`,
    );
  }

  const moduleScope = getOrCreateScope(ctx.scopeMap, program);
  ctx.scopes.push(moduleScope);
  try {
    for (const stmt of program.body) {
      walkStatement(stmt, ctx);
    }
  } finally {
    ctx.scopes.pop();
  }

  return ctx.issues;
}
