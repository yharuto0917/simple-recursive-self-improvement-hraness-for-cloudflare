# Simple Recursive Self-Improvement Harness for Cloudflare (`harness-squared-cf`)

[English](README.md) | [日本語](README.ja.md)

Cloudflare Workers、Durable Objects、Cloudflare Workflows、`@cloudflare/sandbox` 上に構築されたドメイン単位の再帰的自己改善ハーネスです。LLMソルバーによるタスク実行、改善案（不変条件ブランチ `inv` / ドメイン固有ブランチ `dom`）の提案と検証、有望な案の統合、実行結果からのリフレクションを行い、さらにサンドボックス上で検証されたカスタムツールを静的 TypeScript コードへ昇格させるパイプラインを備えています。

## アーキテクチャ概要

- **`DomainHarnessAgent` (`src/agent/`)**: `agents` SDK を用いた Durable Object。ドメインごとにハーネスのバージョン履歴、実行（Run）レコード、リフレクションライブラリ、ランタイム設定のオーバーライド、カスタムツールの実行統計を管理します。
- **`HarnessWorkflow` (`src/workflow/`)**: `AgentWorkflow` による 6 ステップの再帰的自己改善ループを実行します。
  1. `base-rollout`: 現在のベースハーネスでタスクを実行します。
  2. `propose`: 不変条件（`inv`）とドメイン固有（`dom`）の改善案を順次提案します（Gemini の暗黙的プレフィックスキャッシュを効かせるため逐次実行）。
  3. `probe`: 変更のあった提案のみを並列でロールアウト検証します（`probe-inv` / `probe-dom`）。
  4. `compose`: 候補ハーネスを統合・選定します（改善不要な場合は `KEEP_BASE` 高速パスへ進みます）。
  5. `final-rollout`: 統合された候補ハーネスを実行します。
  6. `reflect` & コミット: 実行結果から教訓を抽出してライブラリに蓄積し、Run と新バージョンのハーネスをアトミックに保存します。
- **`ToolSandbox` (`src/sandbox/`)**: `@cloudflare/sandbox` と Cloudflare Containers (`Dockerfile`) を利用した隔離コンテナ実行環境です。AST 許可リスト（`src/harness/ast-guard.ts`）により LLM が生成した JavaScript ツールを安全に実行し、静的 TypeScript への昇格候補を追跡します。
- **Go CLI & 対話型 TUI (`cli/`)**: Go、Cobra、Bubble Tea v2 で実装された `cf-rsi-harness`。タスク投入、ハーネス差分やライブラリの閲覧、設定変更、サンドボックスツールの静的コード昇格、ライブ TUI ダッシュボードによる監視を行えます。

## 技術スタック

- **ランタイム・インフラ**: Cloudflare Workers, Durable Objects (SQLite), Cloudflare Workflows, Cloudflare Containers (`@cloudflare/sandbox`)
- **バックエンド・AI**: TypeScript, Hono, `@google/genai`, `agents`, `acorn`, `zod`
- **CLI / TUI**: Go 1.26, Cobra, Bubble Tea v2, Lip Gloss v2
- **開発ツール・テスト**: Wrangler, Vitest (`@cloudflare/vitest-plugin`), Biome

## 前提条件

- Node.js 22 以上および npm（または pnpm）
- Workers、Durable Objects、Workflows、Containers が有効な Cloudflare アカウント（デプロイ・コンテナサンドボックス利用時）
- Gemini API キー（`GEMINI_API_KEY`）
- Go 1.26 以上（`cli/cf-rsi-harness` をソースからビルドする場合）

## セットアップ・ローカル開発

1. **依存パッケージのインストール**:
   ```bash
   npm install
   ```

2. **環境変数の設定**:
   `.dev.vars.example` を `.dev.vars` にコピーし、`GEMINI_API_KEY` を設定します。
   ```bash
   cp .dev.vars.example .dev.vars
   ```
   `.dev.vars` の例:
   ```dotenv
   GEMINI_API_KEY="your-gemini-api-key"

   # wrangler.jsonc の vars を上書きする場合（任意）:
   # SOLVER_MODEL="gemini-4-hydrogen"
   # IMPROVER_MODEL="gemini-4-hydrogen"
   # MAX_TOOL_TURNS="12"
   ```

3. **ローカル開発サーバーの起動**:
   ```bash
   npm run dev
   ```
   デフォルトでは `http://127.0.0.1:8787` で API が起動します。

4. **Cloudflare へのデプロイ**:
   シークレットを登録してデプロイします。
   ```bash
   npx wrangler secret put GEMINI_API_KEY
   npm run deploy
   ```

## HTTP API エンドポイント一覧

すべてのエンドポイントは `:domain` スコープで動作します（`src/index.ts`）。

| メソッド | パス | 説明 |
| --- | --- | --- |
| `POST` | `/domains/:domain/tasks` | タスク実行（Run）をキューに投入 |
| `GET` | `/domains/:domain/runs` | ドメインの Run 一覧を取得 |
| `GET` | `/domains/:domain/runs/:runId` | Run のステータス、メトリクス、ステップ詳細を取得 |
| `GET` | `/domains/:domain/harness` | アクティブなハーネスとバージョン履歴を取得 |
| `GET` | `/domains/:domain/library` | 蓄積されたリフレクションの教訓一覧を取得 |
| `GET` | `/domains/:domain/config` | 有効なランタイム設定とオーバーライドを取得 |
| `PATCH` | `/domains/:domain/config` | ドメイン単位のランタイム設定を更新 |
| `GET` | `/domains/:domain/tools/candidates` | 静的コード昇格候補のカスタムツール一覧を取得 |
| `POST` | `/domains/:domain/tools/:toolName/mark-graduated` | カスタムツールを昇格済みとしてマーク |

## CLI & TUI (`cf-rsi-harness`)

`cf-rsi-harness` は、Workers HTTP API の操作、Run の監視、ハーネス差分の確認、ドメイン設定の更新、およびサンドボックスで検証されたカスタムツールの静的 TypeScript 昇格を行うための Go 製 CLI・対話型 TUI ダッシュボードです。

### ビルド・実行

```bash
cd cli
go build -o bin/cf-rsi-harness ./cmd/cf-rsi-harness

# バイナリをビルドせずに直接実行する場合
go run ./cmd/cf-rsi-harness --help
```

### グローバルフラグ・優先順位・終了コード

設定の優先順位は **フラグ > 環境変数 > デフォルト値** です。

| フラグ | 短縮 | 環境変数 | デフォルト | 説明 |
| --- | --- | --- | --- | --- |
| `--api-url` | `-u` | `HARNESS_API_URL` | `http://127.0.0.1:8787` | Workers HTTP API のベース URL |
| `--domain` | `-d` | `HARNESS_DOMAIN` | `default` | 対象ドメイン名 |
| `--json` | `-j` | — | `false` | 整形済み JSON を標準出力へ出力（`tui` と `run --watch` では使用不可） |
| `--timeout` | `-t` | `HARNESS_TIMEOUT` | `30s` | リクエスト単位の HTTP タイムアウト |

終了コード:
- `0`: 正常終了（`run --wait` の場合はステータスが `completed` で終了）
- `1`: ランタイム・ネットワーク・API エラー（または `run --wait` でステータスが `failed`）
- `2`: CLI 引数・フラグ・入力バリデーションエラー

### サブコマンドと使用例

#### 1. `run` — タスク実行（Run）の投入

```bash
# インラインプロンプトと入力ファイルを指定して実行し、完了まで待機
cf-rsi-harness run --prompt "sales.csv を分析して異常値を要約して" \
  --file data/sales.csv=samples/sales.csv \
  --wait

# ファイル（または "-" で標準入力）からプロンプトを読み込み、ディレクトリ配下を添付して TUI で監視
cf-rsi-harness run --prompt-file task.md --files-dir ./inputs --watch

# この Run のみモデルや最大ツールターン数を上書き
cf-rsi-harness run --task-id my-task-01 --prompt "..." \
  --solver-model gemini-4-neon --improver-model gemini-4-carbon --max-tool-turns 16
```

主なフラグ:
- `--task-id`: タスク識別子（デフォルト: `task-YYYYMMDD-HHMMSS`）
- `--prompt` / `--prompt-file`: プロンプト文字列またはファイルパス（`-` で標準入力、併用不可）
- `--file <virtual-name>=<local-path>`: 入力ファイルを添付（複数指定可）
- `--files-dir <dir>`: ディレクトリ内のファイルを再帰的に添付（隠しファイルとシンボリックリンクは除外）
- `--solver-model`, `--improver-model`, `--max-tool-turns` (`1..30`): この Run のみ有効な設定オーバーライド
- `--wait`: 完了までポーリング待機（`completed` で `0`、`failed` で `1` を返却）
- `--watch` (`-w`): キュー投入後すぐに該当 Run を選択状態で対話型 TUI を起動（TTY 必須）
- `--poll-interval`: `--wait` / `--watch` 時のポーリング間隔（デフォルト: `2s`）

#### 2. `runs` — Run 一覧と詳細の確認

```bash
# 最近の Run 一覧を取得（1..100）
cf-rsi-harness runs --limit 20

# 特定 Run の詳細と永続化されたワークフローステップ内容を取得
cf-rsi-harness runs get <runId> --steps
```

#### 3. `harness` & `library` — ハーネス履歴・差分・教訓の確認

```bash
# アクティブなハーネスとバージョン履歴を表示
cf-rsi-harness harness --limit 20

# 指定バージョンのカラー差分を表示
cf-rsi-harness harness --diff 5

# 過去の各バージョンのハーネス全文を含めて JSON 出力
cf-rsi-harness harness --include-harness --json

# 蓄積されたリフレクション教訓の一覧を表示
cf-rsi-harness library --limit 50
```

#### 4. `config` — ドメイン単位のランタイム設定の確認・変更

```bash
# デフォルト値・オーバーライド・有効な設定を確認
cf-rsi-harness config get

# ドメイン単位のオーバーライドを設定
cf-rsi-harness config set --solver-model gemini-4-neon --max-tool-turns 16

# 特定項目のみリセット（フラグを省略するとすべてのオーバーライドをリセット）
cf-rsi-harness config reset --solver-model
cf-rsi-harness config reset
```

#### 5. `tools` — サンドボックスカスタムツールの静的 TypeScript 昇格

DO 内の動的カスタムツールを静的 TypeScript へ昇格させるパイプラインを実行します。

```bash
# 1. 昇格候補となるカスタムツール一覧を確認
cf-rsi-harness tools candidates --min-successes 5 --max-failure-rate 0.1

# 2. ディスクに書き込まず生成内容をプレビュー
cf-rsi-harness tools graduate <toolName> --dry-run

# 3. src/tools/<toolName>.ts, tests/tools/<toolName>.test.ts を生成し src/tools/registry.ts を更新
cf-rsi-harness tools graduate <toolName> --repo-root .

# 4. ブランチ作成・静的チェック (Biome + tsc)・コミット・push・`gh` による PR 作成まで実行（自動マージはしません）
cf-rsi-harness tools graduate <toolName> --open-pr --base dev --include-samples --run-generated-tests

# 5. PR のマージ・デプロイ後に DO 側の HarnessTree を同期
cf-rsi-harness tools mark-graduated <toolName> --pr-url https://github.com/org/repo/pull/123
```

補足:
- `tools graduate --include-samples` を付けると、記録された DO 実行サンプルを Vitest テストに埋め込みます（PII やシークレットが含まれないか確認の上で利用するオプトイン形式）。
- `tools mark-graduated` は `--code-hash` を省略した場合、`src/tools/<toolName>.ts` 先頭の `// Source-Code-Hash: <sha256>` から自動取得し、デフォルトでは DO の `customTools` から該当ツールを削除します（残したい場合は `--keep-custom-tool` を指定）。

#### 6. `tui` — 対話型ターミナルダッシュボード

Bubble Tea v2 製のライブダッシュボードを起動します（対話型 TTY 必須）。

```bash
cf-rsi-harness tui
cf-rsi-harness tui --domain default --run-id <runId> --poll-interval 2s
```

**タブとサブタブ構成:**
- `[1] Runs`: Run 一覧 + 詳細ペイン（6 サブタブ: `Overview`, `Base`, `INV`, `DOM`, `Compose`, `Final`）
- `[2] Harness`: ハーネスバージョン履歴 + 詳細ペイン（5 サブタブ: `Diff`, `System`, `Skills`, `Hooks`, `Tools` — `Tools` 表示時に昇格候補を遅延取得）
- `[3] Library`: 蓄積されたリフレクション教訓一覧 + 詳細ペイン

**主なキーバインド:**
- `1` / `2` / `3`: メインタブ切り替え（`Runs` / `Harness` / `Library`）
- `Tab`: 一覧ペインと詳細ペインのフォーカス切り替え
- `Enter`: 項目を選択して詳細ペインにフォーカス
- `[` / `h` および `]` / `l`: サブタブの切り替え（`Runs` / `Harness` タブ内）
- `j` / `↓` および `k` / `↑`: 項目移動（一覧ペイン）または 1 行スクロール（詳細ペイン）
- `Space` / `PgDn`, `PgUp`, `Ctrl+D`, `Ctrl+U`: ページ / 半ページスクロール
- `r`: ドメインデータを即時リフレッシュ
- `m`: Config モーダルを開く（`Tab`/`↓`, `Shift+Tab`/`↑` で項目移動、`Ctrl+R` でリセット、`Enter` で保存、`Esc` で閉じる）
- `?`: ヘルプオーバーレイの表示切り替え（`Esc` で閉じる）
- `q`: TUI を終了

## テスト・リント・型チェック

```bash
# Biome によるリント・フォーマットチェック
npm run lint

# Biome によるコードフォーマット
npm run format

# Wrangler 型生成および TypeScript 型チェック
npm run typecheck

# Vitest 全テストの実行（unit + workers）
npm test

# ユニットテスト / Workers 統合テストを個別に実行
npm run test:unit
npm run test:workers

# 一括チェック（lint + typecheck + test）
npm run check
```

Go CLI のテスト:

```bash
cd cli && go test ./...
```

## ディレクトリ構成

```text
.
├── src/
│   ├── index.ts          # Hono ルーター & Worker/DO/Workflow エクスポート
│   ├── agent/            # DomainHarnessAgent Durable Object & 永続化層
│   ├── workflow/         # HarnessWorkflow 6 ステップオーケストレーション
│   ├── executor/         # ソルバー実行、コンパクション、軌跡・ツール実行
│   ├── improver/         # 改善案の提案、統合、リフレクションロジック
│   ├── harness/          # ハーネススキーマ、差分計算、AST ガード、フック
│   ├── sandbox/          # ToolSandbox (@cloudflare/sandbox) コンテナランナー
│   ├── tools/            # 静的 TypeScript ツールレジストリ
│   ├── http/             # HTTP ハンドラ、ミドルウェア、バリデータ
│   └── llm/              # Gemini API クライアント、使用量・エラー処理
├── cli/                  # Go CLI & Bubble Tea v2 TUI (cf-rsi-harness)
├── tests/                # Vitest ユニット & Workers 統合・E2E テスト
├── Dockerfile            # @cloudflare/sandbox 用コンテナイメージ定義
└── wrangler.jsonc        # Cloudflare Workers / DO / Workflows / Containers 設定
```

## ライセンス

[Apache License 2.0](LICENSE)
