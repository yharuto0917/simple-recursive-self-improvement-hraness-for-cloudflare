package cli

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/api"
)

const maxPromptReadBytes = api.MaxTaskBodyBytes

// GenerateTaskID produces a deterministic UTC task ID in task-YYYYMMDD-HHMMSS format.
func GenerateTaskID(now time.Time) string {
	return fmt.Sprintf("task-%s", now.UTC().Format("20060102-150405"))
}

// LoadPrompt resolves and validates the task prompt from either --prompt or --prompt-file.
// Passing "-" to --prompt-file reads the prompt from stdin.
func LoadPrompt(
	promptFlag string,
	promptChanged bool,
	promptFileFlag string,
	promptFileChanged bool,
	stdin io.Reader,
) (string, error) {
	if promptChanged && promptFileChanged {
		return "", usageError(errors.New("cannot specify both --prompt and --prompt-file"))
	}
	if !promptChanged && !promptFileChanged {
		return "", usageError(errors.New("either --prompt or --prompt-file is required"))
	}

	var content string
	if promptChanged {
		content = promptFlag
	} else {
		if strings.TrimSpace(promptFileFlag) == "" {
			return "", usageError(errors.New("--prompt-file must not be empty"))
		}
		var (
			raw []byte
			err error
		)
		if promptFileFlag == "-" {
			if stdin == nil {
				return "", usageError(errors.New("cannot read prompt from stdin: stdin is unavailable"))
			}
			raw, err = io.ReadAll(io.LimitReader(stdin, int64(maxPromptReadBytes)+1))
			if err != nil {
				return "", usageError(fmt.Errorf("read prompt from stdin: %w", err))
			}
		} else {
			raw, err = readBoundedFile(promptFileFlag, maxPromptReadBytes)
			if err != nil {
				return "", usageError(fmt.Errorf("read --prompt-file %q: %w", promptFileFlag, err))
			}
		}
		if len(raw) > maxPromptReadBytes {
			return "", usageError(fmt.Errorf("prompt exceeds maximum read size of %d bytes", maxPromptReadBytes))
		}
		if !utf8.Valid(raw) {
			return "", usageError(errors.New("prompt must be valid UTF-8 text"))
		}
		content = string(raw)
	}

	if err := api.ValidatePrompt(content); err != nil {
		return "", usageError(err)
	}
	return content, nil
}

// CollectInputFiles collects virtual input files from --files-dir (recursive, skipping hidden
// files/directories and symlinks) and explicit --file <name=path> pairs. Explicit --file entries
// override --files-dir entries with the same virtual path.
func CollectInputFiles(fileSpecs []string, filesDir string) (map[string]string, error) {
	explicitFiles, err := parseExplicitFiles(fileSpecs)
	if err != nil {
		return nil, err
	}

	files := make(map[string]string, len(explicitFiles))
	if filesDir != "" {
		if err := collectFilesDir(filesDir, explicitFiles, files); err != nil {
			return nil, err
		}
	}

	for name, content := range explicitFiles {
		files[name] = content
	}

	if len(files) == 0 {
		return nil, nil
	}
	if err := api.ValidateFiles(files); err != nil {
		return nil, usageError(err)
	}
	return files, nil
}

func parseExplicitFiles(specs []string) (map[string]string, error) {
	out := make(map[string]string, len(specs))
	for _, spec := range specs {
		idx := strings.IndexByte(spec, '=')
		if idx <= 0 || idx == len(spec)-1 {
			return nil, usageError(fmt.Errorf("invalid --file %q: expected <virtual-name>=<local-path>", spec))
		}
		virtualName := spec[:idx]
		localPath := spec[idx+1:]

		if err := api.ValidateVirtualFilename(virtualName); err != nil {
			return nil, usageError(fmt.Errorf("invalid --file virtual name %q: %w", virtualName, err))
		}
		if _, exists := out[virtualName]; exists {
			return nil, usageError(fmt.Errorf("duplicate --file virtual path %q", virtualName))
		}

		data, err := readBoundedFile(localPath, api.MaxSingleFileBytes)
		if err != nil {
			return nil, usageError(fmt.Errorf("read --file %q (%s): %w", virtualName, localPath, err))
		}
		if !utf8.Valid(data) {
			return nil, usageError(fmt.Errorf("file %q must be valid UTF-8 text", virtualName))
		}
		if err := api.ValidateFileSize(virtualName, len(data)); err != nil {
			return nil, usageError(err)
		}
		out[virtualName] = string(data)
	}
	return out, nil
}

func collectFilesDir(filesDir string, overrides map[string]string, dest map[string]string) error {
	info, err := os.Stat(filesDir)
	if err != nil {
		return usageError(fmt.Errorf("stat --files-dir %q: %w", filesDir, err))
	}
	if !info.IsDir() {
		return usageError(fmt.Errorf("--files-dir %q is not a directory", filesDir))
	}

	walkErr := filepath.WalkDir(filesDir, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return usageError(fmt.Errorf("walk --files-dir %q: %w", path, err))
		}
		if path == filesDir {
			return nil
		}

		// Skip all symlinks (both files and directories, pointing inside or outside filesDir).
		if d.Type()&os.ModeSymlink != 0 {
			return nil
		}

		name := d.Name()
		// Skip hidden files and directories starting with '.'.
		if strings.HasPrefix(name, ".") {
			if d.IsDir() {
				return filepath.SkipDir
			}
			return nil
		}

		if d.IsDir() {
			return nil
		}
		if !d.Type().IsRegular() {
			return nil
		}

		rel, relErr := filepath.Rel(filesDir, path)
		if relErr != nil {
			return usageError(fmt.Errorf("resolve relative path for %q: %w", path, relErr))
		}
		virtualName := filepath.ToSlash(rel)

		// If explicitly overridden by --file, skip reading this entry.
		if _, overridden := overrides[virtualName]; overridden {
			return nil
		}

		if err := api.ValidateVirtualFilename(virtualName); err != nil {
			return usageError(fmt.Errorf("invalid file path %q in --files-dir: %w", virtualName, err))
		}

		// Fail fast if total file count would exceed the API limit.
		if len(dest)+len(overrides)+1 > api.MaxFilesCount {
			return usageError(fmt.Errorf("files must contain at most %d entries", api.MaxFilesCount))
		}

		data, readErr := readBoundedFile(path, api.MaxSingleFileBytes)
		if readErr != nil {
			return usageError(fmt.Errorf("read file %q in --files-dir: %w", virtualName, readErr))
		}
		if !utf8.Valid(data) {
			return usageError(fmt.Errorf("file %q in --files-dir must be valid UTF-8 text", virtualName))
		}
		if err := api.ValidateFileSize(virtualName, len(data)); err != nil {
			return usageError(err)
		}
		dest[virtualName] = string(data)
		return nil
	})
	return walkErr
}

func readBoundedFile(path string, maxBytes int) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if info.IsDir() {
		return nil, fmt.Errorf("%q is a directory, expected a file", path)
	}
	return io.ReadAll(io.LimitReader(f, int64(maxBytes)+1))
}
