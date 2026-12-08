package lifecycle

import (
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
)

// LogNameEnv, when present in a StartBackground env, names the log file for a
// command that has no --unit= argument (the process driver). ExecRunner strips
// it from the child's environment.
const LogNameEnv = "TARMAC_LOG_NAME"

// WorkingDirEnv, when present in a StartBackground env, sets cmd.Dir for the
// spawned child (used by the process driver). ExecRunner strips it from the
// child's environment.
const WorkingDirEnv = "TARMAC_WORKING_DIR"

// CmdRunner runs the systemd tools. env holds extra variables layered over the
// runner's own environment. Run reports a non-zero exit through exitCode, and
// sets err only when the command could not run at all. StartBackground starts
// a process that must outlive the caller's request context; waitFn blocks until
// it exits and returns its exit code (128+signal when killed by a signal).
type CmdRunner interface {
	Run(ctx context.Context, name string, args []string, env map[string]string) (stdout, stderr []byte, exitCode int, err error)
	StartBackground(name string, args []string, env map[string]string) (pid int, waitFn func() (int, error), err error)
}

// ExecRunner is the os/exec CmdRunner.
type ExecRunner struct {
	// LogDir, when set, receives each background process's stdout+stderr in
	// <LogDir>/<name>.log, where name is the --unit= argument, else the
	// LogNameEnv value, else the command's base name. Otherwise the
	// process inherits the agent's stdout/stderr. Files, not pipes, so engines
	// keep running when the agent restarts.
	LogDir string
}

var _ CmdRunner = ExecRunner{}

func mergeEnv(extra map[string]string) []string {
	env := os.Environ()
	for k, v := range extra {
		if k == LogNameEnv || k == WorkingDirEnv {
			continue
		}
		env = append(env, k+"="+v)
	}
	return env
}

// logBaseName picks the log file name for a background command.
func logBaseName(name string, args []string, env map[string]string) string {
	for _, a := range args {
		if u, ok := strings.CutPrefix(a, "--unit="); ok && u != "" {
			return sanitizeUnitPart(u)
		}
	}
	if n := env[LogNameEnv]; n != "" {
		return sanitizeUnitPart(n)
	}
	// Both separators, so a Windows path names its log the same on any OS.
	base := name[strings.LastIndexAny(name, `/\`)+1:]
	return sanitizeUnitPart(strings.TrimSuffix(base, ".exe"))
}

// Run implements CmdRunner.
func (ExecRunner) Run(ctx context.Context, name string, args []string, env map[string]string) ([]byte, []byte, int, error) {
	var stdout, stderr bytes.Buffer
	cmd := exec.CommandContext(ctx, name, args...)
	cmd.Env = mergeEnv(env)
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	err := cmd.Run()
	var ee *exec.ExitError
	if errors.As(err, &ee) {
		return stdout.Bytes(), stderr.Bytes(), exitCode(ee.ProcessState), nil
	}
	if err != nil {
		return stdout.Bytes(), stderr.Bytes(), -1, err
	}
	return stdout.Bytes(), stderr.Bytes(), 0, nil
}

// StartBackground implements CmdRunner. The child gets its own process group
// (a new console process group on Windows) so a Ctrl-C or SIGTERM aimed at the
// agent does not reach it, and so Stop can signal the whole group.
func (r ExecRunner) StartBackground(name string, args []string, env map[string]string) (int, func() (int, error), error) {
	cmd := exec.Command(name, args...)
	if wd := env[WorkingDirEnv]; wd != "" {
		cmd.Dir = wd
	}
	cmd.Env = mergeEnv(env)
	setBackgroundAttrs(cmd)
	var logFile *os.File
	if r.LogDir != "" {
		if err := os.MkdirAll(r.LogDir, 0o700); err != nil {
			return 0, nil, err
		}
		base := logBaseName(name, args, env)
		f, err := os.OpenFile(filepath.Join(r.LogDir, base+".log"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
		if err != nil {
			return 0, nil, err
		}
		logFile = f
		cmd.Stdout, cmd.Stderr = f, f
	} else {
		cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
	}
	err := cmd.Start()
	if logFile != nil {
		logFile.Close() // the child holds its own descriptor
	}
	if err != nil {
		return 0, nil, err
	}
	var once sync.Once
	var code int
	var werr error
	wait := func() (int, error) {
		once.Do(func() {
			err := cmd.Wait()
			var ee *exec.ExitError
			switch {
			case err == nil:
				code = 0
			case errors.As(err, &ee):
				code = exitCode(ee.ProcessState)
			default:
				code, werr = -1, err
			}
		})
		return code, werr
	}
	return cmd.Process.Pid, wait, nil
}

// LogOffset returns the current byte size of <LogDir>/<logName>.log (or 0 if
// logging is disabled or the file does not exist yet).
func (r ExecRunner) LogOffset(logName string) int64 {
	if r.LogDir == "" || logName == "" {
		return 0
	}
	info, err := os.Stat(filepath.Join(r.LogDir, sanitizeUnitPart(logName)+".log"))
	if err != nil {
		return 0
	}
	return info.Size()
}

// LogTail reads the last non-empty lines written to <LogDir>/<logName>.log
// after offset, formatted as a concise single-line snippet for startup error
// diagnostics.
func (r ExecRunner) LogTail(logName string, offset int64, maxBytes int) string {
	if r.LogDir == "" || logName == "" {
		return ""
	}
	if maxBytes <= 0 {
		maxBytes = 4096
	}
	f, err := os.Open(filepath.Join(r.LogDir, sanitizeUnitPart(logName)+".log"))
	if err != nil {
		return ""
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil || info.Size() <= offset {
		return ""
	}
	start := offset
	if info.Size()-start > int64(maxBytes) {
		start = info.Size() - int64(maxBytes)
	}
	if _, err := f.Seek(start, io.SeekStart); err != nil {
		return ""
	}
	raw, err := io.ReadAll(io.LimitReader(f, int64(maxBytes)))
	if err != nil {
		return ""
	}
	return summarizeLogSnippet(string(raw), 3, 300)
}

func summarizeLogSnippet(raw string, maxLines, maxChars int) string {
	var lines []string
	for _, ln := range strings.Split(strings.ReplaceAll(raw, "\r\n", "\n"), "\n") {
		ln = strings.TrimSpace(ln)
		if ln != "" {
			lines = append(lines, ln)
		}
	}
	if len(lines) == 0 {
		return ""
	}
	if len(lines) > maxLines {
		lines = lines[len(lines)-maxLines:]
	}
	out := strings.Join(lines, " | ")
	if len(out) > maxChars {
		out = out[len(out)-maxChars:]
	}
	return out
}
