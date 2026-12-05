package lifecycle

import (
	"bytes"
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
)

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
	// <LogDir>/<unit>.log (unit taken from a --unit= argument). Otherwise the
	// process inherits the agent's stdout/stderr. Files, not pipes, so engines
	// keep running when the agent restarts.
	LogDir string
}

var _ CmdRunner = ExecRunner{}

func mergeEnv(extra map[string]string) []string {
	env := os.Environ()
	for k, v := range extra {
		env = append(env, k+"="+v)
	}
	return env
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
// so a Ctrl-C or SIGTERM aimed at the agent does not reach it.
func (r ExecRunner) StartBackground(name string, args []string, env map[string]string) (int, func() (int, error), error) {
	cmd := exec.Command(name, args...)
	cmd.Env = mergeEnv(env)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	var logFile *os.File
	if r.LogDir != "" {
		if err := os.MkdirAll(r.LogDir, 0o700); err != nil {
			return 0, nil, err
		}
		base := filepath.Base(name)
		for _, a := range args {
			if u, ok := strings.CutPrefix(a, "--unit="); ok {
				base = u
				break
			}
		}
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

func exitCode(ps *os.ProcessState) int {
	if ps == nil {
		return -1
	}
	if ws, ok := ps.Sys().(syscall.WaitStatus); ok && ws.Signaled() {
		return 128 + int(ws.Signal())
	}
	return ps.ExitCode()
}
