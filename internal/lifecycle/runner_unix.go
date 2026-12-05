//go:build unix

package lifecycle

import (
	"os"
	"os/exec"
	"syscall"
)

// setBackgroundAttrs puts the child in its own process group (pgid == pid).
func setBackgroundAttrs(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
}

// exitCode returns the exit status, or 128+signal for a signalled process.
func exitCode(ps *os.ProcessState) int {
	if ps == nil {
		return -1
	}
	if ws, ok := ps.Sys().(syscall.WaitStatus); ok && ws.Signaled() {
		return 128 + int(ws.Signal())
	}
	return ps.ExitCode()
}
