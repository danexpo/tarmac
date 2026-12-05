//go:build windows

package lifecycle

import (
	"os"
	"os/exec"
	"syscall"
)

// setBackgroundAttrs starts the child in a new console process group, so a
// Ctrl-C aimed at the agent does not reach it and CTRL_BREAK can target it.
func setBackgroundAttrs(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{CreationFlags: syscall.CREATE_NEW_PROCESS_GROUP}
}

// exitCode returns the process exit code (Windows has no signals).
func exitCode(ps *os.ProcessState) int {
	if ps == nil {
		return -1
	}
	return ps.ExitCode()
}
