//go:build windows

package lifecycle

import (
	"fmt"
	"os"
	"os/exec"
	"strconv"
	"syscall"
)

const (
	processQueryLimitedInformation = 0x1000
	stillActive                    = 259
	ctrlBreakEvent                 = 1
)

var procGenerateConsoleCtrlEvent = syscall.NewLazyDLL("kernel32.dll").NewProc("GenerateConsoleCtrlEvent")

// Identity implements ProcessOps using the process creation time.
func (OSProcesses) Identity(pid int) (string, error) {
	if pid <= 0 {
		return "", fmt.Errorf("lifecycle: invalid pid %d", pid)
	}
	h, err := syscall.OpenProcess(processQueryLimitedInformation, false, uint32(pid))
	if err != nil {
		return "", os.ErrProcessDone
	}
	defer syscall.CloseHandle(h)
	var code uint32
	if err := syscall.GetExitCodeProcess(h, &code); err != nil {
		return "", err
	}
	if code != stillActive {
		return "", os.ErrProcessDone
	}
	var created, exited, kernel, user syscall.Filetime
	if err := syscall.GetProcessTimes(h, &created, &exited, &kernel, &user); err != nil {
		return "", err
	}
	return "win:" + strconv.FormatInt(created.Nanoseconds(), 10), nil
}

// SignalGroup implements ProcessOps. Graceful: CTRL_BREAK to the console
// process group (the child was started with CREATE_NEW_PROCESS_GROUP) plus
// `taskkill /T`. Forced: `taskkill /T /F` for the whole tree, falling back to
// Process.Kill on the leader.
func (o OSProcesses) SignalGroup(pid int, force bool) error {
	if pid <= 0 {
		return fmt.Errorf("lifecycle: invalid pid %d", pid)
	}
	if _, err := o.Identity(pid); err != nil {
		return nil // already gone
	}
	ps := strconv.Itoa(pid)
	if !force {
		_, _, _ = procGenerateConsoleCtrlEvent.Call(ctrlBreakEvent, uintptr(pid))
		_ = exec.Command("taskkill", "/T", "/PID", ps).Run()
		return nil
	}
	if err := exec.Command("taskkill", "/T", "/F", "/PID", ps).Run(); err == nil {
		return nil
	}
	p, err := os.FindProcess(pid)
	if err != nil {
		return nil
	}
	if err := p.Kill(); err != nil && err != os.ErrProcessDone {
		if _, ierr := o.Identity(pid); ierr != nil {
			return nil
		}
		return err
	}
	return nil
}

// GroupAlive implements ProcessOps. Windows has no process-group query, so
// the leader stands for the group; the forced kill takes the whole tree.
func (o OSProcesses) GroupAlive(pid int) bool {
	_, err := o.Identity(pid)
	return err == nil
}
