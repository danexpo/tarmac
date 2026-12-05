//go:build unix

package lifecycle

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"syscall"
)

// Identity implements ProcessOps. On Linux it reads the starttime from
// /proc/<pid>/stat; elsewhere (macOS, BSD) it asks ps for the start time.
func (OSProcesses) Identity(pid int) (string, error) {
	if pid <= 0 {
		return "", fmt.Errorf("lifecycle: invalid pid %d", pid)
	}
	if err := syscall.Kill(pid, 0); errors.Is(err, syscall.ESRCH) {
		return "", os.ErrProcessDone
	}
	raw, err := os.ReadFile("/proc/" + strconv.Itoa(pid) + "/stat")
	if err == nil {
		state, start, err := parseProcStat(string(raw))
		if err != nil {
			return "", err
		}
		if state == 'Z' || state == 'X' || state == 'x' {
			return "", os.ErrProcessDone
		}
		return "proc:" + start, nil
	}
	if errors.Is(err, fs.ErrNotExist) {
		if _, serr := os.Stat("/proc/self/stat"); serr == nil {
			return "", os.ErrProcessDone // procfs is mounted; the pid is gone
		}
	}
	out, err := exec.Command("ps", "-o", "stat=,lstart=", "-p", strconv.Itoa(pid)).Output()
	if err != nil {
		return "", os.ErrProcessDone // ps exits 1 when the pid is not found
	}
	state, start, err := parsePsStatStart(string(out))
	if err != nil {
		return "", err
	}
	if strings.HasPrefix(state, "Z") {
		return "", os.ErrProcessDone
	}
	return "ps:" + start, nil
}

// SignalGroup implements ProcessOps: SIGTERM (or SIGKILL) to the group -pid.
func (OSProcesses) SignalGroup(pid int, force bool) error {
	if pid <= 0 {
		return fmt.Errorf("lifecycle: invalid pid %d", pid)
	}
	sig := syscall.SIGTERM
	if force {
		sig = syscall.SIGKILL
	}
	if err := syscall.Kill(-pid, sig); err != nil && !errors.Is(err, syscall.ESRCH) {
		return err
	}
	return nil
}

// GroupAlive implements ProcessOps. A zombie leader still counts until it is
// reaped, which the runner's wait goroutine (or init, after an agent
// restart) does promptly.
func (OSProcesses) GroupAlive(pid int) bool {
	if pid <= 0 {
		return false
	}
	err := syscall.Kill(-pid, 0)
	return err == nil || errors.Is(err, syscall.EPERM)
}
