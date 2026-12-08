package lifecycle

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/danexpo/tarmac/internal/types"
)

// DefaultStopTimeout is how long Stop waits after the graceful signal before
// force-killing a process-driver engine.
const DefaultStopTimeout = 10 * time.Second

func (m *Manager) stopTimeoutFor(recipeStopTimeoutS int) time.Duration {
	if recipeStopTimeoutS > 0 {
		return time.Duration(recipeStopTimeoutS) * time.Second
	}
	return m.stopTimeout()
}

// forceKillWait bounds the wait for the group to vanish after the forced kill.
const forceKillWait = 5 * time.Second

// ProcessOps inspects and signals the process groups the process driver
// starts. OSProcesses is the real implementation; a CmdRunner that also
// implements ProcessOps (FakeSystemd) is used instead, so fakes stay in-memory.
type ProcessOps interface {
	// Identity returns an opaque start-time signature of the live process
	// pid, so a recycled PID is not mistaken for the engine. It returns an
	// error when the process is gone (a zombie counts as gone).
	Identity(pid int) (string, error)
	// SignalGroup asks pid's process group to stop (force=false: SIGTERM /
	// CTRL_BREAK) or kills it (force=true: SIGKILL / TerminateProcess). A
	// group that no longer exists is not an error.
	SignalGroup(pid int, force bool) error
	// GroupAlive reports whether any process of pid's group is still running.
	GroupAlive(pid int) bool
}

// OSProcesses is the ProcessOps for the host OS.
type OSProcesses struct{}

var _ ProcessOps = OSProcesses{}

// ProcessLogName is the log/display name of a recipe's process-driver
// instance (the scope name without the ".scope" suffix).
func ProcessLogName(recipe string) string {
	return "tarmac-inst-" + sanitizeUnitPart(recipe)
}

func (m *Manager) procs() ProcessOps {
	if m.Procs != nil {
		return m.Procs
	}
	if p, ok := m.Runner.(ProcessOps); ok {
		return p
	}
	return OSProcesses{}
}

func (m *Manager) stopTimeout() time.Duration {
	if m.StopTimeout > 0 {
		return m.StopTimeout
	}
	return DefaultStopTimeout
}

// startProcess spawns the recipe command directly (no systemd) in its own
// process group and waits for it to become healthy.
func (m *Manager) startProcess(ctx context.Context, h Handle, r types.RecipeSpec, gpuIndices []int, client *http.Client, timeout time.Duration) (Handle, error) {
	cmd := r.Lifecycle.Command
	if len(cmd) == 0 {
		return Handle{}, fmt.Errorf("lifecycle: recipe %s: process driver needs a command", r.Name)
	}
	name := ProcessLogName(r.Name)
	env := engineEnv(r, gpuIndices)
	env[LogNameEnv] = name
	if r.Lifecycle.WorkingDir != "" {
		env[WorkingDirEnv] = r.Lifecycle.WorkingDir
	}
	ops := m.procs()
	attempts := 1 + max(r.Lifecycle.StartupRetries, 0)

	var lastErr error
	for attempt := 1; attempt <= attempts; attempt++ {
		if attempt > 1 {
			select {
			case <-ctx.Done():
				return Handle{}, ctx.Err()
			case <-time.After(m.retryDelay()):
			}
		}
		logOff := m.logOffset(name)
		pid, wait, err := m.Runner.StartBackground(cmd[0], cmd[1:], env)
		if err != nil {
			return Handle{}, fmt.Errorf("lifecycle: start %s: %w", name, err)
		}
		// Take the signature at once; an engine that already died has none,
		// and the health wait reports it.
		sig, _ := ops.Identity(pid)
		exited := make(chan exitResult, 1)
		go func() {
			code, err := wait() // also reaps the child, so it never lingers as a zombie
			exited <- exitResult{code, err}
		}()
		err = m.waitHealthy(ctx, h.HealthURL, client, timeout, exited)
		if err == nil {
			h.PID, h.PIDStart = pid, sig
			h.StartedAt = m.now()
			return h, nil
		}
		// Never leave a half-started engine holding the cards.
		stopCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), m.stopTimeout()+forceKillWait+time.Second)
		_ = m.stopProcessGroup(stopCtx, pid, sig)
		cancel()
		if snippet := m.logTail(name, logOff); snippet != "" {
			lastErr = fmt.Errorf("lifecycle: %s (pid %d) attempt %d/%d: %w (%s)", name, pid, attempt, attempts, err, snippet)
		} else {
			lastErr = fmt.Errorf("lifecycle: %s (pid %d) attempt %d/%d: %w", name, pid, attempt, attempts, err)
		}
		if !errors.Is(err, ErrEngineDied) {
			return Handle{}, lastErr
		}
	}
	return Handle{}, lastErr
}

// processRunning reports whether h's engine process is alive and is still the
// process that was started (same start-time signature).
func (m *Manager) processRunning(h Handle) bool {
	if h.PID <= 0 {
		return false
	}
	sig, err := m.procs().Identity(h.PID)
	if err != nil {
		return false
	}
	return h.PIDStart == "" || sig == h.PIDStart
}

// stopProcessGroup stops the process group led by pid: graceful signal, wait
// up to the stop timeout, then force-kill. If pid now belongs to an unrelated
// process (signature mismatch), nothing is signalled. If the leader is gone
// but its group lives on (orphaned children still holding the GPU), the group
// is still stopped: a PID is never reused while a process group with that ID
// exists, so the group can only be ours.
func (m *Manager) stopProcessGroup(ctx context.Context, pid int, sig string) error {
	return m.stopProcessGroupWithTimeout(ctx, pid, sig, m.stopTimeout())
}

func (m *Manager) stopProcessGroupWithTimeout(ctx context.Context, pid int, sig string, grace time.Duration) error {
	if pid <= 0 {
		return fmt.Errorf("lifecycle: stop: invalid pid %d", pid)
	}
	ops := m.procs()
	cur, err := ops.Identity(pid)
	if err == nil && sig != "" && cur != sig {
		return nil // PID reused: not our engine
	}
	if err != nil && !ops.GroupAlive(pid) {
		return nil // already gone
	}
	termErr := ops.SignalGroup(pid, false)

	poll := min(m.pollInterval(), 50*time.Millisecond)
	if m.waitGroupGone(ctx, ops, pid, grace, poll) {
		return nil
	}
	if err := ops.SignalGroup(pid, true); err != nil {
		return fmt.Errorf("lifecycle: kill process group %d: %w", pid, errors.Join(termErr, err))
	}
	killCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), forceKillWait)
	defer cancel()
	if m.waitGroupGone(killCtx, ops, pid, forceKillWait, poll) {
		return nil
	}
	return fmt.Errorf("lifecycle: process group %d still alive after kill", pid)
}

// waitGroupGone polls until pid's group has no live processes, the timeout
// passes or ctx ends. It reports whether the group is gone.
func (m *Manager) waitGroupGone(ctx context.Context, ops ProcessOps, pid int, timeout, poll time.Duration) bool {
	deadline := time.NewTimer(timeout)
	defer deadline.Stop()
	tick := time.NewTicker(poll)
	defer tick.Stop()
	for {
		if !ops.GroupAlive(pid) {
			return true
		}
		select {
		case <-ctx.Done():
			return !ops.GroupAlive(pid)
		case <-deadline.C:
			return !ops.GroupAlive(pid)
		case <-tick.C:
		}
	}
}

// parseProcStat extracts the state character and the starttime field (22,
// clock ticks after boot) from a Linux /proc/<pid>/stat line. The command
// name (field 2) may contain spaces and parentheses, so fields are counted
// from the last ')'.
func parseProcStat(line string) (state byte, start string, err error) {
	i := strings.LastIndexByte(line, ')')
	if i < 0 {
		return 0, "", fmt.Errorf("lifecycle: malformed stat %q", line)
	}
	f := strings.Fields(line[i+1:])
	// f[0] is field 3 (state); starttime is field 22 -> f[19].
	if len(f) < 20 || len(f[0]) != 1 {
		return 0, "", fmt.Errorf("lifecycle: short stat %q", line)
	}
	return f[0][0], f[19], nil
}

// parsePsStatStart parses `ps -o stat=,lstart= -p <pid>` output, e.g.
// "Ss   Thu Dec  4 10:00:00 2026", into the state and the start time text.
func parsePsStatStart(out string) (state, start string, err error) {
	out = strings.TrimSpace(out)
	state, rest, ok := strings.Cut(out, " ")
	start = strings.Join(strings.Fields(rest), " ")
	if !ok || state == "" || start == "" {
		return "", "", fmt.Errorf("lifecycle: unexpected ps output %q", out)
	}
	return state, start, nil
}
