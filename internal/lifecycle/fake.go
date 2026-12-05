package lifecycle

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"time"
)

// FakeProc scripts one process started under FakeSystemd.
type FakeProc struct {
	// ExitAfter > 0 makes the process exit on its own after that long with
	// ExitCode (an early ROCm crash, or a finished lease command). Zero runs
	// it until its unit is stopped (exit 143, SIGTERM).
	ExitAfter time.Duration
	ExitCode  int
}

// FakeCall records one command the fake received.
type FakeCall struct {
	Name string
	Args []string
	Env  map[string]string
}

// FakeSystemd is an in-memory CmdRunner that behaves like systemd-run
// --scope and systemctl closely enough for agent tests: scopes are active
// while their process runs, `systemctl stop` kills the process, exit 5 for
// units that are not loaded, is-active prints the state.
type FakeSystemd struct {
	// OnStart scripts the process for each systemd-run; attempt counts from 1
	// per unit. Nil runs every process until stopped.
	OnStart func(unit string, attempt int, cmd []string, env map[string]string) FakeProc
	// UnitStartExit sets the `systemctl start <unit>` exit code per unit.
	UnitStartExit map[string]int

	mu       sync.Mutex
	calls    []FakeCall
	active   map[string]bool
	procs    map[string]chan int // running scope process: send exit code to kill
	attempts map[string]int
	nextPID  int
}

var _ CmdRunner = (*FakeSystemd)(nil)

// NewFakeSystemd returns an empty fake.
func NewFakeSystemd() *FakeSystemd {
	return &FakeSystemd{active: map[string]bool{}, procs: map[string]chan int{}, attempts: map[string]int{}, nextPID: 4000}
}

// SetActive marks a unit running or not (e.g. a scope that survived an agent restart).
func (f *FakeSystemd) SetActive(unit string, active bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.active[unit] = active
}

// Active reports whether the fake considers unit running.
func (f *FakeSystemd) Active(unit string) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.active[unit]
}

// Attempts returns how many times systemd-run started unit.
func (f *FakeSystemd) Attempts(unit string) int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.attempts[unit]
}

// Calls returns a copy of every call so far.
func (f *FakeSystemd) Calls() []FakeCall {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]FakeCall(nil), f.calls...)
}

// CallsMatching returns the calls whose "name args..." contains substr.
func (f *FakeSystemd) CallsMatching(substr string) []FakeCall {
	var out []FakeCall
	for _, c := range f.Calls() {
		if strings.Contains(c.Name+" "+strings.Join(c.Args, " "), substr) {
			out = append(out, c)
		}
	}
	return out
}

func (f *FakeSystemd) record(name string, args []string, env map[string]string) {
	e := make(map[string]string, len(env))
	for k, v := range env {
		e[k] = v
	}
	f.calls = append(f.calls, FakeCall{Name: name, Args: append([]string(nil), args...), Env: e})
}

// Run implements CmdRunner for systemctl.
func (f *FakeSystemd) Run(ctx context.Context, name string, args []string, env map[string]string) ([]byte, []byte, int, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.record(name, args, env)
	a := args
	if len(a) > 0 && a[0] == "--user" {
		a = a[1:]
	}
	if len(a) < 2 {
		return nil, []byte("fake: unsupported"), 1, nil
	}
	verb, unit := a[0], a[1]
	switch verb {
	case "is-active":
		if f.active[unit] {
			return []byte("active\n"), nil, 0, nil
		}
		return []byte("inactive\n"), nil, 3, nil
	case "stop":
		if !f.active[unit] {
			return nil, []byte("Failed to stop " + unit + ": Unit " + unit + " not loaded.\n"), 5, nil
		}
		f.active[unit] = false
		if kill, ok := f.procs[unit]; ok {
			delete(f.procs, unit)
			kill <- 143
		}
		return nil, nil, 0, nil
	case "start":
		if code := f.UnitStartExit[unit]; code != 0 {
			return nil, []byte("Job for " + unit + " failed.\n"), code, nil
		}
		f.active[unit] = true
		return nil, nil, 0, nil
	}
	return nil, nil, 0, nil
}

// StartBackground implements CmdRunner for systemd-run --scope.
func (f *FakeSystemd) StartBackground(name string, args []string, env map[string]string) (int, func() (int, error), error) {
	f.mu.Lock()
	f.record(name, args, env)
	unit := ""
	var cmd []string
	for i, a := range args {
		if u, ok := strings.CutPrefix(a, "--unit="); ok {
			unit = u
		}
		if a == "--" {
			cmd = append([]string(nil), args[i+1:]...)
			break
		}
	}
	if unit == "" {
		f.mu.Unlock()
		return 0, nil, fmt.Errorf("fake: systemd-run without --unit")
	}
	if f.active[unit] {
		f.mu.Unlock()
		return 0, nil, fmt.Errorf("fake: unit %s already exists", unit)
	}
	f.attempts[unit]++
	attempt := f.attempts[unit]
	f.active[unit] = true
	kill := make(chan int, 1)
	f.procs[unit] = kill
	f.nextPID++
	pid := f.nextPID
	onStart := f.OnStart
	f.mu.Unlock()

	var proc FakeProc
	if onStart != nil {
		proc = onStart(unit, attempt, cmd, env)
	}
	done := make(chan int, 1)
	go func() {
		var code int
		if proc.ExitAfter > 0 {
			select {
			case code = <-kill:
			case <-time.After(proc.ExitAfter):
				code = proc.ExitCode
			}
		} else {
			code = <-kill
		}
		f.mu.Lock()
		if f.procs[unit] == kill {
			delete(f.procs, unit)
			f.active[unit] = false // --collect: the empty scope goes away
		}
		f.mu.Unlock()
		done <- code
	}()
	var once sync.Once
	var code int
	return pid, func() (int, error) {
		once.Do(func() { code = <-done })
		return code, nil
	}, nil
}
