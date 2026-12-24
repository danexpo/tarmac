//go:build windows

package main

import (
	"errors"
	"time"
)

var errSyncLocked = errors.New("another tarmac sync-client process holds the lock")

func acquireSyncLock(_ string, _ time.Duration) (func(), error) {
	return func() {}, nil
}
