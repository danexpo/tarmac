//go:build !darwin

package hwprobe

import (
	"context"
	"fmt"
	"runtime"

	"github.com/danexpo/tarmac/internal/types"
)

// ProbeAppleGPU reports the Apple Silicon GPU on macOS; elsewhere it returns
// ErrVendorAbsent.
func ProbeAppleGPU(ctx context.Context, cfg ProbeConfig) ([]types.GPUState, error) {
	return nil, fmt.Errorf("%w: no Apple GPU on %s", ErrVendorAbsent, runtime.GOOS)
}
