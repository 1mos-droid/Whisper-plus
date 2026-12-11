//go:build linux

package engine

import (
	"os/exec"
	"syscall"
)

// The worker gets its own process group (so cancelling also stops the ffmpeg
// it started) and is killed by the kernel if this Go process dies, so a
// restarted server never leaves an orphaned engine using the CPU.
func setProcAttrs(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true, Pdeathsig: syscall.SIGKILL}
}

func killTree(cmd *exec.Cmd) {
	_ = syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
	_ = cmd.Process.Kill()
}
