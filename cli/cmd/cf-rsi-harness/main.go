package main

import (
	"context"
	"os"
	"os/signal"
	"syscall"

	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/api"
	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/cli"
	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/tui"
)

func main() {
	os.Exit(run())
}

func run() int {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	deps := cli.Dependencies{
		Stdin:  os.Stdin,
		Stdout: os.Stdout,
		Stderr: os.Stderr,
		LaunchTUI: func(ctx context.Context, client *api.Client, opts cli.TUILaunchOptions) error {
			return tui.Run(ctx, client, tui.Options{
				Domain:         opts.Domain,
				InitialRunID:   opts.InitialRunID,
				PollInterval:   opts.PollInterval,
				RequestTimeout: opts.RequestTimeout,
			})
		},
	}

	return cli.Execute(ctx, os.Args[1:], deps)
}
