// Command qwen-asr-bridge runs the HTTP/WebSocket bridge server connecting
// whisrs clients to Alibaba Qwen / DashScope ASR services.
package main

import (
	"context"
	"errors"
	"flag"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"

	"qwen-asr-bridge/internal/aliyun"
	"qwen-asr-bridge/internal/config"
	"qwen-asr-bridge/internal/dictation"
	"qwen-asr-bridge/internal/whisrs"
)

func main() {
	cfgPath := flag.String("config", os.Getenv("CONFIG_PATH"), "path to TOML configuration file")
	flag.Parse()

	cfg, err := config.Load(*cfgPath)
	if err != nil {
		slog.New(slog.NewJSONHandler(os.Stderr, nil)).Error("failed to load config", "error", err)
		os.Exit(1)
	}

	logger := slog.New(slog.NewJSONHandler(os.Stdout, &slog.HandlerOptions{
		Level: parseLogLevel(cfg.Logging.Level),
	}))
	slog.SetDefault(logger)

	aliyunClient, err := aliyun.NewClient(cfg, logger)
	if err != nil {
		logger.Error("failed to initialize upstream client", "error", err)
		os.Exit(1)
	}

	runner := dictation.NewRunner(aliyunClient, cfg)
	handler := whisrs.NewHandler(cfg, runner, aliyunClient, logger)

	srv := &http.Server{
		Addr:    cfg.Server.ListenAddr,
		Handler: handler,
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	errCh := make(chan error, 1)
	go func() {
		logger.Info("server starting", "addr", cfg.Server.ListenAddr)
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- err
		}
		close(errCh)
	}()

	select {
	case err := <-errCh:
		_ = aliyunClient.Close()
		if err != nil {
			logger.Error("server exited with error", "error", err)
			os.Exit(1)
		}
	case <-ctx.Done():
		logger.Info("shutting down server")
		shutdownCtx, cancel := context.WithTimeout(context.Background(), cfg.Server.ShutdownTimeout)
		defer cancel()
		if err := srv.Shutdown(shutdownCtx); err != nil {
			logger.Error("graceful shutdown failed", "error", err)
		}
		if err := aliyunClient.Close(); err != nil {
			logger.Error("upstream client close failed", "error", err)
		}
		logger.Info("server stopped")
	}
}

func parseLogLevel(level string) slog.Level {
	switch strings.ToLower(strings.TrimSpace(level)) {
	case "debug":
		return slog.LevelDebug
	case "warn", "warning":
		return slog.LevelWarn
	case "error":
		return slog.LevelError
	default:
		return slog.LevelInfo
	}
}
