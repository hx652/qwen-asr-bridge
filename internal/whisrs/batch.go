package whisrs

import (
	"context"
	"errors"
	"io"
	"net/http"
	"strings"

	"qwen-asr-bridge/internal/asr"
)

const multipartOverheadBytes int64 = 1 << 20 // 1 MiB for multipart headers/fields

type batchSuccessResponse struct {
	Text string `json:"text"`
}

type batchErrorResponse struct {
	Error batchErrorDetail `json:"error"`
}

type batchErrorDetail struct {
	Message string `json:"message"`
}

func (h *Handler) handleBatch(w http.ResponseWriter, r *http.Request) {
	maxAudio := h.cfg.Batch.MaxAudioBytes
	r.Body = http.MaxBytesReader(w, r.Body, maxAudio+multipartOverheadBytes)

	// Input validation: parse bounded multipart form and required fields.
	if err := r.ParseMultipartForm(32 << 20); err != nil {
		var maxBytesErr *http.MaxBytesError
		if errors.As(err, &maxBytesErr) {
			writeBatchError(w, http.StatusRequestEntityTooLarge, "audio payload too large")
			return
		}
		writeBatchError(w, http.StatusBadRequest, "invalid multipart form")
		return
	}
	if r.MultipartForm != nil {
		defer func() { _ = r.MultipartForm.RemoveAll() }()
	}

	model := strings.TrimSpace(r.FormValue("model"))
	if model == "" {
		writeBatchError(w, http.StatusBadRequest, "missing required field: model")
		return
	}

	file, header, err := r.FormFile("file")
	if err != nil {
		writeBatchError(w, http.StatusBadRequest, "missing required field: file")
		return
	}
	defer file.Close()

	audio, err := io.ReadAll(io.LimitReader(file, maxAudio+1))
	if err != nil {
		var maxBytesErr *http.MaxBytesError
		if errors.As(err, &maxBytesErr) {
			writeBatchError(w, http.StatusRequestEntityTooLarge, "audio payload too large")
			return
		}
		writeBatchError(w, http.StatusBadRequest, "failed to read audio file")
		return
	}
	if int64(len(audio)) > maxAudio {
		writeBatchError(w, http.StatusRequestEntityTooLarge, "audio exceeds maximum allowed size")
		return
	}

	req := asr.BatchRequest{
		Model:    model,
		Audio:    audio,
		Language: strings.TrimSpace(r.FormValue("language")),
		Hotwords: strings.TrimSpace(r.FormValue("hotwords")),
	}
	if header != nil {
		req.Filename = header.Filename
		req.ContentType = header.Header.Get("Content-Type")
	}

	res, err := h.batch.Transcribe(r.Context(), req)
	if err != nil {
		status := mapBatchErrorStatus(err)
		writeBatchError(w, status, err.Error())
		return
	}

	writeJSON(w, http.StatusOK, batchSuccessResponse{Text: res.Text})
}

func mapBatchErrorStatus(err error) int {
	switch {
	case errors.Is(err, asr.ErrUnknownModel),
		errors.Is(err, asr.ErrEntryMismatch),
		errors.Is(err, asr.ErrInvalidConfig):
		return http.StatusBadRequest
	case errors.Is(err, asr.ErrUpstreamRateLimit):
		return http.StatusTooManyRequests
	case errors.Is(err, asr.ErrUpstreamUnavailable):
		return http.StatusServiceUnavailable
	case errors.Is(err, context.DeadlineExceeded):
		return http.StatusGatewayTimeout
	case errors.Is(err, asr.ErrUpstreamAuth),
		errors.Is(err, asr.ErrUpstreamProtocol):
		return http.StatusBadGateway
	default:
		return http.StatusBadGateway
	}
}

func writeBatchError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, batchErrorResponse{
		Error: batchErrorDetail{Message: msg},
	})
}
