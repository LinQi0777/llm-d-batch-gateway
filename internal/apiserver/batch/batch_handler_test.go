/*
Copyright 2026 The llm-d Authors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

// The file contains unit tests for batch handler.
package batch

import (
	"bytes"
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/go-logr/logr/funcr"
	"github.com/google/uuid"

	"github.com/llm-d/llm-d-batch-gateway/internal/apiserver/common"
	dbapi "github.com/llm-d/llm-d-batch-gateway/internal/database/api"
	mockapi "github.com/llm-d/llm-d-batch-gateway/internal/database/mock"
	fsapi "github.com/llm-d/llm-d-batch-gateway/internal/files_store/api"
	fsclient "github.com/llm-d/llm-d-batch-gateway/internal/files_store/fs"
	mockfiles "github.com/llm-d/llm-d-batch-gateway/internal/files_store/mock"
	"github.com/llm-d/llm-d-batch-gateway/internal/shared/converter"
	"github.com/llm-d/llm-d-batch-gateway/internal/shared/openai"
	batch_types "github.com/llm-d/llm-d-batch-gateway/internal/shared/types"
	"github.com/llm-d/llm-d-batch-gateway/internal/util/clientset"
	ucom "github.com/llm-d/llm-d-batch-gateway/internal/util/com"
	"github.com/llm-d/llm-d-batch-gateway/internal/util/ptr"
)

// failingEventClient wraps MockBatchEventChannelClient but returns an error on ECProducerSendEvents.
type failingEventClient struct {
	*mockapi.MockBatchEventChannelClient
	sendErr error
}

func (f *failingEventClient) ECProducerSendEvents(_ context.Context, _ []dbapi.BatchEvent) ([]string, error) {
	return nil, f.sendErr
}

func setupTestHandler() *BatchAPIHandler {
	return setupTestHandlerWithConfig(&common.ServerConfig{})
}

func setupTestHandlerWithConfig(config *common.ServerConfig) *BatchAPIHandler {
	clients := &clientset.Clientset{
		Inference: nil,
		File:      nil,
		BatchDB: mockapi.NewMockDBClient[dbapi.BatchItem, dbapi.BatchQuery](
			func(b *dbapi.BatchItem) string { return b.ID },
			func(q *dbapi.BatchQuery) *dbapi.BaseQuery { return &q.BaseQuery },
		),
		FileDB: mockapi.NewMockDBClient[dbapi.FileItem, dbapi.FileQuery](
			func(f *dbapi.FileItem) string { return f.ID },
			func(q *dbapi.FileQuery) *dbapi.BaseQuery { return &q.BaseQuery },
		),
		Queue: mockapi.NewMockBatchPriorityQueueClient(),
		Event: mockapi.NewMockBatchEventChannelClient(),
	}
	handler, err := NewBatchAPIHandler(config, clients)
	if err != nil {
		panic(fmt.Sprintf("NewBatchAPIHandler() with valid test config: %v", err))
	}
	return handler
}

func TestNewBatchAPIHandler_InvalidExtraEndpoint(t *testing.T) {
	config := &common.ServerConfig{
		BatchAPI: common.BatchAPIConfig{ExtraEndpoints: []string{"/v1/classify?mode=test"}},
	}
	handler, err := NewBatchAPIHandler(config, &clientset.Clientset{})
	if err == nil {
		t.Fatal("NewBatchAPIHandler() expected error for invalid extra endpoint")
	}
	if handler != nil {
		t.Fatal("NewBatchAPIHandler() returned a handler with invalid configuration")
	}
	if !strings.Contains(err.Error(), "extra endpoints") {
		t.Fatalf("NewBatchAPIHandler() error = %q, want extra endpoints context", err)
	}
}

func TestBatchHandler(t *testing.T) {
	t.Run("CreateBatch", func(t *testing.T) {
		t.Run("Success", func(t *testing.T) {
			successCases := []struct {
				name               string
				fileID             string
				outputExpiresAfter *openai.OutputExpiresAfter
				wantTags           map[string]string
			}{
				{
					name:   "Basic",
					fileID: "file-abc123",
				},
				{
					name:   "WithExpires",
					fileID: "file-with-expiry",
					outputExpiresAfter: &openai.OutputExpiresAfter{
						Seconds: 86400,
						Anchor:  "created_at",
					},
					wantTags: map[string]string{
						batch_types.TagOutputExpiresAfterSeconds: "86400",
						batch_types.TagOutputExpiresAfterAnchor:  "created_at",
					},
				},
			}
			for _, tc := range successCases {
				t.Run(tc.name, func(t *testing.T) {
					handler := setupTestHandler()
					ctx := context.Background()

					if err := handler.clients.FileDB.DBStore(ctx, &dbapi.FileItem{
						BaseIndexes: dbapi.BaseIndexes{ID: tc.fileID, TenantID: common.DefaultTenantID},
						Purpose:     string(openai.FileObjectPurposeBatch),
					}); err != nil {
						t.Fatalf("Failed to store file: %v", err)
					}

					reqBody := openai.CreateBatchRequest{
						InputFileID:        tc.fileID,
						Endpoint:           openai.EndpointChatCompletions,
						CompletionWindow:   "24h",
						OutputExpiresAfter: tc.outputExpiresAfter,
					}
					body, err := json.Marshal(reqBody)
					if err != nil {
						t.Fatalf("Failed to marshal request body: %v", err)
					}
					req := httptest.NewRequest(http.MethodPost, "/v1/batches", bytes.NewReader(body))
					req.Header.Set("Content-Type", "application/json")
					rr := httptest.NewRecorder()
					handler.CreateBatch(rr, req)

					if status := rr.Code; status != http.StatusOK {
						t.Fatalf("Handler returned wrong status code: got %v want %v", status, http.StatusOK)
					}
					t.Logf("Response Body: %s", rr.Body.String())

					var batch openai.Batch
					if err := json.NewDecoder(rr.Body).Decode(&batch); err != nil {
						t.Fatalf("Failed to decode response body: %v", err)
					}

					if batch.ID == "" {
						t.Error("Expected batch ID to be generated")
					}
					if batch.Object != "batch" {
						t.Errorf("Expected object to be 'batch', got %v", batch.Object)
					}
					if batch.Endpoint != openai.EndpointChatCompletions {
						t.Errorf("Expected endpoint to be '%s', got %v", openai.EndpointChatCompletions, batch.Endpoint)
					}
					if batch.InputFileID != tc.fileID {
						t.Errorf("Expected input_file_id to be %q, got %v", tc.fileID, batch.InputFileID)
					}
					if batch.CompletionWindow != "24h" {
						t.Errorf("Expected completion_window to be '24h', got %v", batch.CompletionWindow)
					}
					if batch.Status != openai.BatchStatusValidating {
						t.Errorf("Expected status to be '%s', got %v", openai.BatchStatusValidating, batch.Status)
					}
					if batch.RequestCounts.Total != 0 {
						t.Errorf("Expected request_counts.total to be 0, got %v", batch.RequestCounts.Total)
					}

					if len(tc.wantTags) > 0 {
						query := &dbapi.BatchQuery{
							BaseQuery: dbapi.BaseQuery{
								IDs:      []string{batch.ID},
								TenantID: common.DefaultTenantID,
							},
						}
						items, _, _, err := handler.clients.BatchDB.DBGet(ctx, query, true, 0, 1)
						if err != nil {
							t.Fatalf("Failed to retrieve batch from database: %v", err)
						}
						if len(items) == 0 {
							t.Fatal("Batch not found in database")
						}
						for k, want := range tc.wantTags {
							if got := items[0].Tags[k]; got != want {
								t.Errorf("Expected tag %q to be %q, got %q", k, want, got)
							}
						}
					}
				})
			}
		})

		t.Run("ConfiguredEndpoint", func(t *testing.T) {
			handler := setupTestHandlerWithConfig(&common.ServerConfig{
				BatchAPI: common.BatchAPIConfig{ExtraEndpoints: []string{"/v1/classify"}},
			})
			const fileID = "file-classify"
			if err := handler.clients.FileDB.DBStore(context.Background(), &dbapi.FileItem{
				BaseIndexes: dbapi.BaseIndexes{ID: fileID, TenantID: common.DefaultTenantID},
				Purpose:     string(openai.FileObjectPurposeBatch),
			}); err != nil {
				t.Fatalf("failed to store file: %v", err)
			}

			req := httptest.NewRequest(http.MethodPost, "/v1/batches", strings.NewReader(
				`{"input_file_id":"file-classify","endpoint":"/v1/classify","completion_window":"24h"}`,
			))
			rr := httptest.NewRecorder()
			handler.CreateBatch(rr, req)

			if rr.Code != http.StatusOK {
				t.Fatalf("CreateBatch() status = %d, want %d; body: %s", rr.Code, http.StatusOK, rr.Body.String())
			}
			var batch openai.Batch
			if err := json.NewDecoder(rr.Body).Decode(&batch); err != nil {
				t.Fatalf("failed to decode response: %v", err)
			}
			if batch.Endpoint != "/v1/classify" {
				t.Errorf("Endpoint = %q, want /v1/classify", batch.Endpoint)
			}
		})

		t.Run("Negative", func(t *testing.T) {
			negativeCases := []struct {
				name        string
				fileID      string // if non-empty, pre-store this file before the request
				filePurpose string // purpose to set on the pre-stored file (default: "batch")
				reqBody     string // raw JSON request body
				wantMsg     string // if non-empty, verify error message
			}{
				{
					name:    "InvalidEndpoint",
					fileID:  "file-invalid-endpoint",
					reqBody: `{"input_file_id":"file-invalid-endpoint","endpoint":"/v1/invalid","completion_window":"24h"}`,
				},
				{
					name:    "MissingCompletionWindow",
					reqBody: `{"input_file_id":"file-abc123","endpoint":"/v1/chat/completions"}`,
				},
				{
					name:    "InvalidCompletionWindow",
					fileID:  "file-invalid-cw",
					reqBody: `{"input_file_id":"file-invalid-cw","endpoint":"/v1/chat/completions","completion_window":"abc"}`,
				},
				{
					name:    "NegativeCompletionWindow",
					reqBody: `{"input_file_id":"file-abc123","endpoint":"/v1/chat/completions","completion_window":"-24h"}`,
					wantMsg: "completion_window must be a positive duration (e.g., 24h)",
				},
				{
					name:    "ZeroCompletionWindow",
					reqBody: `{"input_file_id":"file-abc123","endpoint":"/v1/chat/completions","completion_window":"0s"}`,
					wantMsg: "completion_window must be a positive duration (e.g., 24h)",
				},
				{
					name:    "MissingEndpoint",
					reqBody: `{"input_file_id":"file-abc123","completion_window":"24h"}`,
				},
				{
					name:    "UnknownField",
					reqBody: `{"input_file_id":"file-abc123","endpoint":"/v1/chat/completions","completion_window":"24h","invalid_field":"some_value"}`,
					wantMsg: `json: unknown field "invalid_field"`,
				},
				{
					name:    "FileNotFound",
					reqBody: `{"input_file_id":"file-nonexistent","endpoint":"/v1/chat/completions","completion_window":"24h"}`,
					wantMsg: "Input file with ID 'file-nonexistent' not found",
				},
				{
					name:        "WrongFilePurpose",
					fileID:      "file-wrong-purpose",
					filePurpose: "fine-tune",
					reqBody:     `{"input_file_id":"file-wrong-purpose","endpoint":"/v1/chat/completions","completion_window":"24h"}`,
					wantMsg:     "Input file 'file-wrong-purpose' has purpose 'fine-tune', but must have purpose 'batch'",
				},
			}
			for _, tc := range negativeCases {
				t.Run(tc.name, func(t *testing.T) {
					handler := setupTestHandler()

					if tc.fileID != "" {
						purpose := string(openai.FileObjectPurposeBatch)
						if tc.filePurpose != "" {
							purpose = tc.filePurpose
						}
						if err := handler.clients.FileDB.DBStore(context.Background(), &dbapi.FileItem{
							BaseIndexes: dbapi.BaseIndexes{ID: tc.fileID, TenantID: common.DefaultTenantID},
							Purpose:     purpose,
						}); err != nil {
							t.Fatalf("Failed to store file: %v", err)
						}
					}

					req := httptest.NewRequest(http.MethodPost, "/v1/batches", bytes.NewReader([]byte(tc.reqBody)))
					req.Header.Set("Content-Type", "application/json")
					rr := httptest.NewRecorder()
					handler.CreateBatch(rr, req)

					if rr.Code != http.StatusBadRequest {
						t.Errorf("expected status %d, got %d: %s", http.StatusBadRequest, rr.Code, rr.Body.String())
					}

					if tc.wantMsg != "" {
						var errResp openai.ErrorResponse
						if err := json.NewDecoder(rr.Body).Decode(&errResp); err != nil {
							t.Fatalf("Failed to decode error response: %v", err)
						}
						if errResp.Error.Message != tc.wantMsg {
							t.Errorf("expected error message %q, got %q", tc.wantMsg, errResp.Error.Message)
						}
					}
				})
			}

			t.Run("OutputExpiresAfter", func(t *testing.T) {
				oeaCases := []struct {
					name    string
					fileID  string
					anchor  string
					seconds int64
				}{
					{"InvalidAnchor", "file-oea-anchor", "updated_at", 86400},
					{"SecondsTooSmall", "file-oea-small", "created_at", 100},
					{"SecondsTooLarge", "file-oea-large", "created_at", 9999999},
					{"SecondsNegative", "file-oea-neg", "created_at", -1},
				}
				for _, tc := range oeaCases {
					t.Run(tc.name, func(t *testing.T) {
						handler := setupTestHandler()

						if err := handler.clients.FileDB.DBStore(context.Background(), &dbapi.FileItem{
							BaseIndexes: dbapi.BaseIndexes{ID: tc.fileID, TenantID: common.DefaultTenantID},
							Purpose:     string(openai.FileObjectPurposeBatch),
						}); err != nil {
							t.Fatalf("Failed to store file: %v", err)
						}

						reqBody := openai.CreateBatchRequest{
							InputFileID:      tc.fileID,
							Endpoint:         openai.EndpointChatCompletions,
							CompletionWindow: "24h",
							OutputExpiresAfter: &openai.OutputExpiresAfter{
								Anchor:  tc.anchor,
								Seconds: tc.seconds,
							},
						}
						body, _ := json.Marshal(reqBody)
						req := httptest.NewRequest(http.MethodPost, "/v1/batches", bytes.NewReader(body))
						req.Header.Set("Content-Type", "application/json")
						rr := httptest.NewRecorder()
						handler.CreateBatch(rr, req)

						if rr.Code != http.StatusBadRequest {
							t.Errorf("expected status %d, got %d: %s", http.StatusBadRequest, rr.Code, rr.Body.String())
						}
					})
				}
			})
		})

		t.Run("PassThroughHeaders", func(t *testing.T) {
			t.Run("SingleValue", func(t *testing.T) {
				handler := setupTestHandlerWithConfig(&common.ServerConfig{
					BatchAPI: common.BatchAPIConfig{
						PassThroughHeaders: []string{"X-Custom-Header"},
					},
				})

				fileItem := &dbapi.FileItem{
					BaseIndexes: dbapi.BaseIndexes{
						ID:       "file-pth-single",
						TenantID: common.DefaultTenantID,
					},
					Purpose: string(openai.FileObjectPurposeBatch),
				}
				ctx := context.Background()
				if err := handler.clients.FileDB.DBStore(ctx, fileItem); err != nil {
					t.Fatalf("Failed to store file: %v", err)
				}

				reqBody := openai.CreateBatchRequest{
					InputFileID:      "file-pth-single",
					Endpoint:         openai.EndpointChatCompletions,
					CompletionWindow: "24h",
				}
				body, err := json.Marshal(reqBody)
				if err != nil {
					t.Fatalf("Failed to marshal request body: %v", err)
				}
				req := httptest.NewRequest(http.MethodPost, "/v1/batches", bytes.NewReader(body))
				req.Header.Set("Content-Type", "application/json")
				req.Header.Set("X-Custom-Header", "custom-value")
				rr := httptest.NewRecorder()
				handler.CreateBatch(rr, req)

				if status := rr.Code; status != http.StatusOK {
					t.Fatalf("Handler returned wrong status code: got %v want %v", status, http.StatusOK)
				}

				var batch openai.Batch
				if err := json.NewDecoder(rr.Body).Decode(&batch); err != nil {
					t.Fatalf("Failed to decode response body: %v", err)
				}

				// Verify the pass-through header was stored as a tag
				query := &dbapi.BatchQuery{
					BaseQuery: dbapi.BaseQuery{
						IDs:      []string{batch.ID},
						TenantID: common.DefaultTenantID,
					},
				}
				items, _, _, err := handler.clients.BatchDB.DBGet(ctx, query, true, 0, 1)
				if err != nil {
					t.Fatalf("Failed to retrieve batch from database: %v", err)
				}
				if len(items) == 0 {
					t.Fatal("Batch not found in database")
				}

				if got := items[0].Tags["pth:X-Custom-Header"]; got != "custom-value" {
					t.Errorf("Expected tag pth:X-Custom-Header to be 'custom-value', got %q", got)
				}
			})

			// When multiple values exist for the same header (e.g. client-supplied
			// followed by Envoy ext_authz-injected), the handler must use the last
			// value because the auth service appends after any client-spoofed entry.
			t.Run("MultipleValuesUsesLast", func(t *testing.T) {
				handler := setupTestHandlerWithConfig(&common.ServerConfig{
					BatchAPI: common.BatchAPIConfig{
						PassThroughHeaders: []string{"X-Auth-User"},
					},
				})

				fileItem := &dbapi.FileItem{
					BaseIndexes: dbapi.BaseIndexes{
						ID:       "file-pth-multi",
						TenantID: common.DefaultTenantID,
					},
					Purpose: string(openai.FileObjectPurposeBatch),
				}
				ctx := context.Background()
				if err := handler.clients.FileDB.DBStore(ctx, fileItem); err != nil {
					t.Fatalf("Failed to store file: %v", err)
				}

				reqBody := openai.CreateBatchRequest{
					InputFileID:      "file-pth-multi",
					Endpoint:         openai.EndpointChatCompletions,
					CompletionWindow: "24h",
				}
				body, err := json.Marshal(reqBody)
				if err != nil {
					t.Fatalf("Failed to marshal request body: %v", err)
				}
				req := httptest.NewRequest(http.MethodPost, "/v1/batches", bytes.NewReader(body))
				req.Header.Set("Content-Type", "application/json")
				// Simulate a spoofed client header followed by an auth-injected header.
				// Header.Add appends additional values for the same key.
				req.Header.Set("X-Auth-User", "spoofed-user")
				req.Header.Add("X-Auth-User", "real-user")
				rr := httptest.NewRecorder()
				handler.CreateBatch(rr, req)

				if status := rr.Code; status != http.StatusOK {
					t.Fatalf("Handler returned wrong status code: got %v want %v", status, http.StatusOK)
				}

				var batch openai.Batch
				if err := json.NewDecoder(rr.Body).Decode(&batch); err != nil {
					t.Fatalf("Failed to decode response body: %v", err)
				}

				query := &dbapi.BatchQuery{
					BaseQuery: dbapi.BaseQuery{
						IDs:      []string{batch.ID},
						TenantID: common.DefaultTenantID,
					},
				}
				items, _, _, err := handler.clients.BatchDB.DBGet(ctx, query, true, 0, 1)
				if err != nil {
					t.Fatalf("Failed to retrieve batch from database: %v", err)
				}
				if len(items) == 0 {
					t.Fatal("Batch not found in database")
				}

				// Must be "real-user" (the last/auth-injected value), not "spoofed-user"
				if got := items[0].Tags["pth:X-Auth-User"]; got != "real-user" {
					t.Errorf("Expected tag pth:X-Auth-User to be 'real-user', got %q", got)
				}
			})

			// When the auth service clears a spoofed header by appending an empty
			// entry, the empty last value must not produce a tag — otherwise
			// downstream consumers could misinterpret an empty string as valid.
			t.Run("EmptyLastValueSkipped", func(t *testing.T) {
				handler := setupTestHandlerWithConfig(&common.ServerConfig{
					BatchAPI: common.BatchAPIConfig{
						PassThroughHeaders: []string{"X-Auth-User"},
					},
				})

				fileItem := &dbapi.FileItem{
					BaseIndexes: dbapi.BaseIndexes{
						ID:       "file-pth-empty",
						TenantID: common.DefaultTenantID,
					},
					Purpose: string(openai.FileObjectPurposeBatch),
				}
				ctx := context.Background()
				if err := handler.clients.FileDB.DBStore(ctx, fileItem); err != nil {
					t.Fatalf("Failed to store file: %v", err)
				}

				reqBody := openai.CreateBatchRequest{
					InputFileID:      "file-pth-empty",
					Endpoint:         openai.EndpointChatCompletions,
					CompletionWindow: "24h",
				}
				body, err := json.Marshal(reqBody)
				if err != nil {
					t.Fatalf("Failed to marshal request body: %v", err)
				}
				req := httptest.NewRequest(http.MethodPost, "/v1/batches", bytes.NewReader(body))
				req.Header.Set("Content-Type", "application/json")
				// Client sends a spoofed value, auth service clears it with an empty entry.
				req.Header.Set("X-Auth-User", "spoofed-user")
				req.Header.Add("X-Auth-User", "")
				rr := httptest.NewRecorder()
				handler.CreateBatch(rr, req)

				if status := rr.Code; status != http.StatusOK {
					t.Fatalf("Handler returned wrong status code: got %v want %v", status, http.StatusOK)
				}

				var batch openai.Batch
				if err := json.NewDecoder(rr.Body).Decode(&batch); err != nil {
					t.Fatalf("Failed to decode response body: %v", err)
				}

				query := &dbapi.BatchQuery{
					BaseQuery: dbapi.BaseQuery{
						IDs:      []string{batch.ID},
						TenantID: common.DefaultTenantID,
					},
				}
				items, _, _, err := handler.clients.BatchDB.DBGet(ctx, query, true, 0, 1)
				if err != nil {
					t.Fatalf("Failed to retrieve batch from database: %v", err)
				}
				if len(items) == 0 {
					t.Fatal("Batch not found in database")
				}

				// The spoofed value must NOT leak through; the empty last value
				// should cause the tag to be omitted entirely.
				if _, exists := items[0].Tags["pth:X-Auth-User"]; exists {
					t.Errorf("Expected no tag for empty last value, but pth:X-Auth-User was set to %q",
						items[0].Tags["pth:X-Auth-User"])
				}
			})

			t.Run("HeaderNotPresent", func(t *testing.T) {
				handler := setupTestHandlerWithConfig(&common.ServerConfig{
					BatchAPI: common.BatchAPIConfig{
						PassThroughHeaders: []string{"X-Missing-Header"},
					},
				})

				fileItem := &dbapi.FileItem{
					BaseIndexes: dbapi.BaseIndexes{
						ID:       "file-pth-missing",
						TenantID: common.DefaultTenantID,
					},
					Purpose: string(openai.FileObjectPurposeBatch),
				}
				ctx := context.Background()
				if err := handler.clients.FileDB.DBStore(ctx, fileItem); err != nil {
					t.Fatalf("Failed to store file: %v", err)
				}

				reqBody := openai.CreateBatchRequest{
					InputFileID:      "file-pth-missing",
					Endpoint:         openai.EndpointChatCompletions,
					CompletionWindow: "24h",
				}
				body, err := json.Marshal(reqBody)
				if err != nil {
					t.Fatalf("Failed to marshal request body: %v", err)
				}
				req := httptest.NewRequest(http.MethodPost, "/v1/batches", bytes.NewReader(body))
				req.Header.Set("Content-Type", "application/json")
				// Do not set X-Missing-Header
				rr := httptest.NewRecorder()
				handler.CreateBatch(rr, req)

				if status := rr.Code; status != http.StatusOK {
					t.Fatalf("Handler returned wrong status code: got %v want %v", status, http.StatusOK)
				}

				var batch openai.Batch
				if err := json.NewDecoder(rr.Body).Decode(&batch); err != nil {
					t.Fatalf("Failed to decode response body: %v", err)
				}

				query := &dbapi.BatchQuery{
					BaseQuery: dbapi.BaseQuery{
						IDs:      []string{batch.ID},
						TenantID: common.DefaultTenantID,
					},
				}
				items, _, _, err := handler.clients.BatchDB.DBGet(ctx, query, true, 0, 1)
				if err != nil {
					t.Fatalf("Failed to retrieve batch from database: %v", err)
				}
				if len(items) == 0 {
					t.Fatal("Batch not found in database")
				}

				// Tag should not exist when the header is absent
				if _, exists := items[0].Tags["pth:X-Missing-Header"]; exists {
					t.Error("Expected no tag for absent header, but pth:X-Missing-Header was set")
				}
			})

			t.Run("MultipleConfiguredHeaders", func(t *testing.T) {
				handler := setupTestHandlerWithConfig(&common.ServerConfig{
					BatchAPI: common.BatchAPIConfig{
						PassThroughHeaders: []string{"X-Header-A", "X-Header-B"},
					},
				})

				fileItem := &dbapi.FileItem{
					BaseIndexes: dbapi.BaseIndexes{
						ID:       "file-pth-multiple",
						TenantID: common.DefaultTenantID,
					},
					Purpose: string(openai.FileObjectPurposeBatch),
				}
				ctx := context.Background()
				if err := handler.clients.FileDB.DBStore(ctx, fileItem); err != nil {
					t.Fatalf("Failed to store file: %v", err)
				}

				reqBody := openai.CreateBatchRequest{
					InputFileID:      "file-pth-multiple",
					Endpoint:         openai.EndpointChatCompletions,
					CompletionWindow: "24h",
				}
				body, err := json.Marshal(reqBody)
				if err != nil {
					t.Fatalf("Failed to marshal request body: %v", err)
				}
				req := httptest.NewRequest(http.MethodPost, "/v1/batches", bytes.NewReader(body))
				req.Header.Set("Content-Type", "application/json")
				req.Header.Set("X-Header-A", "value-a")
				req.Header.Set("X-Header-B", "value-b")
				rr := httptest.NewRecorder()
				handler.CreateBatch(rr, req)

				if status := rr.Code; status != http.StatusOK {
					t.Fatalf("Handler returned wrong status code: got %v want %v", status, http.StatusOK)
				}

				var batch openai.Batch
				if err := json.NewDecoder(rr.Body).Decode(&batch); err != nil {
					t.Fatalf("Failed to decode response body: %v", err)
				}

				query := &dbapi.BatchQuery{
					BaseQuery: dbapi.BaseQuery{
						IDs:      []string{batch.ID},
						TenantID: common.DefaultTenantID,
					},
				}
				items, _, _, err := handler.clients.BatchDB.DBGet(ctx, query, true, 0, 1)
				if err != nil {
					t.Fatalf("Failed to retrieve batch from database: %v", err)
				}
				if len(items) == 0 {
					t.Fatal("Batch not found in database")
				}

				if got := items[0].Tags["pth:X-Header-A"]; got != "value-a" {
					t.Errorf("Expected tag pth:X-Header-A to be 'value-a', got %q", got)
				}
				if got := items[0].Tags["pth:X-Header-B"]; got != "value-b" {
					t.Errorf("Expected tag pth:X-Header-B to be 'value-b', got %q", got)
				}
			})
		})
	})

	t.Run("RetrieveBatch", func(t *testing.T) {
		handler := setupTestHandler()

		// create a batch first
		batchID := "batch-test-123"
		batch := openai.Batch{
			ID: batchID,
			BatchSpec: openai.BatchSpec{
				Object:           "batch",
				InputFileID:      "file-abc123",
				Endpoint:         openai.EndpointChatCompletions,
				CompletionWindow: "24h",
				CreatedAt:        time.Now().UTC().Unix(),
			},
			BatchStatusInfo: openai.BatchStatusInfo{
				Status: openai.BatchStatusValidating,
				RequestCounts: openai.BatchRequestCounts{
					Total:     0,
					Completed: 0,
					Failed:    0,
				},
			},
		}
		item, err := converter.BatchToDBItem(&batch, common.DefaultTenantID, map[string]string{})
		if err != nil {
			t.Fatalf("Failed to convert batch to DB item: %v", err)
		}
		if err := handler.clients.BatchDB.DBStore(context.Background(), item); err != nil {
			t.Fatalf("Failed to store item: %v", err)
		}

		// get batch
		req := httptest.NewRequest(http.MethodGet, "/v1/batches/"+batchID, nil)
		req.SetPathValue("batch_id", batchID)
		rr := httptest.NewRecorder()
		handler.RetrieveBatch(rr, req)

		// verify response
		if status := rr.Code; status != http.StatusOK {
			t.Errorf("Handler returned wrong status code: got %v want %v", status, http.StatusOK)
		}
		t.Logf("Response Body: %s", rr.Body.String())

		var respBatch openai.Batch
		if err := json.NewDecoder(rr.Body).Decode(&respBatch); err != nil {
			t.Fatalf("Failed to decode response body: %v", err)
		}

		if respBatch.ID != batchID {
			t.Errorf("Expected batch ID to be %s, got %s", batchID, respBatch.ID)
		}
		if respBatch.Object != batch.Object {
			t.Errorf("Expected object to be %q, got %q", batch.Object, respBatch.Object)
		}
		if respBatch.Endpoint != batch.Endpoint {
			t.Errorf("Expected endpoint to be %q, got %q", batch.Endpoint, respBatch.Endpoint)
		}
		if respBatch.InputFileID != batch.InputFileID {
			t.Errorf("Expected input_file_id to be %q, got %q", batch.InputFileID, respBatch.InputFileID)
		}
		if respBatch.CompletionWindow != batch.CompletionWindow {
			t.Errorf("Expected completion_window to be %q, got %q", batch.CompletionWindow, respBatch.CompletionWindow)
		}
		if respBatch.CreatedAt != batch.CreatedAt {
			t.Errorf("Expected created_at to be %d, got %d", batch.CreatedAt, respBatch.CreatedAt)
		}
		if respBatch.Status != batch.Status {
			t.Errorf("Expected status to be %q, got %q", batch.Status, respBatch.Status)
		}
		if respBatch.RequestCounts != batch.RequestCounts {
			t.Errorf("Expected request_counts to be %+v, got %+v", batch.RequestCounts, respBatch.RequestCounts)
		}
	})

	t.Run("ListBatches", func(t *testing.T) {
		handler := setupTestHandler()

		createdAt := time.Now().UTC().Unix()
		// create two batches
		createdBatches := make([]openai.Batch, 2)
		for i := range 2 {
			batchID := fmt.Sprintf("batch-test-%d", i)
			batch := openai.Batch{
				ID: batchID,
				BatchSpec: openai.BatchSpec{
					Object:           "batch",
					InputFileID:      fmt.Sprintf("file-%d", i),
					Endpoint:         openai.EndpointChatCompletions,
					CompletionWindow: "24h",
					CreatedAt:        createdAt,
				},
				BatchStatusInfo: openai.BatchStatusInfo{
					Status: openai.BatchStatusValidating,
					RequestCounts: openai.BatchRequestCounts{
						Total:     0,
						Completed: 0,
						Failed:    0,
					},
				},
			}
			createdBatches[i] = batch
			item, err := converter.BatchToDBItem(&batch, common.DefaultTenantID, map[string]string{})
			if err != nil {
				t.Fatalf("Failed to convert batch to DB item: %v", err)
			}
			if err := handler.clients.BatchDB.DBStore(context.Background(), item); err != nil {
				t.Fatalf("Failed to store item: %v", err)
			}
		}

		// list batches
		req := httptest.NewRequest(http.MethodGet, "/v1/batches?limit=10", nil)
		rr := httptest.NewRecorder()
		handler.ListBatches(rr, req)

		// verify response
		if status := rr.Code; status != http.StatusOK {
			t.Fatalf("Handler returned wrong status code: got %v want %v", status, http.StatusOK)
		}
		t.Logf("Response Body: %s", rr.Body.String())

		var resp openai.ListBatchResponse
		if err := json.NewDecoder(rr.Body).Decode(&resp); err != nil {
			t.Fatalf("Failed to decode response body: %v", err)
		}

		if resp.Object != "list" {
			t.Errorf("Expected object to be 'list', got %v", resp.Object)
		}
		if len(resp.Data) != 2 {
			t.Fatalf("Expected 2 batches, got %d", len(resp.Data))
		}

		// Verify each batch's fields match what was created
		created := make(map[string]openai.Batch, len(createdBatches))
		for _, b := range createdBatches {
			created[b.ID] = b
		}
		for _, got := range resp.Data {
			want, ok := created[got.ID]
			if !ok {
				t.Errorf("Unexpected batch ID %q in list response", got.ID)
				continue
			}
			if got.Object != want.Object {
				t.Errorf("batch %s: expected object %q, got %q", got.ID, want.Object, got.Object)
			}
			if got.Endpoint != want.Endpoint {
				t.Errorf("batch %s: expected endpoint %q, got %q", got.ID, want.Endpoint, got.Endpoint)
			}
			if got.InputFileID != want.InputFileID {
				t.Errorf("batch %s: expected input_file_id %q, got %q", got.ID, want.InputFileID, got.InputFileID)
			}
			if got.CompletionWindow != want.CompletionWindow {
				t.Errorf("batch %s: expected completion_window %q, got %q", got.ID, want.CompletionWindow, got.CompletionWindow)
			}
			if got.CreatedAt != want.CreatedAt {
				t.Errorf("batch %s: expected created_at %d, got %d", got.ID, want.CreatedAt, got.CreatedAt)
			}
			if got.Status != want.Status {
				t.Errorf("batch %s: expected status %q, got %q", got.ID, want.Status, got.Status)
			}
			if got.RequestCounts != want.RequestCounts {
				t.Errorf("batch %s: expected request_counts %+v, got %+v", got.ID, want.RequestCounts, got.RequestCounts)
			}
		}

		// Verify pagination fields
		if resp.HasMore {
			t.Errorf("Expected has_more to be false, got %v", resp.HasMore)
		}
		if resp.FirstID == nil {
			t.Error("Expected first_id to be set")
		}
		if resp.LastID == nil {
			t.Error("Expected last_id to be set")
		}

		t.Run("Negative", func(t *testing.T) {
			negativeCases := []struct {
				name  string
				query string
			}{
				{"LimitZero", "limit=0"},
				{"LimitTooLarge", "limit=999"},
				{"InvalidLimit", "limit=abc"},
				{"AfterNegative", "after=-1"},
				{"InvalidAfter", "after=abc"},
			}
			for _, tc := range negativeCases {
				t.Run(tc.name, func(t *testing.T) {
					req := httptest.NewRequest(http.MethodGet, "/v1/batches?"+tc.query, nil)
					rr := httptest.NewRecorder()
					handler.ListBatches(rr, req)

					if rr.Code != http.StatusBadRequest {
						t.Errorf("expected status %d, got %d: %s", http.StatusBadRequest, rr.Code, rr.Body.String())
					}
				})
			}
		})
	})

	t.Run("CancelBatch", func(t *testing.T) {
		t.Run("CancelCompletedBatch", func(t *testing.T) {
			handler := setupTestHandler()

			batchID := "batch-test-cancel-completed"
			batch := openai.Batch{
				ID: batchID,
				BatchSpec: openai.BatchSpec{
					Object:           "batch",
					InputFileID:      "file-abc123",
					Endpoint:         openai.EndpointChatCompletions,
					CompletionWindow: "24h",
					CreatedAt:        time.Now().UTC().Unix(),
				},
				BatchStatusInfo: openai.BatchStatusInfo{
					Status: openai.BatchStatusCompleted,
				},
			}
			item, err := converter.BatchToDBItem(&batch, common.DefaultTenantID, map[string]string{})
			if err != nil {
				t.Fatalf("Failed to convert batch to DB item: %v", err)
			}
			if err := handler.clients.BatchDB.DBStore(context.Background(), item); err != nil {
				t.Fatalf("Failed to store item: %v", err)
			}

			req := httptest.NewRequest(http.MethodPost, "/v1/batches/"+batchID+"/cancel", nil)
			req.SetPathValue("batch_id", batchID)
			rr := httptest.NewRecorder()
			handler.CancelBatch(rr, req)

			if rr.Code != http.StatusBadRequest {
				t.Errorf("expected status %d, got %d: %s", http.StatusBadRequest, rr.Code, rr.Body.String())
			}
		})

		t.Run("CancelAlreadyCancelledBatch", func(t *testing.T) {
			handler := setupTestHandler()

			batchID := "batch-test-cancel-already-cancelled"
			cancelledAt := time.Now().UTC().Unix()
			batch := openai.Batch{
				ID: batchID,
				BatchSpec: openai.BatchSpec{
					Object:           "batch",
					InputFileID:      "file-abc123",
					Endpoint:         openai.EndpointChatCompletions,
					CompletionWindow: "24h",
					CreatedAt:        time.Now().UTC().Unix(),
				},
				BatchStatusInfo: openai.BatchStatusInfo{
					Status:      openai.BatchStatusCancelled,
					CancelledAt: &cancelledAt,
				},
			}
			item, err := converter.BatchToDBItem(&batch, common.DefaultTenantID, map[string]string{})
			if err != nil {
				t.Fatalf("Failed to convert batch to DB item: %v", err)
			}
			if err := handler.clients.BatchDB.DBStore(context.Background(), item); err != nil {
				t.Fatalf("Failed to store item: %v", err)
			}

			req := httptest.NewRequest(http.MethodPost, "/v1/batches/"+batchID+"/cancel", nil)
			req.SetPathValue("batch_id", batchID)
			rr := httptest.NewRecorder()
			handler.CancelBatch(rr, req)

			if rr.Code != http.StatusOK {
				t.Errorf("expected status %d for already-cancelled batch, got %d: %s", http.StatusOK, rr.Code, rr.Body.String())
			}

			var respBatch openai.Batch
			if err := json.NewDecoder(rr.Body).Decode(&respBatch); err != nil {
				t.Fatalf("Failed to decode response body: %v", err)
			}
			if respBatch.Status != openai.BatchStatusCancelled {
				t.Errorf("expected status %q, got %q", openai.BatchStatusCancelled, respBatch.Status)
			}
		})

		t.Run("CancelInProgressBatch", func(t *testing.T) {
			handler := setupTestHandler()

			batchID := "batch-test-cancel"
			batch := openai.Batch{
				ID: batchID,
				BatchSpec: openai.BatchSpec{
					Object:           "batch",
					InputFileID:      "file-abc123",
					Endpoint:         openai.EndpointChatCompletions,
					CompletionWindow: "24h",
					CreatedAt:        time.Now().UTC().Unix(),
				},
				BatchStatusInfo: openai.BatchStatusInfo{
					Status: openai.BatchStatusInProgress,
					RequestCounts: openai.BatchRequestCounts{
						Total:     10,
						Completed: 5,
						Failed:    0,
					},
				},
			}
			item, err := converter.BatchToDBItem(&batch, common.DefaultTenantID, nil)
			if err != nil {
				t.Fatalf("Failed to convert batch to DB item: %v", err)
			}
			if err := handler.clients.BatchDB.DBStore(context.Background(), item); err != nil {
				t.Fatalf("Failed to store item: %v", err)
			}

			req := httptest.NewRequest(http.MethodPost, "/v1/batches/"+batchID+"/cancel", nil)
			req.SetPathValue("batch_id", batchID)
			rr := httptest.NewRecorder()
			handler.CancelBatch(rr, req)

			if status := rr.Code; status != http.StatusOK {
				t.Errorf("Handler returned wrong status code: got %v want %v", status, http.StatusOK)
			}
			t.Logf("Response Body: %s", rr.Body.String())

			var respBatch openai.Batch
			if err := json.NewDecoder(rr.Body).Decode(&respBatch); err != nil {
				t.Fatalf("Failed to decode response body: %v", err)
			}

			if respBatch.ID != batchID {
				t.Errorf("Expected batch ID to be %s, got %s", batchID, respBatch.ID)
			}
			if respBatch.Status != openai.BatchStatusCancelling {
				t.Errorf("Expected status to be '%s', got %s", openai.BatchStatusCancelling, respBatch.Status)
			}
			if respBatch.CancellingAt == nil {
				t.Error("Expected cancelling_at to be set")
			}
		})

		t.Run("CancelFinalizingBatch", func(t *testing.T) {
			handler := setupTestHandler()

			batchID := "batch-test-cancel-finalizing"
			batch := openai.Batch{
				ID: batchID,
				BatchSpec: openai.BatchSpec{
					Object:           "batch",
					InputFileID:      "file-abc123",
					Endpoint:         openai.EndpointChatCompletions,
					CompletionWindow: "24h",
					CreatedAt:        time.Now().UTC().Unix(),
				},
				BatchStatusInfo: openai.BatchStatusInfo{
					Status: openai.BatchStatusFinalizing,
				},
			}
			item, err := converter.BatchToDBItem(&batch, common.DefaultTenantID, map[string]string{})
			if err != nil {
				t.Fatalf("Failed to convert batch to DB item: %v", err)
			}
			if err := handler.clients.BatchDB.DBStore(context.Background(), item); err != nil {
				t.Fatalf("Failed to store item: %v", err)
			}

			req := httptest.NewRequest(http.MethodPost, "/v1/batches/"+batchID+"/cancel", nil)
			req.SetPathValue("batch_id", batchID)
			rr := httptest.NewRecorder()
			handler.CancelBatch(rr, req)

			if rr.Code != http.StatusBadRequest {
				t.Errorf("expected status %d, got %d: %s", http.StatusBadRequest, rr.Code, rr.Body.String())
			}
		})

		t.Run("CancelBatch_EventSendFailure", func(t *testing.T) {
			failingEvent := &failingEventClient{
				MockBatchEventChannelClient: mockapi.NewMockBatchEventChannelClient(),
				sendErr:                     fmt.Errorf("event broker unavailable"),
			}
			clients := &clientset.Clientset{
				BatchDB: mockapi.NewMockDBClient[dbapi.BatchItem, dbapi.BatchQuery](
					func(b *dbapi.BatchItem) string { return b.ID },
					func(q *dbapi.BatchQuery) *dbapi.BaseQuery { return &q.BaseQuery },
				),
				FileDB: mockapi.NewMockDBClient[dbapi.FileItem, dbapi.FileQuery](
					func(f *dbapi.FileItem) string { return f.ID },
					func(q *dbapi.FileQuery) *dbapi.BaseQuery { return &q.BaseQuery },
				),
				Queue: mockapi.NewMockBatchPriorityQueueClient(),
				Event: failingEvent,
			}
			handler, err := NewBatchAPIHandler(&common.ServerConfig{}, clients)
			if err != nil {
				t.Fatalf("NewBatchAPIHandler(): %v", err)
			}

			batchID := "batch-test-cancel-event-fail"
			batch := openai.Batch{
				ID: batchID,
				BatchSpec: openai.BatchSpec{
					Object:           "batch",
					InputFileID:      "file-abc123",
					Endpoint:         openai.EndpointChatCompletions,
					CompletionWindow: "24h",
					CreatedAt:        time.Now().UTC().Unix(),
				},
				BatchStatusInfo: openai.BatchStatusInfo{
					Status: openai.BatchStatusInProgress,
				},
			}
			item, err := converter.BatchToDBItem(&batch, common.DefaultTenantID, nil)
			if err != nil {
				t.Fatalf("Failed to convert batch to DB item: %v", err)
			}
			if err := clients.BatchDB.DBStore(context.Background(), item); err != nil {
				t.Fatalf("Failed to store item: %v", err)
			}

			req := httptest.NewRequest(http.MethodPost, "/v1/batches/"+batchID+"/cancel", nil)
			req.SetPathValue("batch_id", batchID)
			rr := httptest.NewRecorder()
			handler.CancelBatch(rr, req)

			if rr.Code != http.StatusInternalServerError {
				t.Errorf("expected status %d, got %d: %s", http.StatusInternalServerError, rr.Code, rr.Body.String())
			}
		})

		t.Run("CancelCancellingBatch_ResendsEvent", func(t *testing.T) {
			handler := setupTestHandler()

			batchID := "batch-test-cancel-retry"
			cancellingAt := int64(1700000000)
			batch := openai.Batch{
				ID: batchID,
				BatchSpec: openai.BatchSpec{
					Object:           "batch",
					InputFileID:      "file-abc123",
					Endpoint:         openai.EndpointChatCompletions,
					CompletionWindow: "24h",
					CreatedAt:        time.Now().UTC().Unix(),
				},
				BatchStatusInfo: openai.BatchStatusInfo{
					Status:       openai.BatchStatusCancelling,
					CancellingAt: &cancellingAt,
				},
			}
			item, err := converter.BatchToDBItem(&batch, common.DefaultTenantID, nil)
			if err != nil {
				t.Fatalf("Failed to convert batch to database item: %v", err)
			}
			if err := handler.clients.BatchDB.DBStore(context.Background(), item); err != nil {
				t.Fatalf("Failed to store item: %v", err)
			}

			req := httptest.NewRequest(http.MethodPost, "/v1/batches/"+batchID+"/cancel", nil)
			req.SetPathValue("batch_id", batchID)
			rr := httptest.NewRecorder()
			handler.CancelBatch(rr, req)

			if rr.Code != http.StatusOK {
				t.Fatalf("expected status %d, got %d: %s", http.StatusOK, rr.Code, rr.Body.String())
			}

			var respBatch openai.Batch
			if err := json.NewDecoder(rr.Body).Decode(&respBatch); err != nil {
				t.Fatalf("Failed to decode response body: %v", err)
			}
			if respBatch.Status != openai.BatchStatusCancelling {
				t.Errorf("Expected status %s, got %s", openai.BatchStatusCancelling, respBatch.Status)
			}
			if respBatch.CancellingAt == nil || *respBatch.CancellingAt != cancellingAt {
				t.Errorf("Expected cancelling_at unchanged (%d), got %v", cancellingAt, respBatch.CancellingAt)
			}
		})

		t.Run("CancelCancellingBatch_EventSendFailure", func(t *testing.T) {
			failingEvent := &failingEventClient{
				MockBatchEventChannelClient: mockapi.NewMockBatchEventChannelClient(),
				sendErr:                     fmt.Errorf("event broker unavailable"),
			}
			clients := &clientset.Clientset{
				BatchDB: mockapi.NewMockDBClient[dbapi.BatchItem, dbapi.BatchQuery](
					func(b *dbapi.BatchItem) string { return b.ID },
					func(q *dbapi.BatchQuery) *dbapi.BaseQuery { return &q.BaseQuery },
				),
				FileDB: mockapi.NewMockDBClient[dbapi.FileItem, dbapi.FileQuery](
					func(f *dbapi.FileItem) string { return f.ID },
					func(q *dbapi.FileQuery) *dbapi.BaseQuery { return &q.BaseQuery },
				),
				Queue: mockapi.NewMockBatchPriorityQueueClient(),
				Event: failingEvent,
			}
			handler, err := NewBatchAPIHandler(&common.ServerConfig{}, clients)
			if err != nil {
				t.Fatalf("NewBatchAPIHandler(): %v", err)
			}

			batchID := "batch-test-cancel-retry-event-fail"
			cancellingAt := int64(1700000001)
			batch := openai.Batch{
				ID: batchID,
				BatchSpec: openai.BatchSpec{
					Object:           "batch",
					InputFileID:      "file-abc123",
					Endpoint:         openai.EndpointChatCompletions,
					CompletionWindow: "24h",
					CreatedAt:        time.Now().UTC().Unix(),
				},
				BatchStatusInfo: openai.BatchStatusInfo{
					Status:       openai.BatchStatusCancelling,
					CancellingAt: &cancellingAt,
				},
			}
			item, err := converter.BatchToDBItem(&batch, common.DefaultTenantID, nil)
			if err != nil {
				t.Fatalf("Failed to convert batch to database item: %v", err)
			}
			if err := clients.BatchDB.DBStore(context.Background(), item); err != nil {
				t.Fatalf("Failed to store item: %v", err)
			}

			req := httptest.NewRequest(http.MethodPost, "/v1/batches/"+batchID+"/cancel", nil)
			req.SetPathValue("batch_id", batchID)
			rr := httptest.NewRecorder()
			handler.CancelBatch(rr, req)

			if rr.Code != http.StatusInternalServerError {
				t.Errorf("expected status %d, got %d: %s", http.StatusInternalServerError, rr.Code, rr.Body.String())
			}
		})
	})
}

// Benchmark tests for batch handler
func BenchmarkBatchHandler(b *testing.B) {
	handler := setupTestHandler()

	b.Run("CreateBatch", func(b *testing.B) {
		reqBody := openai.CreateBatchRequest{
			InputFileID:      "file-abc123",
			Endpoint:         openai.EndpointChatCompletions,
			CompletionWindow: "24h",
		}

		bodyBytes, _ := json.Marshal(reqBody)

		b.ResetTimer()
		for b.Loop() {
			req := httptest.NewRequest(http.MethodPost, "/v1/batches", bytes.NewReader(bodyBytes))
			req.Header.Set("Content-Type", "application/json")
			rr := httptest.NewRecorder()
			handler.CreateBatch(rr, req)
		}
	})

	b.Run("RetrieveBatch", func(b *testing.B) {
		// Setup: create a batch first
		batchID := "batch-benchmark-123"
		batch := openai.Batch{
			ID: batchID,
			BatchSpec: openai.BatchSpec{
				Object:           "batch",
				InputFileID:      "file-abc123",
				Endpoint:         openai.EndpointChatCompletions,
				CompletionWindow: "24h",
			},
			BatchStatusInfo: openai.BatchStatusInfo{
				Status: openai.BatchStatusValidating,
				RequestCounts: openai.BatchRequestCounts{
					Total:     0,
					Completed: 0,
					Failed:    0,
				},
			},
		}
		item, err := converter.BatchToDBItem(&batch, common.DefaultTenantID, map[string]string{})
		if err != nil {
			b.Fatalf("Failed to convert batch to DB item: %v", err)
		}
		if err := handler.clients.BatchDB.DBStore(context.Background(), item); err != nil {
			b.Fatalf("Failed to store item: %v", err)
		}

		b.ResetTimer()
		for b.Loop() {
			req := httptest.NewRequest(http.MethodGet, "/v1/batches/"+batchID, nil)
			req.SetPathValue("batch_id", batchID)
			rr := httptest.NewRecorder()
			handler.RetrieveBatch(rr, req)
		}
	})

	b.Run("ListBatches", func(b *testing.B) {
		// Setup: create multiple batches
		for i := range 10 {
			batchID := fmt.Sprintf("batch-benchmark-%d", i)
			batch := openai.Batch{
				ID: batchID,
				BatchSpec: openai.BatchSpec{
					Object:           "batch",
					InputFileID:      fmt.Sprintf("file-%d", i),
					Endpoint:         openai.EndpointChatCompletions,
					CompletionWindow: "24h",
					CreatedAt:        time.Now().UTC().Unix(),
				},
				BatchStatusInfo: openai.BatchStatusInfo{
					Status: openai.BatchStatusValidating,
					RequestCounts: openai.BatchRequestCounts{
						Total:     0,
						Completed: 0,
						Failed:    0,
					},
				},
			}
			item, err := converter.BatchToDBItem(&batch, common.DefaultTenantID, map[string]string{})
			if err != nil {
				b.Fatalf("Failed to convert batch to DB item: %v", err)
			}
			if err := handler.clients.BatchDB.DBStore(context.Background(), item); err != nil {
				b.Fatalf("Failed to store item: %v", err)
			}
		}

		b.ResetTimer()
		for b.Loop() {
			req := httptest.NewRequest(http.MethodGet, "/v1/batches?limit=10", nil)
			rr := httptest.NewRecorder()
			handler.ListBatches(rr, req)
		}
	})

	b.Run("CancelBatch", func(b *testing.B) {
		b.ResetTimer()
		for i := range b.N {
			// Create a new batch for each iteration
			b.StopTimer()
			batchID := fmt.Sprintf("batch-benchmark-cancel-%d", i)
			batch := openai.Batch{
				ID: batchID,
				BatchSpec: openai.BatchSpec{
					Object:           "batch",
					InputFileID:      "file-abc123",
					Endpoint:         openai.EndpointChatCompletions,
					CompletionWindow: "24h",
					CreatedAt:        time.Now().UTC().Unix(),
				},
				BatchStatusInfo: openai.BatchStatusInfo{
					Status: openai.BatchStatusInProgress,
					RequestCounts: openai.BatchRequestCounts{
						Total:     10,
						Completed: 5,
						Failed:    0,
					},
				},
			}
			item, err := converter.BatchToDBItem(&batch, common.DefaultTenantID, map[string]string{})
			if err != nil {
				b.Fatalf("Failed to convert batch to DB item: %v", err)
			}
			if err := handler.clients.BatchDB.DBStore(context.Background(), item); err != nil {
				b.Fatalf("Failed to store item: %v", err)
			}
			b.StartTimer()

			req := httptest.NewRequest(http.MethodPost, "/v1/batches/"+batchID+"/cancel", nil)
			req.SetPathValue("batch_id", batchID)
			rr := httptest.NewRecorder()
			handler.CancelBatch(rr, req)
		}
	})
}

type hookFilesClient struct {
	fsapi.BatchFilesClient
	retrieved  atomic.Int64
	onRetrieve func(context.Context, string, string) (io.ReadCloser, *fsapi.BatchFileMetadata, error)
}

func (c *hookFilesClient) Retrieve(ctx context.Context, key, folder string) (io.ReadCloser, *fsapi.BatchFileMetadata, error) {
	c.retrieved.Add(1)
	return c.onRetrieve(ctx, key, folder)
}

type countingReader struct {
	io.Reader
	atomic.Int64
}

func (r *countingReader) Read(p []byte) (int, error) {
	n, err := r.Reader.Read(p)
	r.Add(int64(n))
	return n, err
}

type hookReadResultsStore struct {
	*mockapi.MockResumableStore
	onResolve func()
	listPlans atomic.Int64
	metaErr   error
}

func (s *hookReadResultsStore) GetBatchResultsMeta(ctx context.Context, id, tenant string) (*dbapi.BatchResultsMeta, error) {
	meta, err := s.MockResumableStore.GetBatchResultsMeta(ctx, id, tenant)
	return meta, errors.Join(err, s.metaErr)
}

func (s *hookReadResultsStore) ReadBatchResultsPage(ctx context.Context, id, tenant string,
	resolve func(*dbapi.BatchResultsMeta) (dbapi.BatchResultsPageQuery, error)) (*dbapi.BatchResultsPage, error) {
	return s.MockResumableStore.ReadBatchResultsPage(ctx, id, tenant, func(meta *dbapi.BatchResultsMeta) (dbapi.BatchResultsPageQuery, error) {
		s.onResolve()
		plan, err := resolve(meta)
		if plan.List {
			s.listPlans.Add(1)
		}
		return plan, err
	})
}

type partialResultsTestEnv struct {
	ctx     context.Context
	now     time.Time
	handler *BatchAPIHandler
	batchDB *mockapi.MockDBClient[dbapi.BatchItem, dbapi.BatchQuery]
	store   *hookReadResultsStore
	files   *hookFilesClient
}

func newPartialResultsTestEnv(t *testing.T, enabled bool, maxBytes int64) *partialResultsTestEnv {
	h := setupTestHandlerWithConfig(&common.ServerConfig{BatchAPI: common.BatchAPIConfig{PartialResultsEnabled: enabled, PartialResultsMaxBytes: maxBytes}})
	e := &partialResultsTestEnv{ctx: t.Context(), now: time.Unix(1800000000, 0), handler: h,
		batchDB: h.clients.BatchDB.(*mockapi.MockDBClient[dbapi.BatchItem, dbapi.BatchQuery]),
		store:   &hookReadResultsStore{MockResumableStore: mockapi.NewMockResumableStore(), onResolve: func() {}},
		files:   &hookFilesClient{BatchFilesClient: mockfiles.NewMockBatchFilesClient(t.TempDir())}}
	e.files.onRetrieve = e.files.BatchFilesClient.Retrieve
	e.batchDB.Now = func() time.Time { return e.now }
	e.store.Now = e.batchDB.Now
	e.store.BindBatchDB(e.batchDB)
	h.clients.Resumable, h.clients.File = e.store, e.files
	return e
}

func require(t *testing.T, ok bool, detail ...any) {
	t.Helper()
	if !ok {
		t.Fatal(detail...)
	}
}

func requireNoError(t *testing.T, err error) {
	t.Helper()
	require(t, err == nil, err)
}

func reqIDFor(id, custom string) string {
	return "batch_req_" + uuid.NewSHA1(uuid.NameSpaceOID, []byte(id+"\x00"+custom)).String()
}

func (e *partialResultsTestEnv) seedBatch(t *testing.T, id, tenant string, status openai.BatchStatus, partial bool, retention int64) dbapi.BatchItem {
	t.Helper()
	item := &dbapi.BatchItem{BaseIndexes: dbapi.BaseIndexes{ID: id, TenantID: tenant}, ResultsRetentionSeconds: retention}
	item.Spec = []byte(fmt.Sprintf(`{"partial_results":%t}`, partial))
	item.Status = []byte(fmt.Sprintf(`{"status":%q}`, status))
	requireNoError(t, e.batchDB.DBStore(e.ctx, item))
	return *item
}

func (e *partialResultsTestEnv) publishedEntry(t *testing.T, id, tenant string, ord int64, customID, text string, isErr bool) dbapi.ResumableActivationEntry {
	t.Helper()
	requestID := reqIDFor(id, customID)
	folder, err := ucom.GetFolderNameByTenantID(tenant)
	requireNoError(t, err)
	key := fmt.Sprintf("results/%s/%s.jsonl", id, requestID)
	body := fmt.Sprintf(`"response":{"status_code":200,"request_id":"srv-1","body":{"text":%q}},"error":null`, text)
	if isErr {
		body = fmt.Sprintf(`"response":null,"error":{"code":"model_not_found","message":%q}`, text)
	}
	line := fmt.Sprintf(`{"id":%q,"custom_id":%q,%s}`+"\n", requestID, customID, body)
	_, err = e.files.Store(e.ctx, key, folder, 0, 0, strings.NewReader(line))
	requireNoError(t, err)
	return dbapi.ResumableActivationEntry{RequestID: requestID, Ordinal: ord, CustomID: customID, Status: "failed",
		ResultKey: key, ResultBytes: int64(len(line)), ResultSHA256: fmt.Sprintf("%x", sha256.Sum256([]byte(line)))}
}

func (e *partialResultsTestEnv) seedActivated(t *testing.T, id, tenant string, status openai.BatchStatus, entries ...dbapi.ResumableActivationEntry) {
	t.Helper()
	item := e.seedBatch(t, id, tenant, openai.BatchStatusValidating, true, 3600)
	e.store.SeedBatch(id, "proc-1", 1)
	requireNoError(t, e.store.ActivateResumableBatch(e.ctx, &dbapi.ResumableActivation{
		BatchID: id, ProcessorID: "proc-1", Epoch: 1, LeaseTTL: 5 * time.Minute, Entries: entries}))
	switch status {
	case openai.BatchStatusInProgress:
		item.Status = []byte(`{"status":"in_progress"}`)
		requireNoError(t, e.batchDB.DBUpdate(e.ctx, &item, nil))
	case openai.BatchStatusCompleted:
		e.store.SetBatchStatus(id, "finalizing")
		requireNoError(t, e.store.FinalizeResumableBatch(e.ctx, &dbapi.ResumableFinalization{
			BatchID: id, ProcessorID: "proc-1", Epoch: 1, ExpectedStatus: "finalizing", Status: []byte(`{"status":"completed"}`)}))
	}
}

func (e *partialResultsTestEnv) callResults(id, tenant, query string) *httptest.ResponseRecorder {
	ctx := context.WithValue(e.ctx, common.TenantIDKey, tenant)
	req := httptest.NewRequestWithContext(ctx, http.MethodGet, "/v1/batches/"+id+"/results?"+query, nil)
	req.SetPathValue(common.PathParamBatchID, id)
	rr := httptest.NewRecorder()
	e.handler.ListBatchResults(rr, req)
	return rr
}

func decodeJSON[T any](t *testing.T, rr *httptest.ResponseRecorder, status int) T {
	t.Helper()
	require(t, rr.Code == status, "want HTTP", status, "got", rr.Code, rr.Body)
	var v T
	requireNoError(t, json.Unmarshal(rr.Body.Bytes(), &v))
	return v
}

func assertAPIError(t *testing.T, rr *httptest.ResponseRecorder, status int, code, param string) string {
	t.Helper()
	e := decodeJSON[openai.ErrorResponse](t, rr, status).Error
	require(t, ptr.Deref(e.Code) == code && ptr.Deref(e.Param) == param, "expected code", code, "param", param, "got", rr.Body)
	require(t, status != 400 || e.Type == "invalid_request_error", "unexpected error type", rr.Body)
	return rr.Body.String()
}

func TestCreateBatch_PartialResultsValidation(t *testing.T) {
	const base = `{"input_file_id":"file_1","endpoint":"/v1/chat/completions","completion_window":"24h","partial_results":true`
	const expiry = `,"output_expires_after":{"anchor":"created_at","seconds":3600}`
	for _, tc := range []struct {
		name             string
		enabled          bool
		extra, wantParam string
	}{
		{"disabled", false, expiry, "partial_results"},
		{"missing expiry", true, "", "output_expires_after"},
		{"valid retention", true, expiry, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			env := newPartialResultsTestEnv(t, tc.enabled, 16<<20)
			file := &dbapi.FileItem{BaseIndexes: dbapi.BaseIndexes{ID: "file_1", TenantID: "tenant-a"}, Purpose: "batch"}
			requireNoError(t, env.handler.clients.FileDB.DBStore(env.ctx, file))
			ctx := context.WithValue(env.ctx, common.TenantIDKey, "tenant-a")
			rr := httptest.NewRecorder()
			env.handler.CreateBatch(rr, httptest.NewRequestWithContext(ctx, http.MethodPost, "/v1/batches", strings.NewReader(base+tc.extra+"}")))
			if tc.wantParam != "" {
				assertAPIError(t, rr, 400, "", tc.wantParam)
				return
			}
			batch := decodeJSON[openai.Batch](t, rr, 200)
			items, _, _, err := env.batchDB.DBGet(ctx, &dbapi.BatchQuery{BaseQuery: dbapi.BaseQuery{IDs: []string{batch.ID}}}, true, 0, 1)
			require(t, err == nil && batch.PartialResults && len(items) == 1 && items[0].ResultsRetentionSeconds == 3600, "expected 3600s retention", rr.Body, items, err)
		})
	}
}

func TestListBatchResults_LateCommitOutOfOrderAndResume(t *testing.T) {
	const id, tenant = "batch_late", "tenant-a"
	env := newPartialResultsTestEnv(t, true, 16<<20)
	rej := env.publishedEntry(t, id, tenant, 0, "c-0", "bad model", true)
	rej.ErrorCode = "model_not_found"
	id1, id5 := reqIDFor(id, "c-1"), reqIDFor(id, "c-5")
	env.seedActivated(t, id, tenant, openai.BatchStatusInProgress, rej,
		dbapi.ResumableActivationEntry{RequestID: id1, Ordinal: 1, CustomID: "c-1", Status: "pending"},
		dbapi.ResumableActivationEntry{RequestID: id5, Ordinal: 5, CustomID: "c-5", Status: "pending"})
	rr := env.callResults(id, tenant, "limit=10")
	p := decodeJSON[openai.ListBatchResultsResponse](t, rr, 200)
	t.Run("activation rejection hides internal fields", func(t *testing.T) {
		require(t, len(p.Data) == 1 && p.Data[0].ID == rej.RequestID && ptr.Deref(p.LastID) == rej.RequestID, "unexpected rejection page", p)
		require(t, p.BatchStatus == openai.BatchStatusInProgress && !p.HasMore, "unexpected status or has_more", p)
		for _, key := range []string{"result_key", "publication_seq", "ordinal", "submitted_by", "epoch", "folder"} {
			require(t, !strings.Contains(rr.Body.String(), `"`+key+`"`), "leaked", key, rr.Body)
		}
	})
	t.Run("out-of-order late commit, duplicate no-gap, and cursor replay", func(t *testing.T) {
		commit := func(entry dbapi.ResumableActivationEntry, want bool, seq int64) {
			t.Helper()
			ok, err := env.store.CheckpointEntryResult(env.ctx, id, entry.RequestID, "proc-1", 1, &dbapi.ResumableResult{
				Status: dbapi.ResumableEntryCompleted, ResultKey: entry.ResultKey, ResultBytes: entry.ResultBytes, ResultSHA256: entry.ResultSHA256})
			requireNoError(t, err)
			got, err := env.store.FindEntryByRequestID(env.ctx, id, entry.RequestID)
			require(t, ok == want && err == nil && got != nil && got.PublicationSeq == seq, "checkpoint", entry.CustomID, "want", want, seq, "got", ok, got, err)
		}
		after := func(cursor string, want ...string) {
			t.Helper()
			page := decodeJSON[openai.ListBatchResultsResponse](t, env.callResults(id, tenant, "after="+cursor+"&limit=10"), 200)
			match := func(r openai.BatchResultRecord, id string) bool { return r.ID == id }
			require(t, slices.EqualFunc(page.Data, want, match), "after", cursor, "got", page.Data, "want", want)
		}
		fast := env.publishedEntry(t, id, tenant, 5, "c-5", "fast", false)
		commit(fast, true, 2)
		after(ptr.Deref(p.LastID), id5)
		commit(fast, false, 2)
		commit(env.publishedEntry(t, id, tenant, 1, "c-1", "slow", false), true, 3)
		after(id5, id1)
		after(rej.RequestID, id5, id1)
	})
}

func TestListBatchResults_AuthZCursorAndEmptyStates(t *testing.T) {
	const id, tenant = "batch_a", "tenant-a"
	env := newPartialResultsTestEnv(t, true, 16<<20)
	pub := env.publishedEntry(t, id, tenant, 0, "pub", "ok", false)
	pending := dbapi.ResumableActivationEntry{RequestID: reqIDFor(id, "unpub"), Ordinal: 1, CustomID: "unpub", Status: "pending"}
	env.seedActivated(t, id, tenant, openai.BatchStatusInProgress, pub, pending)
	other := env.publishedEntry(t, "other", tenant, 0, "pub", "ok", false)
	foreign := env.publishedEntry(t, "batch_b", "tenant-b", 0, "pub", "ok", false)
	env.seedActivated(t, "other", tenant, openai.BatchStatusInProgress, other)
	env.seedActivated(t, "batch_b", "tenant-b", openai.BatchStatusInProgress, foreign)
	t.Run("authz, opt-in guard, and feature flag", func(t *testing.T) {
		env.seedBatch(t, "no_opt", tenant, openai.BatchStatusInProgress, false, 0)
		assertAPIError(t, env.callResults("", tenant, ""), 400, "", "")
		assertAPIError(t, env.callResults(id, "tenant-b", ""), 404, "", "")
		assertAPIError(t, env.callResults("no_opt", tenant, ""), 409, "partial_results_not_enabled", "")
		t.Cleanup(func() { env.handler.config.BatchAPI.PartialResultsEnabled = true })
		env.handler.config.BatchAPI.PartialResultsEnabled = false
		assertAPIError(t, env.callResults(id, tenant, ""), 404, "", "")
	})
	t.Run("uniform invalid cursor errors", func(t *testing.T) {
		baseline := assertAPIError(t, env.callResults(id, tenant, "after="), 400, "invalid_cursor", "after")
		upper := batchReqIDPrefix + strings.ToUpper(strings.TrimPrefix(pub.RequestID, batchReqIDPrefix))
		for _, cursor := range []string{"0", "5", "not-a-cursor", upper, "%ZZ", "one;two", pub.RequestID + "&after=" + pub.RequestID,
			reqIDFor(id, "unknown"), other.RequestID, foreign.RequestID, pending.RequestID} {
			body := assertAPIError(t, env.callResults(id, tenant, "after="+cursor), 400, "invalid_cursor", "after")
			require(t, body == baseline, "non-uniform cursor error for", cursor, body, "want", baseline)
		}
	})
	t.Run("strict limit query validation", func(t *testing.T) {
		for _, limit := range []string{"0", "101", "-1", "+5", "%205", "abc", "1&limit=2"} {
			assertAPIError(t, env.callResults(id, tenant, "limit="+limit), 400, "", "limit")
		}
		assertAPIError(t, env.callResults(id, tenant, "limit=1&limit=%ZZ"), 400, "", "")
	})
	t.Run("non-terminal empty states", func(t *testing.T) {
		for _, status := range []openai.BatchStatus{"validating", "in_progress", "cancelling", "finalizing"} {
			batchID := "empty_" + string(status)
			env.seedBatch(t, batchID, tenant, status, true, 3600)
			rr := env.callResults(batchID, tenant, "")
			p := decodeJSON[openai.ListBatchResultsResponse](t, rr, 200)
			require(t, strings.Contains(rr.Body.String(), `"data":[]`) && len(p.Data) == 0, "expected empty array", rr.Body)
			require(t, p.FirstID == nil && p.LastID == nil && !p.HasMore && p.BatchStatus == status, "expected empty page for", status, rr.Body)
		}
	})
}

func TestListBatchResults_ExpiryAndByteCap(t *testing.T) {
	const id, tenant = "batch_a", "tenant-a"
	seedPair := func(t *testing.T, env *partialResultsTestEnv, status openai.BatchStatus) {
		env.seedActivated(t, id, tenant, status,
			env.publishedEntry(t, id, tenant, 0, "r0", strings.Repeat("a", 150), false), env.publishedEntry(t, id, tenant, 1, "r1", strings.Repeat("b", 150), false))
	}
	t.Run("expiry before cursor and non-extension", func(t *testing.T) {
		env := newPartialResultsTestEnv(t, true, 16<<20)
		seedPair(t, env, openai.BatchStatusCompleted)
		want := env.now.Unix() + 3600
		env.now = env.now.Add(30 * time.Minute)
		decodeJSON[openai.ListBatchResultsResponse](t, env.callResults(id, tenant, ""), 200)
		meta, err := env.store.GetBatchResultsMeta(env.ctx, id, tenant)
		require(t, err == nil && meta != nil && meta.ResultsExpiresAt == want, "expiry changed after poll", meta, err)
		env.now = env.now.Add(30 * time.Minute)
		requireNoError(t, env.store.DeleteBatchEntries(env.ctx, id))
		requireNoError(t, env.store.MarkBatchResultsPurged(env.ctx, id))
		env.store.listPlans.Store(0)
		for _, q := range []string{"after=123", "after=%ZZ", "after=one;two", "limit=1&limit=%ZZ"} {
			assertAPIError(t, env.callResults(id, tenant, q), 410, "results_expired", "")
		}
		require(t, env.store.listPlans.Load() == 0, "queried entries after expiry")
	})
	t.Run("pre-activation failure stamps expiry", func(t *testing.T) {
		env := newPartialResultsTestEnv(t, true, 16<<20)
		item := env.seedBatch(t, "pre_fail", tenant, openai.BatchStatusValidating, true, 3600)
		item.Status = []byte(`{"status":"failed"}`)
		requireNoError(t, env.batchDB.DBUpdate(env.ctx, &item, nil))
		p := decodeJSON[openai.ListBatchResultsResponse](t, env.callResults(item.ID, tenant, ""), 200)
		require(t, ptr.Deref(p.ResultsExpiresAt) == env.now.Unix()+3600 && len(p.Data) == 0, "pre-activation failure", p)
	})
	t.Run("os.ErrNotExist race rechecks expiry and propagates recheck error", func(t *testing.T) {
		env := newPartialResultsTestEnv(t, true, 16<<20)
		env.seedActivated(t, id, tenant, openai.BatchStatusCompleted, env.publishedEntry(t, id, tenant, 0, "r0", "ok", false))
		now := env.now
		env.files.onRetrieve = func(context.Context, string, string) (io.ReadCloser, *fsapi.BatchFileMetadata, error) {
			env.now = now.Add(3601 * time.Second)
			return nil, nil, os.ErrNotExist
		}
		assertAPIError(t, env.callResults(id, tenant, "limit=1"), 410, "results_expired", "")
		env.now = now
		env.store.metaErr = errors.New("transient db error")
		assertAPIError(t, env.callResults(id, tenant, "limit=1"), 500, "", "")
	})
	t.Run("snapshot prevents concurrent GC purge", func(t *testing.T) {
		env := newPartialResultsTestEnv(t, true, 16<<20)
		seedPair(t, env, openai.BatchStatusCompleted)
		started, done := make(chan struct{}), make(chan error, 1)
		env.store.onResolve = sync.OnceFunc(func() {
			go func() {
				close(started)
				done <- errors.Join(env.store.DeleteBatchEntries(env.ctx, id), env.store.MarkBatchResultsPurged(env.ctx, id))
			}()
			<-started
			runtime.Gosched() // Let GC contend for the lock before listing.
		})
		q := "after=" + reqIDFor(id, "r0") + "&limit=10"
		p := decodeJSON[openai.ListBatchResultsResponse](t, env.callResults(id, tenant, q), 200)
		select {
		case err := <-done:
			requireNoError(t, err)
		case <-time.After(5 * time.Second):
			t.Fatal("concurrent purge timed out")
		}
		require(t, len(p.Data) == 1 && p.Data[0].ID == reqIDFor(id, "r1"), "inconsistent snapshot", p)
		assertAPIError(t, env.callResults(id, tenant, q), 410, "results_expired", "")
	})
	t.Run("pre-trim by ResultBytes before Retrieve and overflow boundaries", func(t *testing.T) {
		env := newPartialResultsTestEnv(t, true, 100)
		seedPair(t, env, openai.BatchStatusValidating)
		p := decodeJSON[openai.ListBatchResultsResponse](t, env.callResults(id, tenant, "limit=10"), 200)
		require(t, len(p.Data) == 1 && p.Data[0].ID == reqIDFor(id, "r0") && p.HasMore, "unexpected truncated page", p)
		require(t, env.files.retrieved.Load() == 1, "expected a single fetch, got", env.files.retrieved.Load())
		const max = math.MaxInt64
		for _, tc := range []struct{ a, b, limit, want int64 }{
			{max - 1, 1, max, 2}, {max - 1, 2, max, 1}, {50, 50, 100, 2}, {200, 1, 100, 1},
		} {
			got, trimmed, err := trimEntriesByByteCap([]*dbapi.ResumableEntry{{ResultBytes: tc.a}, {ResultBytes: tc.b}}, tc.limit)
			require(t, err == nil && trimmed == (tc.want == 1) && int64(len(got)) == tc.want, "trim", tc, "got", len(got), trimmed, err)
		}
		for _, n := range []int64{-1, 0, max} {
			_, _, err := trimEntriesByByteCap([]*dbapi.ResumableEntry{{ResultBytes: n}}, 100)
			require(t, err != nil, "accepted ResultBytes", n)
		}
	})
	t.Run("integrity validation and 1 MiB overlong stream bound", func(t *testing.T) {
		requestID := reqIDFor(id, "r0")
		valid := fmt.Sprintf(`{"id":"%s","custom_id":"r0","response":null,"error":null}`, requestID)
		for _, tc := range []struct {
			name, body, sha string
			size            int64
			fetch           bool
		}{
			{"zero", "{}", "", 0, false}, {"negative", "{}", "", -5, false}, {"overflow", "{}", "", math.MaxInt64, false},
			{"wrong SHA", valid, strings.Repeat("0", 64), 0, true}, {"truncated", valid, "", 999, true}, {"overlong", valid + "\nextra", "", 10, true},
			{"unknown field", strings.TrimSuffix(valid, "}") + `,"extra":1}`, "", 0, true}, {"trailing token", valid + "{}", "", 0, true},
			{"wrong id", strings.Replace(valid, requestID, "wrong", 1), "", 0, true},
			{"wrong custom_id", strings.Replace(valid, "r0", "wrong", 1), "", 0, true},
			{"1 MiB stream", strings.Repeat("x", 1<<20), "", 64, true},
		} {
			t.Run(tc.name, func(t *testing.T) {
				env := newPartialResultsTestEnv(t, true, 16<<20)
				stream := &countingReader{Reader: strings.NewReader(tc.body)}
				env.files.onRetrieve = func(context.Context, string, string) (io.ReadCloser, *fsapi.BatchFileMetadata, error) {
					return io.NopCloser(stream), nil, nil
				}
				entry := dbapi.ResumableActivationEntry{RequestID: requestID, CustomID: "r0", Status: "failed", ResultKey: "results/" + id + "/" + requestID + ".jsonl",
					ResultBytes: tc.size, ResultSHA256: cmp.Or(tc.sha, fmt.Sprintf("%x", sha256.Sum256([]byte(tc.body))))}
				if tc.fetch {
					entry.ResultBytes = cmp.Or(tc.size, int64(len(tc.body)))
				}
				env.seedActivated(t, id, tenant, openai.BatchStatusInProgress, entry)
				assertAPIError(t, env.callResults(id, tenant, ""), 500, "", "")
				require(t, (env.files.retrieved.Load() > 0) == tc.fetch, "unexpected Retrieve count", env.files.retrieved.Load())
				require(t, !tc.fetch || stream.Load() <= entry.ResultBytes+1, "read", stream.Load(), "bytes for declared size", entry.ResultBytes)
			})
		}
	})
	t.Run("polling hot path emits zero INFO logs at verbosity 2", func(t *testing.T) {
		env := newPartialResultsTestEnv(t, true, 16<<20)
		store, err := fsclient.New(t.TempDir())
		requireNoError(t, err)
		env.files.BatchFilesClient, env.files.onRetrieve = store, store.Retrieve
		seedPair(t, env, openai.BatchStatusInProgress)
		var logged atomic.Int64
		env.ctx = logr.NewContext(env.ctx, funcr.New(func(_, _ string) { logged.Add(1) }, funcr.Options{Verbosity: 2}))
		decodeJSON[openai.ListBatchResultsResponse](t, env.callResults(id, tenant, "limit=10"), 200)
		require(t, logged.Load() == 0, "unexpected INFO logs", logged.Load())
	})
}
